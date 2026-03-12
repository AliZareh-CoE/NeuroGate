"""Modular Leave-One-Session/Subject-Out (LOSO) cross-validation for production.

Dataset-agnostic LOSO runner that works with all supported datasets:
  - olfactory (OB -> PCx, session-based)
  - pfc_hpc (PFC -> CA1, session-based)
  - pcx1 (OB -> PCx continuous, session-based)
  - dandi_movie (human iEEG, subject-based)
  - ecog (Miller ECoG Library, subject-based)
  - boran_mtl (Boran MTL depth electrodes, subject-based)

Architecture:
  1. DatasetAdapter: Per-dataset class that knows how to discover
     sessions/subjects, prepare data for a given fold, and build the
     train() config dict.
  2. run_loso(): Dataset-agnostic loop that iterates over folds, calls
     the adapter, trains, collects metrics, and aggregates.

Usage:
    from production.loso import run_loso, LOSOConfig

    cfg = LOSOConfig(dataset="pfc_hpc", epochs=80)
    results = run_loso(cfg)
"""
from __future__ import annotations

import gc
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import ProductionConfig, DatasetConfig, get_dataset_config


# =============================================================================
# LOSO Config
# =============================================================================

@dataclass
class LOSOConfig:
    """Configuration for LOSO cross-validation.

    Combines ProductionConfig training params with LOSO-specific settings.
    All dataset-specific params are forwarded to ProductionConfig.
    """
    # Dataset
    dataset: str = "olfactory"
    output_dir: Path = field(default_factory=lambda: Path("results/loso"))

    # Training (per fold)
    epochs: int = 80
    batch_size: int = 64
    learning_rate: float = 1e-3
    seed: int = 42

    # Fold selection
    folds: Optional[List[int]] = None  # None = all folds

    # Dataset-specific overrides (forwarded to ProductionConfig / prepare_* fns)
    # PFC/HPC
    pfc_reverse: bool = False
    pfc_resample: bool = False
    pfc_sliding_window: bool = False
    pfc_window_size: int = 2500
    # PCx1
    pcx1_reverse: bool = False
    pcx1_window_size: int = 5000
    pcx1_stride_ratio: float = 0.5
    # DANDI
    dandi_source_region: str = "amygdala"
    dandi_target_region: str = "hippocampus"
    dandi_window_size: int = 5000
    dandi_stride_ratio: float = 0.5
    # ECoG
    ecog_experiment: str = "fingerflex"
    ecog_source_region: str = "frontal"
    ecog_target_region: str = "temporal"
    ecog_window_size: int = 5000
    ecog_stride_ratio: float = 0.5
    ecog_channel_selection: str = "spatial_coverage"
    # Boran MTL
    boran_source_region: str = "hippocampus"
    boran_target_region: str = "entorhinal_cortex"
    boran_window_size: int = 5000
    boran_stride_ratio: float = 0.5
    boran_min_channels: int = 4
    boran_exclude_soz: bool = False

    # In-region (Phase 5)
    inregion_reverse: bool = False  # If True, second_half -> first_half

    # Signal saving
    save_predictions: bool = False  # Save input/output/predicted signals per fold
    predictions_dir: Optional[Path] = None  # Root dir for saved signals (default: output_dir/predictions)

    def __post_init__(self):
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)

    def to_production_config(self, **overrides) -> ProductionConfig:
        """Create a ProductionConfig from this LOSO config."""
        defaults = dict(
            dataset=self.dataset,
            output_dir=self.output_dir,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            seed=self.seed,
            # Forward dataset-specific
            pfc_reverse=self.pfc_reverse,
            pfc_resample_to_1khz=self.pfc_resample,
            pfc_sliding_window=self.pfc_sliding_window,
            pfc_window_size=self.pfc_window_size,
            pcx1_reverse=self.pcx1_reverse,
            pcx1_window_size=self.pcx1_window_size,
            pcx1_stride_ratio=self.pcx1_stride_ratio,
            dandi_source_region=self.dandi_source_region,
            dandi_target_region=self.dandi_target_region,
            dandi_window_size=self.dandi_window_size,
            dandi_stride_ratio=self.dandi_stride_ratio,
            ecog_experiment=self.ecog_experiment,
            ecog_source_region=self.ecog_source_region,
            ecog_target_region=self.ecog_target_region,
            ecog_window_size=self.ecog_window_size,
            ecog_stride_ratio=self.ecog_stride_ratio,
            ecog_channel_selection=self.ecog_channel_selection,
            boran_source_region=self.boran_source_region,
            boran_target_region=self.boran_target_region,
            boran_window_size=self.boran_window_size,
            boran_stride_ratio=self.boran_stride_ratio,
            boran_min_channels=self.boran_min_channels,
            boran_exclude_soz=self.boran_exclude_soz,
        )
        defaults.update(overrides)
        return ProductionConfig(**defaults)


# =============================================================================
# Dataset Adapters
# =============================================================================

class DatasetAdapter(ABC):
    """Abstract interface for dataset-specific LOSO operations.

    Each dataset implements three methods:
      - discover(): Find all sessions/subjects
      - prepare_fold(): Load data for one LOSO fold
      - build_train_config(): Build the config dict for train()
    """

    def __init__(self, loso_cfg: LOSOConfig):
        self.cfg = loso_cfg
        self.ds_config = get_dataset_config(loso_cfg.dataset)

    @property
    def session_label(self) -> str:
        """'Session' or 'Subject' depending on dataset type."""
        return "Subject" if self.ds_config.session_type == "subject" else "Session"

    @abstractmethod
    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        """Discover all sessions/subjects.

        Returns:
            all_items: Sorted list of session/subject identifiers
            trials_per_item: Dict mapping identifier -> trial/window count
        """

    @abstractmethod
    def prepare_fold(
        self, fold_idx: int, test_item: str, all_items: List[str], seed: int,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Prepare data and config for one LOSO fold.

        Args:
            fold_idx: Fold index (0-based)
            test_item: Session/subject held out for testing
            all_items: All sessions/subjects
            seed: Random seed for this fold

        Returns:
            data: Data dict ready for train()
            config: Config dict ready for train()
        """


class OlfactoryAdapter(DatasetAdapter):
    """Adapter for olfactory OB -> PCx dataset."""

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import load_session_ids, ODOR_CSV_PATH

        session_ids, session_to_idx, idx_to_session = load_session_ids(ODOR_CSV_PATH)
        all_sessions = sorted(session_to_idx.keys())
        unique_ids, counts = np.unique(session_ids, return_counts=True)
        trials_per = {idx_to_session[int(s)]: int(c) for s, c in zip(unique_ids, counts)}
        return all_sessions, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import prepare_data, SAMPLING_RATE_HZ
        from .train import train as _  # noqa: verify import

        data = prepare_data(
            seed=seed,
            split_by_session=True,
            test_sessions=[test_item],
            force_recreate_splits=True,
        )
        data["n_odors"] = data.get("n_odors", len(data["vocab"]))

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "olfactory",
            "in_channels": self.ds_config.in_channels,
            "out_channels": self.ds_config.out_channels,
            "sampling_rate": SAMPLING_RATE_HZ,
            "n_odors": data["n_odors"],
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


class PFCAdapter(DatasetAdapter):
    """Adapter for PFC -> CA1 (or CA1 -> PFC) dataset."""

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import load_pfc_session_ids, PFC_META_PATH

        session_ids, session_to_idx, idx_to_session = load_pfc_session_ids(PFC_META_PATH)
        all_sessions = sorted(session_to_idx.keys())
        unique_ids, counts = np.unique(session_ids, return_counts=True)
        trials_per = {idx_to_session[int(s)]: int(c) for s, c in zip(unique_ids, counts)}
        return all_sessions, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import prepare_pfc_data, PFC_CHANNELS, CA1_CHANNELS, PFC_SAMPLING_RATE_HZ, SAMPLING_RATE_HZ

        data = prepare_pfc_data(
            seed=seed,
            split_by_session=True,
            test_sessions=[test_item],
            force_recreate_splits=True,
            resample_to_1khz=self.cfg.pfc_resample,
        )
        data["n_odors"] = data["n_labels"]

        in_ch = CA1_CHANNELS if self.cfg.pfc_reverse else PFC_CHANNELS
        out_ch = PFC_CHANNELS if self.cfg.pfc_reverse else CA1_CHANNELS
        sr = SAMPLING_RATE_HZ if self.cfg.pfc_resample else PFC_SAMPLING_RATE_HZ

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "pfc",
            "in_channels": in_ch,
            "out_channels": out_ch,
            "sampling_rate": sr,
            "n_odors": 2,
            "pfc_reverse": self.cfg.pfc_reverse,
            "pfc_sliding_window": self.cfg.pfc_sliding_window,
            "pfc_window_size": self.cfg.pfc_window_size,
            "pfc_stride": self.cfg.pfc_window_size // 2,
            "split_by_session": True,
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


class PCx1Adapter(DatasetAdapter):
    """Adapter for PCx1 continuous OB -> PCx dataset."""

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import list_pcx1_sessions, load_pcx1_session_metadata

        sessions = list_pcx1_sessions()
        trials_per = {}
        for s in sessions:
            try:
                meta = load_pcx1_session_metadata(s)
                trials_per[s] = meta.get("n_samples", 0)
            except FileNotFoundError:
                trials_per[s] = 0
        return sessions, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import create_pcx1_dataloaders, SAMPLING_RATE_HZ

        train_sessions = [s for s in all_items if s != test_item]

        loaders = create_pcx1_dataloaders(
            train_sessions=train_sessions,
            val_sessions=[],  # Unused in LOSO mode
            test_sessions=[test_item],
            window_size=self.cfg.pcx1_window_size,
            stride=int(self.cfg.pcx1_window_size * self.cfg.pcx1_stride_ratio),
            batch_size=self.cfg.batch_size,
            loso_mode=True,
            seed=seed,
            reverse_direction=self.cfg.pcx1_reverse,
        )

        data = {
            "train_loader": loaders["train"],
            "val_loader": loaders["val"],
            "test_loader": loaders.get("test"),
        }

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "pcx1",
            "in_channels": self.ds_config.in_channels,
            "out_channels": self.ds_config.out_channels,
            "sampling_rate": SAMPLING_RATE_HZ,
            "n_odors": 1,
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


class DANDIAdapter(DatasetAdapter):
    """Adapter for DANDI 000623 human iEEG movie dataset."""

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import list_dandi_nwb_files, DANDI_RAW_PATH

        nwb_files = list_dandi_nwb_files(DANDI_RAW_PATH)
        subjects = sorted(set(f.name.split("_")[0] for f in nwb_files))
        trials_per = {s: sum(1 for f in nwb_files if f.name.startswith(s)) for s in subjects}
        return subjects, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import prepare_dandi_data

        result = prepare_dandi_data(
            source_region=self.cfg.dandi_source_region,
            target_region=self.cfg.dandi_target_region,
            window_size=self.cfg.dandi_window_size,
            stride=int(self.cfg.dandi_window_size * self.cfg.dandi_stride_ratio),
            seed=seed,
            test_subjects=[test_item],
        )

        data = {}
        config_extras = {
            "_dandi_datasets": {
                "train_dataset": result["train_dataset"],
                "val_dataset": result["val_dataset"],
                "test_dataset": result.get("test_dataset"),
            },
        }

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "dandi",
            "in_channels": result.get("n_source_channels", 0),
            "out_channels": result.get("n_target_channels", 0),
            "sampling_rate": result.get("sampling_rate", 1000),
            "n_odors": 1,
            **config_extras,
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


class ECoGAdapter(DatasetAdapter):
    """Adapter for Miller ECoG Library dataset."""

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import _ECOG_DATA_DIR, _enumerate_ecog_recordings, load_ecog_subject

        filepath = _ECOG_DATA_DIR / f"{self.cfg.ecog_experiment}.npz"
        alldat = np.load(filepath, allow_pickle=True)["dat"]
        recordings = _enumerate_ecog_recordings(alldat)

        valid = []
        for si, bi, rec_id in recordings:
            subj_data = load_ecog_subject(
                subject_idx=si, block_idx=bi,
                data_dir=_ECOG_DATA_DIR,
                experiment=self.cfg.ecog_experiment,
                source_region=self.cfg.ecog_source_region,
                target_region=self.cfg.ecog_target_region,
                _alldat=alldat,
            )
            if subj_data is not None:
                valid.append(rec_id)

        # Trial count = number of samples (approximate from recording length)
        trials_per = {s: 1 for s in valid}
        return valid, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import prepare_ecog_data

        result = prepare_ecog_data(
            experiment=self.cfg.ecog_experiment,
            source_region=self.cfg.ecog_source_region,
            target_region=self.cfg.ecog_target_region,
            window_size=self.cfg.ecog_window_size,
            stride=int(self.cfg.ecog_window_size * self.cfg.ecog_stride_ratio),
            seed=seed,
            channel_selection=self.cfg.ecog_channel_selection,
            test_subjects=[test_item],
        )

        data = {}
        config_extras = {
            "_ecog_datasets": {
                "train_dataset": result["train_dataset"],
                "val_dataset": result["val_dataset"],
                "test_dataset": result.get("test_dataset"),
            },
        }

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "ecog",
            "in_channels": result.get("n_source_channels", 0),
            "out_channels": result.get("n_target_channels", 0),
            "sampling_rate": result.get("sampling_rate", 1000),
            "n_odors": 1,
            **config_extras,
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


class BoranAdapter(DatasetAdapter):
    """Adapter for Boran MTL depth electrode dataset."""

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import list_boran_subjects, validate_boran_subject, _BORAN_DATA_DIR

        all_subjects = list_boran_subjects(data_dir=_BORAN_DATA_DIR)
        valid = []
        for s in all_subjects:
            if validate_boran_subject(
                subject_id=s,
                data_dir=_BORAN_DATA_DIR,
                source_region=self.cfg.boran_source_region,
                target_region=self.cfg.boran_target_region,
                min_channels=self.cfg.boran_min_channels,
                exclude_soz=self.cfg.boran_exclude_soz,
            ):
                valid.append(s)
        trials_per = {s: 1 for s in valid}
        return valid, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import prepare_boran_data

        result = prepare_boran_data(
            source_region=self.cfg.boran_source_region,
            target_region=self.cfg.boran_target_region,
            window_size=self.cfg.boran_window_size,
            stride=int(self.cfg.boran_window_size * self.cfg.boran_stride_ratio),
            seed=seed,
            min_channels=self.cfg.boran_min_channels,
            exclude_soz=self.cfg.boran_exclude_soz,
            test_subjects=[test_item],
        )

        data = {}
        # Boran reuses the ECoG dataset class; train.py handles it under "boran"
        config_extras = {
            "_ecog_datasets": {
                "train_dataset": result["train_dataset"],
                "val_dataset": result["val_dataset"],
                "test_dataset": result.get("test_dataset"),
            },
        }

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "boran",
            "in_channels": result.get("n_source_channels", 0),
            "out_channels": result.get("n_target_channels", 0),
            "sampling_rate": result.get("sampling_rate", 1000),
            "n_odors": 1,
            **config_extras,
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


# =============================================================================
# In-Region Adapters (Phase 5)
# =============================================================================

class PCx1InRegionAdapter(DatasetAdapter):
    """Base adapter for PCx1 in-region translation.

    Splits channels within a single region (OB or PCx) into two halves:
    first half as source (ob), second half as target (pcx).
    """

    # Subclasses set this to "ob" or "pcx"
    _region_key: str = "ob"

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import list_pcx1_sessions, load_pcx1_session_metadata

        sessions = list_pcx1_sessions()
        trials_per = {}
        for s in sessions:
            try:
                meta = load_pcx1_session_metadata(s)
                trials_per[s] = meta.get("n_samples", 0)
            except FileNotFoundError:
                trials_per[s] = 0
        return sessions, trials_per

    def _make_channel_transform(self):
        """Create a channel transform that splits a region into two halves."""
        region_key = self._region_key
        reverse = self.cfg.inregion_reverse

        def transform(sess_data):
            region_data = sess_data[region_key]  # (n_channels, n_samples)
            n_ch = region_data.shape[0]
            mid = n_ch // 2
            first_half = region_data[:mid, :]
            second_half = region_data[mid:, :]

            if reverse:
                sess_data['ob'] = second_half
                sess_data['pcx'] = first_half
            else:
                sess_data['ob'] = first_half
                sess_data['pcx'] = second_half
            return sess_data

        return transform

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import create_pcx1_dataloaders, SAMPLING_RATE_HZ

        train_sessions = [s for s in all_items if s != test_item]

        loaders = create_pcx1_dataloaders(
            train_sessions=train_sessions,
            val_sessions=[],
            test_sessions=[test_item],
            window_size=self.cfg.pcx1_window_size,
            stride=int(self.cfg.pcx1_window_size * self.cfg.pcx1_stride_ratio),
            batch_size=self.cfg.batch_size,
            loso_mode=True,
            seed=seed,
            reverse_direction=False,  # Handled by our channel_transform
            channel_transform=self._make_channel_transform(),
        )

        data = {
            "train_loader": loaders["train"],
            "val_loader": loaders["val"],
            "test_loader": loaders.get("test"),
        }

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "pcx1",
            "in_channels": self.ds_config.in_channels,
            "out_channels": self.ds_config.out_channels,
            "sampling_rate": SAMPLING_RATE_HZ,
            "n_odors": 1,
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


class PCx1OBInRegionAdapter(PCx1InRegionAdapter):
    """In-region OB translation: OB[0:16] -> OB[16:32]."""
    _region_key = "ob"


class PCx1PCxInRegionAdapter(PCx1InRegionAdapter):
    """In-region PCx translation: PCx[0:16] -> PCx[16:32]."""
    _region_key = "pcx"


class PFCInRegionAdapter(DatasetAdapter):
    """Base adapter for PFC in-region translation.

    Splits channels within a single region (PFC or CA1) into two halves:
    first half as source, second half as target.
    """

    # Subclasses set this to "pfc" or "ca1"
    _region_key: str = "pfc"

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import load_pfc_session_ids, PFC_META_PATH

        session_ids, session_to_idx, idx_to_session = load_pfc_session_ids(PFC_META_PATH)
        all_sessions = sorted(session_to_idx.keys())
        unique_ids, counts = np.unique(session_ids, return_counts=True)
        trials_per = {idx_to_session[int(s)]: int(c) for s, c in zip(unique_ids, counts)}
        return all_sessions, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import prepare_pfc_data, PFC_SAMPLING_RATE_HZ, SAMPLING_RATE_HZ

        data = prepare_pfc_data(
            seed=seed,
            split_by_session=True,
            test_sessions=[test_item],
            force_recreate_splits=True,
            resample_to_1khz=self.cfg.pfc_resample,
        )
        data["n_odors"] = data["n_labels"]

        # Apply channel split: take the specified region and split in half
        region_key = self._region_key
        reverse = self.cfg.inregion_reverse

        # prepare_pfc_data returns 'source' (PFC) and 'target' (CA1) arrays
        # We need to get the raw region data and split it
        # The prepare function stores train/val/test splits with source/target
        for split_key in ("train_source", "val_source", "test_source",
                          "train_target", "val_target", "test_target"):
            if split_key not in data:
                continue

        # Actually, prepare_pfc_data returns the data dict with train/val/test loaders
        # or raw arrays depending on usage. Let's check what keys are available.
        # The PFCAdapter uses prepare_pfc_data which returns a dict that train() processes.
        # We need to intercept the pfc/ca1 arrays before they become source/target.

        # prepare_pfc_data returns: data dict with 'pfc', 'ca1' keys (raw arrays)
        # plus 'train_idx', 'val_idx', 'test_idx' for splitting
        if region_key == "pfc" and "pfc" in data:
            region_data = data["pfc"]  # (n_trials, 64, n_timepoints)
        elif region_key == "ca1" and "ca1" in data:
            region_data = data["ca1"]  # (n_trials, 32, n_timepoints)
        else:
            raise ValueError(f"Region key '{region_key}' not found in data dict")

        n_ch = region_data.shape[1]
        mid = n_ch // 2

        if reverse:
            data["pfc"] = region_data[:, mid:, :]
            data["ca1"] = region_data[:, :mid, :]
        else:
            data["pfc"] = region_data[:, :mid, :]
            data["ca1"] = region_data[:, mid:, :]

        sr = SAMPLING_RATE_HZ if self.cfg.pfc_resample else PFC_SAMPLING_RATE_HZ

        prod_cfg = self.cfg.to_production_config(seed=seed)
        config = {
            "dataset_type": "pfc",
            "in_channels": self.ds_config.in_channels,
            "out_channels": self.ds_config.out_channels,
            "sampling_rate": sr,
            "n_odors": 2,
            "pfc_reverse": False,  # We handle splitting ourselves
            "pfc_sliding_window": self.cfg.pfc_sliding_window,
            "pfc_window_size": self.cfg.pfc_window_size,
            "pfc_stride": self.cfg.pfc_window_size // 2,
            "split_by_session": True,
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }
        return data, config

    def _common_train_params(self, prod_cfg, fold_idx, test_item):
        return _common_train_params(prod_cfg, self.cfg, fold_idx, test_item)


class PFCPFCInRegionAdapter(PFCInRegionAdapter):
    """In-region PFC translation: PFC[0:32] -> PFC[32:64]."""
    _region_key = "pfc"


class PFCCA1InRegionAdapter(PFCInRegionAdapter):
    """In-region CA1 translation: CA1[0:16] -> CA1[16:32]."""
    _region_key = "ca1"


# =============================================================================
# Adapter registry
# =============================================================================

_ADAPTERS: Dict[str, type] = {
    "olfactory": OlfactoryAdapter,
    "pfc_hpc": PFCAdapter,
    "pcx1": PCx1Adapter,
    "dandi_movie": DANDIAdapter,
    "ecog": ECoGAdapter,
    "boran_mtl": BoranAdapter,
    # In-region (Phase 5)
    "pcx1_ob_inregion": PCx1OBInRegionAdapter,
    "pcx1_pcx_inregion": PCx1PCxInRegionAdapter,
    "pfc_pfc_inregion": PFCPFCInRegionAdapter,
    "pfc_ca1_inregion": PFCCA1InRegionAdapter,
}


def get_adapter(cfg: LOSOConfig) -> DatasetAdapter:
    """Get the appropriate adapter for a dataset.

    Args:
        cfg: LOSO configuration

    Returns:
        DatasetAdapter instance

    Raises:
        ValueError: If dataset is not recognized
    """
    if cfg.dataset not in _ADAPTERS:
        available = ", ".join(_ADAPTERS.keys())
        raise ValueError(f"Unknown dataset: '{cfg.dataset}'. Available: {available}")
    return _ADAPTERS[cfg.dataset](cfg)


# =============================================================================
# Shared helpers
# =============================================================================

def _common_train_params(
    prod_cfg: ProductionConfig,
    loso_cfg: LOSOConfig,
    fold_idx: int,
    test_item: str,
) -> dict:
    """Build the training params shared across all datasets."""
    fold_output = loso_cfg.output_dir / f"fold_{fold_idx}_{test_item}"
    return {
        # Training
        "num_epochs": prod_cfg.epochs,
        "batch_size": prod_cfg.batch_size,
        "learning_rate": prod_cfg.learning_rate,
        "seed": prod_cfg.seed,
        "weight_decay": prod_cfg.weight_decay,
        "weight_l1": prod_cfg.weight_l1,
        "early_stop_patience": prod_cfg.early_stop_patience,
        "lr_scheduler": prod_cfg.lr_schedule,
        "lr_warmup_epochs": prod_cfg.lr_warmup_epochs,
        "lr_min_ratio": prod_cfg.lr_min_ratio,
        # Architecture
        "base_channels": prod_cfg.base_channels,
        "n_downsample": prod_cfg.n_downsample,
        "cond_mode": prod_cfg.cond_mode,
        "activation": prod_cfg.activation,
        "skip_type": prod_cfg.skip_type,
        "emb_dim": prod_cfg.emb_dim,
        "conditioning_source": prod_cfg.conditioning,
        "dropout": prod_cfg.dropout,
        "use_adaptive_scaling": prod_cfg.use_adaptive_scaling,
        # Noise augmentation
        "use_noise_augmentation": prod_cfg.use_noise_augmentation,
        "noise_gaussian_std": prod_cfg.noise_gaussian_std,
        "noise_pink": prod_cfg.noise_pink,
        "noise_pink_std": prod_cfg.noise_pink_std,
        "noise_channel_dropout": prod_cfg.noise_channel_dropout,
        "noise_temporal_dropout": prod_cfg.noise_temporal_dropout,
        "noise_prob": prod_cfg.noise_prob,
        # Checkpoint
        "checkpoint_dir": Path("/data/checkpoints") / "production" / f"loso_fold{fold_idx}_{test_item}",
        "checkpoint_prefix": f"loso_fold{fold_idx}_{test_item}",
        # Misc
        "grad_clip": prod_cfg.grad_clip,
        "verbose": True,
    }


# =============================================================================
# Prediction saving
# =============================================================================

def _save_fold_predictions(
    adapter: DatasetAdapter,
    fold_idx: int,
    test_item: str,
    results: Dict[str, Any],
    data: Dict[str, Any],
    config: Dict[str, Any],
) -> None:
    """Save input, ground-truth output, and predicted signals for val and test.

    Organized as:
        {predictions_dir}/{dataset}/{direction}/fold_{i}_{session}/
            test_predictions.npz   - y_pred, y_true, y_source
            val_predictions.npz    - y_pred, y_true, y_source

    Each .npz contains:
        y_source: (n_windows, in_channels, n_timepoints) - input signal
        y_true:   (n_windows, out_channels, n_timepoints) - ground-truth output
        y_pred:   (n_windows, out_channels, n_timepoints) - model prediction
        + metadata: session, fold_idx, dataset, direction, split, sampling_rate
    """
    from .train import evaluate as _evaluate

    cfg = adapter.cfg
    ds_config = adapter.ds_config
    direction = f"{ds_config.source_region}_to_{ds_config.target_region}"

    # Determine output directory
    if cfg.predictions_dir is not None:
        pred_root = cfg.predictions_dir
    else:
        pred_root = Path("/data/synthetic")

    fold_dir = pred_root / cfg.dataset / direction / f"fold_{fold_idx}_{test_item}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    sampling_rate = config.get("sampling_rate", 1000)
    metadata = dict(
        session=test_item,
        fold_idx=fold_idx,
        dataset=cfg.dataset,
        direction=direction,
        sampling_rate=sampling_rate,
        in_channels=config.get("in_channels", 0),
        out_channels=config.get("out_channels", 0),
    )

    # --- Save TEST predictions ---
    tm = results.get("test_metrics", {})
    if "predictions" in tm:
        pred_data = tm["predictions"]
        test_path = fold_dir / "test_predictions.npz"
        np.savez_compressed(test_path, split="test",
                            y_pred=pred_data["y_pred"],
                            y_true=pred_data["y_true"],
                            y_source=pred_data["y_source"],
                            **metadata)
        print(f"  Saved test predictions: {test_path}")
        print(f"    y_pred={pred_data['y_pred'].shape}, "
              f"y_true={pred_data['y_true'].shape}, "
              f"y_source={pred_data['y_source'].shape}")

    # --- Save VAL predictions ---
    model = results.get("model")
    if model is None:
        print(f"  Warning: No model in results, skipping val predictions")
        return

    device = next(model.parameters()).device

    # Get val loader: PCx1 has it in data, PFC needs reconstruction
    val_loader = data.get("val_loader")
    if val_loader is None:
        # PFC-type: reconstruct val loader from data arrays
        dataset_type = config.get("dataset_type", "")
        if dataset_type == "pfc":
            try:
                from .data import create_pfc_dataloaders
                pfc_loaders = create_pfc_dataloaders(
                    data,
                    batch_size=config.get("batch_size", 16),
                    num_workers=4,
                    distributed=False,
                    reverse_direction=config.get("pfc_reverse", False),
                )
                val_loader = pfc_loaders.get("val")
            except Exception as e:
                print(f"  Warning: Could not create PFC val loader: {e}")

    if val_loader is not None and len(val_loader) > 0:
        try:
            val_metrics = _evaluate(
                model, val_loader, device,
                compute_phase=False,
                fast_mode=True,
                sampling_rate=sampling_rate,
                config=config,
                collect_predictions=True,
            )
            if "predictions" in val_metrics:
                vp = val_metrics["predictions"]
                val_path = fold_dir / "val_predictions.npz"
                np.savez_compressed(val_path, split="val",
                                    y_pred=vp["y_pred"],
                                    y_true=vp["y_true"],
                                    y_source=vp["y_source"],
                                    **metadata)
                print(f"  Saved val predictions: {val_path}")
                print(f"    y_pred={vp['y_pred'].shape}, "
                      f"y_true={vp['y_true'].shape}, "
                      f"y_source={vp['y_source'].shape}")
        except Exception as e:
            print(f"  Warning: Could not save val predictions: {e}")
    else:
        print(f"  Warning: No val loader available, skipping val predictions")

    print(f"  Predictions saved to: {fold_dir}")


# =============================================================================
# Single fold runner
# =============================================================================

def run_fold(
    adapter: DatasetAdapter,
    fold_idx: int,
    test_item: str,
    all_items: List[str],
    seed: int,
) -> Dict[str, Any]:
    """Run a single LOSO fold.

    Args:
        adapter: Dataset-specific adapter
        fold_idx: Fold index (0-based)
        test_item: Session/subject held out for testing
        all_items: All sessions/subjects
        seed: Random seed for this fold

    Returns:
        Dict with fold results including test/val metrics, timing, etc.
    """
    from .train import train

    label = adapter.session_label
    train_items = [s for s in all_items if s != test_item]
    n_folds = len(all_items)

    print(f"\n{'='*70}")
    print(f"LOSO FOLD {fold_idx + 1}/{n_folds}")
    print(f"{'='*70}")
    print(f"Dataset: {adapter.ds_config.description}")
    print(f"Test {label} (held-out): {test_item}")
    print(f"Train {label.lower()}s ({len(train_items)}): {train_items}")
    print()

    # Prepare data and config
    t0 = time.time()
    data, config = adapter.prepare_fold(fold_idx, test_item, all_items, seed)
    prep_time = time.time() - t0
    print(f"  Data prepared in {prep_time:.1f}s")

    # Enable prediction saving if configured
    save_preds = adapter.cfg.save_predictions
    if save_preds:
        config["save_predictions"] = True

    # Train
    t0 = time.time()
    results = train(config=config, data=data)
    train_time = time.time() - t0

    # Collect fold results
    tm = results.get("test_metrics", {})
    vm = results.get("val_metrics", {})

    # Save predictions (input, ground-truth output, predicted output)
    if save_preds:
        _save_fold_predictions(
            adapter=adapter,
            fold_idx=fold_idx,
            test_item=test_item,
            results=results,
            data=data,
            config=config,
        )
        # Remove large prediction arrays from metrics before storing
        tm.pop("predictions", None)

    fold_result = {
        "fold_idx": fold_idx,
        "test_item": test_item,
        "train_items": train_items,
        "best_epoch": results["best_epoch"],
        "best_val_loss": results["best_val_loss"],
        "val_metrics": vm,
        "test_metrics": tm,
        "per_session_test_metrics": results.get("per_session_test_metrics", {}),
        "train_time_s": train_time,
        "prep_time_s": prep_time,
    }

    # Print fold summary
    print(f"\n--- Fold {fold_idx + 1} Summary (test={test_item}) ---")
    print(f"  Best epoch: {fold_result['best_epoch']}")
    if vm:
        print(f"  Val  - MAE: {vm.get('mae', 0):.4f}, r: {vm.get('corr', 0):.4f}, "
              f"R2: {vm.get('r2', 0):.4f}")
    if tm:
        print(f"  Test - MAE: {tm.get('mae', 0):.4f}, r: {tm.get('corr', 0):.4f}, "
              f"R2: {tm.get('r2', 0):.4f}")
    print(f"  Time: {train_time:.1f}s ({train_time/60:.1f} min)")

    # Free memory
    del data, results
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fold_result


# =============================================================================
# Aggregation
# =============================================================================

def aggregate_results(fold_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-fold results into LOSO summary statistics.

    Args:
        fold_results: List of per-fold result dicts

    Returns:
        Aggregated stats with mean/std/min/max for each metric
    """
    metrics = {
        "test_mae": [], "test_corr": [], "test_r2": [],
        "val_mae": [], "val_corr": [], "val_r2": [],
    }

    for fr in fold_results:
        for prefix, key in [("test", "test_metrics"), ("val", "val_metrics")]:
            m = fr.get(key, {})
            if m.get("mae") is not None:
                metrics[f"{prefix}_mae"].append(m["mae"])
            if m.get("corr") is not None:
                metrics[f"{prefix}_corr"].append(m["corr"])
            if m.get("r2") is not None:
                metrics[f"{prefix}_r2"].append(m["r2"])

    def _stats(vals):
        if not vals:
            return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
        arr = np.array(vals)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n": len(arr),
        }

    agg = {k: _stats(v) for k, v in metrics.items()}
    agg["n_folds"] = len(fold_results)
    agg["total_train_time_s"] = sum(fr["train_time_s"] for fr in fold_results)
    return agg


# =============================================================================
# Print helpers
# =============================================================================

def print_loso_table(
    fold_results: List[Dict[str, Any]],
    agg: Dict[str, Any],
    ds_config: DatasetConfig,
) -> None:
    """Print a formatted LOSO results table."""
    label = "Subject" if ds_config.session_type == "subject" else "Session"

    print(f"\n{'='*70}")
    print(f"LOSO CROSS-VALIDATION RESULTS")
    print(f"{'='*70}")
    print(f"Dataset: {ds_config.description}")
    print(f"Direction: {ds_config.source_region} -> {ds_config.target_region}")
    print(f"Folds completed: {agg['n_folds']}")
    total = agg["total_train_time_s"]
    print(f"Total time: {total:.1f}s ({total/60:.1f} min)")
    print()

    # Per-fold table
    header = (
        f"{'Fold':>4}  {label:<20} "
        f"{'Test MAE':>9} {'Test r':>8} {'Test R2':>8}  "
        f"{'Val MAE':>9} {'Val r':>8} {'Val R2':>8}  "
        f"{'Epoch':>5}  {'Time':>7}"
    )
    print(header)
    print("-" * len(header))

    for fr in fold_results:
        tm = fr.get("test_metrics", {})
        vm = fr.get("val_metrics", {})
        print(
            f"{fr['fold_idx']:>4}  {fr['test_item']:<20} "
            f"{tm.get('mae', 0):>9.4f} {tm.get('corr', 0):>8.4f} {tm.get('r2', 0):>8.4f}  "
            f"{vm.get('mae', 0):>9.4f} {vm.get('corr', 0):>8.4f} {vm.get('r2', 0):>8.4f}  "
            f"{fr['best_epoch']:>5}  {fr['train_time_s']:>6.0f}s"
        )

    print("-" * len(header))

    # Aggregated stats
    for prefix, desc in [("test", f"Test (inter-{label.lower()}, held-out)"),
                         ("val", f"Val (intra-{label.lower()}, training pool)")]:
        mae = agg[f"{prefix}_mae"]
        corr = agg[f"{prefix}_corr"]
        r2 = agg[f"{prefix}_r2"]
        if corr["n"] > 0:
            print(f"\n{desc}:")
            print(f"  MAE:  {mae['mean']:.4f} +/- {mae['std']:.4f}  "
                  f"(range: {mae['min']:.4f} - {mae['max']:.4f})")
            print(f"  Corr: {corr['mean']:.4f} +/- {corr['std']:.4f}  "
                  f"(range: {corr['min']:.4f} - {corr['max']:.4f})")
            print(f"  R2:   {r2['mean']:.4f} +/- {r2['std']:.4f}  "
                  f"(range: {r2['min']:.4f} - {r2['max']:.4f})")


# =============================================================================
# Main entry point
# =============================================================================

def run_loso(cfg: LOSOConfig) -> Dict[str, Any]:
    """Run full LOSO cross-validation.

    This is the main entry point. It:
      1. Creates the appropriate dataset adapter
      2. Discovers all sessions/subjects
      3. Iterates over folds (or a subset)
      4. Trains one model per fold with the held-out item as test
      5. Aggregates and reports results

    Args:
        cfg: LOSO configuration

    Returns:
        Dict with per-fold results, aggregated stats, and metadata
    """
    adapter = get_adapter(cfg)
    ds_config = adapter.ds_config
    label = adapter.session_label

    # Header
    print("=" * 70)
    print(f"LOSO Cross-Validation: {ds_config.description}")
    print("=" * 70)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Direction: {ds_config.source_region} -> {ds_config.target_region}")
    print(f"Epochs per fold: {cfg.epochs}")
    print(f"Batch size: {cfg.batch_size}")
    print()

    # Discover sessions/subjects
    all_items, trials_per = adapter.discover()
    n_total = len(all_items)

    print(f"Found {n_total} {label.lower()}s:")
    for item in all_items:
        print(f"  {item}: {trials_per.get(item, '?')} trials")
    print()

    # Determine which folds to run
    if cfg.folds is not None:
        fold_indices = sorted(set(cfg.folds))
        for fi in fold_indices:
            if fi < 0 or fi >= n_total:
                raise ValueError(f"Fold {fi} out of range [0, {n_total - 1}]")
        print(f"Running {len(fold_indices)} of {n_total} folds: {fold_indices}")
    else:
        fold_indices = list(range(n_total))
        print(f"Running all {n_total} folds")
    print()

    # Run folds
    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_results: List[Dict[str, Any]] = []
    total_t0 = time.time()

    for fold_idx in fold_indices:
        test_item = all_items[fold_idx]
        fold_seed = cfg.seed + fold_idx

        result = run_fold(adapter, fold_idx, test_item, all_items, fold_seed)
        fold_results.append(result)

        # Save per-fold result
        fold_dir = output_dir / f"fold_{fold_idx}_{test_item}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        with open(fold_dir / "fold_result.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

    total_time = time.time() - total_t0

    # Aggregate
    agg = aggregate_results(fold_results)

    # Print formatted table
    print_loso_table(fold_results, agg, ds_config)

    # Save full summary
    summary = {
        "dataset": cfg.dataset,
        "description": ds_config.description,
        "direction": f"{ds_config.source_region}_to_{ds_config.target_region}",
        "session_type": ds_config.session_type,
        "n_total_items": n_total,
        "n_folds_run": agg["n_folds"],
        "epochs_per_fold": cfg.epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "base_seed": cfg.seed,
        "total_time_s": total_time,
        "aggregated": agg,
        "per_fold": fold_results,
        "all_items": all_items,
        "trials_per_item": trials_per,
    }
    summary_path = output_dir / "loso_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nFull summary saved to: {summary_path}")
    print("=" * 70)

    return summary
