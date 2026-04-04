"""DANDI 000623 human iEEG movie watching dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from .base import (
    _DATA_DIR,
    _is_primary_rank,
    _print_primary,
    _select_channels,
    DatasetType,
    NormalizationStats,
    compute_normalization,
    normalize,
)


# =============================================================================
# Constants - DANDI 000623 Movie Dataset (Human iEEG)
# =============================================================================
# Reference: Keles et al., 2024, Scientific Data
# "Multimodal single-neuron, intracranial EEG, and fMRI brain responses
# during movie watching in human patients"
# DANDI Archive: https://dandiarchive.org/dandiset/000623
# GitHub: https://github.com/rutishauserlab/bmovie-release-NWB-BIDS

_DANDI_DATA_DIR = _DATA_DIR / "movie"
DANDI_DANDISET_ID = "000623"
DANDI_SAMPLING_RATE_HZ = 1000  # LFP/iEEG downsampled to 1000 Hz
DANDI_MOVIE_DURATION_S = 480.0  # ~8 minutes movie clip

# Brain regions in the dataset
DANDI_BRAIN_REGIONS = ["amygdala", "hippocampus", "medial_frontal_cortex"]
DANDI_REGION_ABBREVIATIONS = {"amygdala": "AMY", "hippocampus": "HPC", "medial_frontal_cortex": "MFC"}

# Data paths (NWB files will be downloaded here)
DANDI_RAW_PATH = _DANDI_DATA_DIR  # NWB files directly in /data/movie
DANDI_PROCESSED_PATH = _DANDI_DATA_DIR / "processed"
DANDI_CACHE_PATH = _DANDI_DATA_DIR / "cache"

# Subject info (18 subjects in the dataset)
DANDI_N_SUBJECTS = 18
DANDI_SUBJECT_IDS = [f"sub-CS{i}" for i in range(41, 63) if i not in [43, 44, 48, 50]]

# Train/val/test split paths
DANDI_TRAIN_SPLIT_PATH = _DANDI_DATA_DIR / "train_indices.npy"
DANDI_VAL_SPLIT_PATH = _DANDI_DATA_DIR / "val_indices.npy"
DANDI_TEST_SPLIT_PATH = _DANDI_DATA_DIR / "test_indices.npy"


# =============================================================================
# DANDI 000623 Movie Dataset (Human iEEG during movie watching)
# =============================================================================
# Reference: Keles et al., 2024, Scientific Data
# "Multimodal single-neuron, intracranial EEG, and fMRI brain responses
# during movie watching in human patients"

def check_dandi_dependencies() -> bool:
    """Check if DANDI/NWB dependencies are available."""
    try:
        import pynwb
        import h5py
        return True
    except ImportError:
        return False


def download_dandi_dataset(
    dandiset_id: str = DANDI_DANDISET_ID,
    output_dir: Path = DANDI_RAW_PATH,
    version: str = "draft",
) -> Path:
    """Download DANDI dataset using dandi-cli.

    Args:
        dandiset_id: DANDI dataset ID (default: "000623")
        output_dir: Directory to save downloaded files
        version: Dataset version ("draft" or specific version)

    Returns:
        Path to downloaded dataset directory
    """
    import subprocess

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use dandi CLI to download
    cmd = [
        "dandi", "download",
        f"https://dandiarchive.org/dandiset/{dandiset_id}/{version}",
        "-o", str(output_dir),
    ]

    _print_primary(f"Downloading DANDI dataset {dandiset_id}...")
    _print_primary(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        _print_primary(f"Download failed: {result.stderr}")
        raise RuntimeError(f"Failed to download DANDI dataset: {result.stderr}")

    _print_primary(f"Dataset downloaded to: {output_dir}")
    return output_dir / dandiset_id


def list_dandi_nwb_files(
    data_dir: Path = DANDI_RAW_PATH,
    dandiset_id: str = DANDI_DANDISET_ID,
) -> List[Path]:
    """List all NWB files in the DANDI dataset directory.

    Args:
        data_dir: Base directory containing the dataset
        dandiset_id: DANDI dataset ID

    Returns:
        List of paths to NWB files
    """
    dataset_path = data_dir / dandiset_id
    if not dataset_path.exists():
        dataset_path = data_dir  # Try direct path

    nwb_files = sorted(dataset_path.glob("**/*.nwb"))

    if not nwb_files:
        raise FileNotFoundError(f"No NWB files found in {dataset_path}")

    return nwb_files


def load_dandi_nwb_file(
    nwb_path: Path,
    load_lfp: bool = True,
    load_ieeg: bool = True,
    load_spikes: bool = False,
    load_behavior: bool = False,
) -> Dict[str, Any]:
    """Load data from a single DANDI 000623 NWB file.

    Args:
        nwb_path: Path to the NWB file
        load_lfp: Whether to load LFP data (microwires)
        load_ieeg: Whether to load iEEG data (macroelectrodes)
        load_spikes: Whether to load spike times
        load_behavior: Whether to load behavioral data (eye tracking, etc.)

    Returns:
        Dictionary containing loaded data with keys:
            - subject_id: Subject identifier
            - lfp: LFP data array [n_channels, n_samples] (if load_lfp=True)
            - lfp_electrodes: Electrode info for LFP channels
            - ieeg: iEEG data array [n_channels, n_samples] (if load_ieeg=True)
            - ieeg_electrodes: Electrode info for iEEG channels
            - spikes: Dict of unit_id -> spike_times (if load_spikes=True)
            - behavior: Behavioral data dict (if load_behavior=True)
            - sampling_rate: Sampling rate in Hz
            - metadata: Session/subject metadata
    """
    if not check_dandi_dependencies():
        raise ImportError("pynwb and h5py required. Install with: pip install pynwb h5py")

    from pynwb import NWBHDF5IO

    nwb_path = Path(nwb_path)
    if not nwb_path.exists():
        raise FileNotFoundError(f"NWB file not found: {nwb_path}")

    result = {
        "file_path": str(nwb_path),
        "sampling_rate": DANDI_SAMPLING_RATE_HZ,
    }

    with NWBHDF5IO(str(nwb_path), "r") as io:
        nwbfile = io.read()

        # Extract subject info
        result["subject_id"] = nwbfile.subject.subject_id if nwbfile.subject else nwb_path.stem
        result["metadata"] = {
            "session_id": nwbfile.session_id,
            "session_description": nwbfile.session_description,
            "experimenter": list(nwbfile.experimenter) if nwbfile.experimenter else [],
            "institution": nwbfile.institution,
        }

        # Load electrode information
        if nwbfile.electrodes is not None:
            electrodes_df = nwbfile.electrodes.to_dataframe()
            result["electrodes"] = electrodes_df

        # Load LFP data from ecephys processing module
        # DANDI 000623 uses LFP_micro (microwires) and LFP_macro (macroelectrodes)
        if load_lfp:
            try:
                if "ecephys" in nwbfile.processing:
                    ecephys = nwbfile.processing["ecephys"]
                    # Try LFP_micro first (microwire recordings)
                    for lfp_name in ["LFP_micro", "LFP", "lfp"]:
                        if lfp_name in ecephys.data_interfaces:
                            lfp_module = ecephys.data_interfaces[lfp_name]
                            for name, es in lfp_module.electrical_series.items():
                                lfp_data = es.data[:]  # [time, channels]
                                result["lfp"] = np.array(lfp_data, dtype=np.float32).T  # [channels, time]
                                result["lfp_rate"] = es.rate if hasattr(es, 'rate') and es.rate else DANDI_SAMPLING_RATE_HZ
                                if hasattr(es, 'electrodes') and es.electrodes is not None:
                                    result["lfp_electrodes"] = es.electrodes.to_dataframe()
                                break
                            break
            except Exception as e:
                _print_primary(f"Warning: Could not load LFP data: {e}")

        # Load iEEG/macro data (macroelectrodes)
        if load_ieeg:
            try:
                if "ecephys" in nwbfile.processing:
                    ecephys = nwbfile.processing["ecephys"]
                    # Try LFP_macro first (DANDI 000623 format)
                    for ieeg_name in ["LFP_macro", "iEEG", "ieeg"]:
                        if ieeg_name in ecephys.data_interfaces:
                            ieeg_module = ecephys.data_interfaces[ieeg_name]
                            for name, es in ieeg_module.electrical_series.items():
                                ieeg_data = es.data[:]  # [time, channels]
                                result["ieeg"] = np.array(ieeg_data, dtype=np.float32).T  # [channels, time]
                                result["ieeg_rate"] = es.rate if hasattr(es, 'rate') and es.rate else DANDI_SAMPLING_RATE_HZ
                                if hasattr(es, 'electrodes') and es.electrodes is not None:
                                    result["ieeg_electrodes"] = es.electrodes.to_dataframe()
                                break
                            break
            except Exception as e:
                _print_primary(f"Warning: Could not load iEEG data: {e}")

        # Load spike data
        if load_spikes:
            try:
                if nwbfile.units is not None:
                    units_df = nwbfile.units.to_dataframe()
                    result["spikes"] = {}
                    for idx, row in units_df.iterrows():
                        if "spike_times" in row:
                            result["spikes"][idx] = np.array(row["spike_times"])
                    result["units_metadata"] = units_df.drop(columns=["spike_times"], errors="ignore")
            except Exception as e:
                _print_primary(f"Warning: Could not load spike data: {e}")

        # Load behavioral data
        if load_behavior:
            try:
                if "behavior" in nwbfile.processing:
                    behavior = nwbfile.processing["behavior"]
                    result["behavior"] = {}
                    for name, ts in behavior.data_interfaces.items():
                        if hasattr(ts, 'data'):
                            result["behavior"][name] = {
                                "data": np.array(ts.data[:]),
                                "timestamps": np.array(ts.timestamps[:]) if hasattr(ts, 'timestamps') and ts.timestamps is not None else None,
                            }
            except Exception as e:
                _print_primary(f"Warning: Could not load behavioral data: {e}")

    return result


def get_electrodes_by_region(
    electrodes_df: pd.DataFrame,
    target_regions: Optional[List[str]] = None,
) -> Dict[str, List[int]]:
    """Group electrode indices by brain region.

    Args:
        electrodes_df: DataFrame with electrode information (must have 'location' column)
        target_regions: List of regions to extract (None = all regions)

    Returns:
        Dictionary mapping region name to list of electrode indices
    """
    if "location" not in electrodes_df.columns:
        # Try alternative column names
        location_col = None
        for col in ["brain_region", "region", "area", "group_name"]:
            if col in electrodes_df.columns:
                location_col = col
                break
        if location_col is None:
            raise ValueError("No location/region column found in electrodes DataFrame")
    else:
        location_col = "location"

    region_electrodes = {}

    for i, (idx, row) in enumerate(electrodes_df.iterrows()):
        region = str(row[location_col]).lower().strip()

        # Normalize region names (handle DANDI 000623 naming convention)
        # Regions like "Left amygdala", "Right hippocampus" -> "amygdala", "hippocampus"
        if "amygdala" in region or "amy" in region:
            normalized = "amygdala"
        elif "hippocampus" in region or "hpc" in region or "hipp" in region:
            normalized = "hippocampus"
        elif "vmpfc" in region or "vmfc" in region:
            normalized = "medial_frontal_cortex"
        elif "acc" in region:
            normalized = "acc"
        elif "presma" in region or "sma" in region:
            normalized = "presma"
        elif "frontal" in region or "mfc" in region or "pfc" in region:
            normalized = "medial_frontal_cortex"
        else:
            normalized = region

        if target_regions is None or normalized in target_regions:
            if normalized not in region_electrodes:
                region_electrodes[normalized] = []
            # Use sequential index (position in dataframe) not the original electrode ID
            region_electrodes[normalized].append(i)

    return region_electrodes


def extract_region_signals(
    data: np.ndarray,
    electrodes_df: pd.DataFrame,
    source_region: str,
    target_region: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract signals from source and target brain regions.

    Args:
        data: Full data array [n_channels, n_samples]
        electrodes_df: Electrode information DataFrame
        source_region: Source region name (e.g., "amygdala")
        target_region: Target region name (e.g., "hippocampus")

    Returns:
        Tuple of (source_signals, target_signals) arrays
    """
    region_indices = get_electrodes_by_region(electrodes_df)

    if source_region not in region_indices:
        raise ValueError(f"Source region '{source_region}' not found. Available: {list(region_indices.keys())}")
    if target_region not in region_indices:
        raise ValueError(f"Target region '{target_region}' not found. Available: {list(region_indices.keys())}")

    source_idx = region_indices[source_region]
    target_idx = region_indices[target_region]

    source_signals = data[source_idx, :]
    target_signals = data[target_idx, :]

    return source_signals, target_signals


def load_dandi_subject(
    subject_id: str,
    data_dir: Path = DANDI_RAW_PATH,
    source_region: str = "amygdala",
    target_region: str = "hippocampus",
    zscore: bool = True,
) -> Dict[str, Any]:
    """Load and preprocess data for a single DANDI subject.

    Args:
        subject_id: Subject ID (e.g., "sub-CS41")
        data_dir: Directory containing NWB files
        source_region: Source brain region for translation
        target_region: Target brain region for translation
        zscore: Whether to z-score normalize the data

    Returns:
        Dictionary containing preprocessed data
    """
    # Find NWB file for this subject
    nwb_files = list_dandi_nwb_files(data_dir)
    subject_file = None

    for f in nwb_files:
        if subject_id in f.stem or subject_id.replace("sub-", "") in f.stem:
            subject_file = f
            break

    if subject_file is None:
        raise FileNotFoundError(f"No NWB file found for subject {subject_id}")

    # Load the NWB file
    data = load_dandi_nwb_file(subject_file, load_lfp=True, load_ieeg=True)

    # Determine which data to use (prefer LFP, fallback to iEEG)
    if "lfp" in data and data["lfp"] is not None:
        neural_data = data["lfp"]
        electrodes = data.get("lfp_electrodes", data.get("electrodes"))
    elif "ieeg" in data and data["ieeg"] is not None:
        neural_data = data["ieeg"]
        electrodes = data.get("ieeg_electrodes", data.get("electrodes"))
    else:
        raise ValueError(f"No LFP or iEEG data found for subject {subject_id}")

    # Extract regions
    source_signals, target_signals = extract_region_signals(
        neural_data, electrodes, source_region, target_region
    )

    # Z-score normalization
    if zscore:
        source_signals = (source_signals - source_signals.mean(axis=1, keepdims=True)) / (
            source_signals.std(axis=1, keepdims=True) + 1e-8
        )
        target_signals = (target_signals - target_signals.mean(axis=1, keepdims=True)) / (
            target_signals.std(axis=1, keepdims=True) + 1e-8
        )

    return {
        "subject_id": subject_id,
        "source": source_signals.astype(np.float32),
        "target": target_signals.astype(np.float32),
        "source_region": source_region,
        "target_region": target_region,
        "sampling_rate": data["sampling_rate"],
        "n_source_channels": source_signals.shape[0],
        "n_target_channels": target_signals.shape[0],
        "n_samples": source_signals.shape[1],
        "metadata": data["metadata"],
    }


class DANDIMovieDataset(Dataset):
    """PyTorch Dataset for DANDI 000623 movie watching iEEG data.

    Provides sliding window segments for neural signal translation between
    brain regions during naturalistic movie watching.

    Args:
        subjects_data: List of subject data dicts from load_dandi_subject()
        window_size: Size of each window in samples (default: 5000 = 5s at 1kHz)
        stride: Stride between windows (default: 2500 = 2.5s)
        zscore_per_window: Whether to z-score each window independently
        verbose: Whether to print info messages
        n_source_channels: Fixed number of source channels (None = use min across subjects)
        n_target_channels: Fixed number of target channels (None = use min across subjects)
    """

    def __init__(
        self,
        subjects_data: List[Dict[str, Any]],
        window_size: int = 5000,
        stride: int = 2500,
        zscore_per_window: bool = False,
        verbose: bool = True,
        n_source_channels: Optional[int] = None,
        n_target_channels: Optional[int] = None,
    ):
        self.window_size = window_size
        self.stride = stride
        self.zscore_per_window = zscore_per_window

        # Determine channel counts - use minimum across subjects to ensure consistent shapes
        if n_source_channels is None:
            self.n_source_channels = min(s["n_source_channels"] for s in subjects_data) if subjects_data else 0
        else:
            self.n_source_channels = n_source_channels

        if n_target_channels is None:
            self.n_target_channels = min(s["n_target_channels"] for s in subjects_data) if subjects_data else 0
        else:
            self.n_target_channels = n_target_channels

        # Build index of all windows across subjects
        self.windows = []  # List of (subject_idx, start_sample)

        for subj_idx, subj_data in enumerate(subjects_data):
            n_samples = subj_data["n_samples"]
            n_windows = (n_samples - window_size) // stride + 1

            for w in range(n_windows):
                start = w * stride
                self.windows.append((subj_idx, start))

        self.subjects_data = subjects_data

        if verbose:
            _print_primary(f"DANDIMovieDataset: {len(subjects_data)} subjects, "
                  f"{len(self.windows)} windows, "
                  f"window_size={window_size}, stride={stride}, "
                  f"source_ch={self.n_source_channels}, target_ch={self.n_target_channels}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        subj_idx, start = self.windows[idx]
        subj_data = self.subjects_data[subj_idx]

        end = start + self.window_size

        # Extract window and truncate to normalized channel counts
        # This ensures consistent tensor shapes across subjects
        source = subj_data["source"][:self.n_source_channels, start:end].copy()
        target = subj_data["target"][:self.n_target_channels, start:end].copy()

        # Optional per-window normalization
        if self.zscore_per_window:
            source = (source - source.mean(axis=1, keepdims=True)) / (
                source.std(axis=1, keepdims=True) + 1e-8
            )
            target = (target - target.mean(axis=1, keepdims=True)) / (
                target.std(axis=1, keepdims=True) + 1e-8
            )

        return {
            "source": torch.from_numpy(source).float(),
            "target": torch.from_numpy(target).float(),
            "subject_idx": torch.tensor(subj_idx),
            "start_sample": torch.tensor(start),
        }


def prepare_dandi_data(
    data_dir: Path = DANDI_RAW_PATH,
    source_region: str = "amygdala",
    target_region: str = "hippocampus",
    window_size: int = 5000,
    stride: int = 2500,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    zscore: bool = True,
    verbose: bool = True,
    min_channels: int = 12,
    # Explicit subject holdout for LOSO cross-validation
    val_subjects: Optional[List[str]] = None,
    test_subjects: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Complete data preparation pipeline for DANDI 000623 dataset.

    Args:
        data_dir: Directory containing NWB files
        source_region: Source brain region for translation
        target_region: Target brain region for translation
        window_size: Window size in samples
        stride: Stride between windows
        train_ratio: Fraction of subjects for training (ignored if val_subjects provided)
        val_ratio: Fraction of subjects for validation (ignored if val_subjects provided)
        test_ratio: Fraction of subjects for testing (ignored if test_subjects provided)
        seed: Random seed for reproducibility
        zscore: Whether to z-score normalize the data
        verbose: Whether to print progress messages (set False for non-primary processes)
        min_channels: Minimum channels required in both source and target (subjects with fewer are excluded)
        val_subjects: Explicit list of subjects for validation (for LOSO). Overrides val_ratio.
        test_subjects: Explicit list of subjects for testing (for LOSO). Overrides test_ratio.

    Returns:
        Dictionary containing train/val/test datasets and metadata

    Note:
        For LOSO cross-validation, use val_subjects to specify the held-out subject.
        All other subjects will be used for training. Example:
            prepare_dandi_data(val_subjects=["sub-CS41"], test_subjects=[])
    """
    if verbose:
        _print_primary(f"Preparing DANDI 000623 dataset...")
        _print_primary(f"  Source region: {source_region}")
        _print_primary(f"  Target region: {target_region}")

    # Get available subjects
    nwb_files = list_dandi_nwb_files(data_dir)
    all_subject_ids = []

    for f in nwb_files:
        # Extract subject ID from filename
        stem = f.stem
        if "sub-" in stem:
            subj_id = stem.split("_")[0]  # Get sub-CSXX part
        else:
            subj_id = stem
        if subj_id not in all_subject_ids:
            all_subject_ids.append(subj_id)

    all_subject_ids = sorted(all_subject_ids)  # Sort for reproducibility

    if verbose:
        _print_primary(f"  Found {len(all_subject_ids)} subjects: {all_subject_ids}")

    # Determine train/val/test split
    if val_subjects is not None or test_subjects is not None:
        # Explicit subject holdout mode (for LOSO)
        val_subjects = val_subjects or []
        test_subjects = test_subjects or []

        # Validate that specified subjects exist
        for subj in val_subjects + test_subjects:
            if subj not in all_subject_ids:
                raise ValueError(
                    f"Subject '{subj}' not found in dataset. "
                    f"Available: {all_subject_ids}"
                )

        # Check for overlap between val and test
        overlap = set(val_subjects) & set(test_subjects)
        if overlap:
            raise ValueError(
                f"Overlap between val and test subjects: {overlap}. "
                f"This would cause data leakage!"
            )

        # Training = all subjects not in val or test
        holdout_subjects = set(val_subjects) | set(test_subjects)
        train_subjects = [s for s in all_subject_ids if s not in holdout_subjects]

        if verbose:
            _print_primary(f"  [LOSO MODE] Explicit subject holdout:")
            _print_primary(f"    Train subjects ({len(train_subjects)}): {train_subjects}")
            _print_primary(f"    Val subjects ({len(val_subjects)}): {val_subjects}")
            _print_primary(f"    Test subjects ({len(test_subjects)}): {test_subjects}")
    else:
        # Random split mode (default)
        rng = np.random.default_rng(seed)
        subject_ids_shuffled = all_subject_ids.copy()
        rng.shuffle(subject_ids_shuffled)

        n_train = int(len(subject_ids_shuffled) * train_ratio)
        n_val = int(len(subject_ids_shuffled) * val_ratio)

        train_subjects = subject_ids_shuffled[:n_train]
        val_subjects = subject_ids_shuffled[n_train:n_train + n_val]
        test_subjects = subject_ids_shuffled[n_train + n_val:]

        if verbose:
            _print_primary(f"  [Random Split] seed={seed}")
            _print_primary(f"    Train subjects ({len(train_subjects)}): {train_subjects}")
            _print_primary(f"    Val subjects ({len(val_subjects)}): {val_subjects}")
            _print_primary(f"    Test subjects ({len(test_subjects)}): {test_subjects}")

    # Load data for each split
    def load_subjects(subject_list, split_name=""):
        data_list = []
        for subj_id in subject_list:
            try:
                subj_data = load_dandi_subject(
                    subj_id, data_dir, source_region, target_region, zscore
                )
                # Filter out subjects with too few channels
                n_src = subj_data['n_source_channels']
                n_tgt = subj_data['n_target_channels']
                if n_src < min_channels or n_tgt < min_channels:
                    if verbose:
                        _print_primary(f"    Skipping {subj_id}: only {n_src} source / {n_tgt} target channels (min={min_channels})")
                    continue
                data_list.append(subj_data)
                if verbose:
                    _print_primary(f"    Loaded {subj_id}: source={n_src}ch, target={n_tgt}ch, "
                          f"{subj_data['n_samples']} samples")
            except Exception as e:
                if verbose:
                    _print_primary(f"    Warning: Could not load {subj_id}: {e}")
        return data_list

    if verbose:
        _print_primary("\nLoading training subjects...")
    train_data = load_subjects(train_subjects, "train")

    if verbose:
        _print_primary("\nLoading validation subjects...")
    val_data = load_subjects(val_subjects, "val")

    if verbose:
        _print_primary("\nLoading test subjects...")
    test_data = load_subjects(test_subjects, "test")

    # Compute minimum channel counts across ALL subjects for consistent batching
    all_data = train_data + val_data + test_data
    if not all_data:
        raise ValueError("No subjects could be loaded from DANDI dataset")

    min_source_channels = min(s["n_source_channels"] for s in all_data)
    min_target_channels = min(s["n_target_channels"] for s in all_data)

    if verbose:
        _print_primary(f"\nNormalized channel counts: source={min_source_channels}, target={min_target_channels}")

    # Create datasets with consistent channel counts
    # Special handling for LOSO mode: when test_subjects provided but no val_subjects,
    # create val set by TEMPORALLY splitting training data (not random window split)
    loso_mode_no_val = (test_subjects is not None and len(test_subjects) > 0 and
                        (val_subjects is None or len(val_subjects) == 0))

    if loso_mode_no_val and len(train_data) > 0:
        # LOSO mode: Split raw samples TEMPORALLY first, then create windows
        # This prevents data leakage from overlapping windows
        train_portions = []
        val_portions = []
        total_train_samples = 0
        total_val_samples = 0

        for subj_data in train_data:
            n_samples = subj_data['n_samples']
            split_point = int(n_samples * 0.7)  # 70% train, 30% val

            # First 70% for training
            train_portions.append({
                'subject_id': subj_data['subject_id'],
                'source': subj_data['source'][:, :split_point],
                'target': subj_data['target'][:, :split_point],
                'source_region': subj_data['source_region'],
                'target_region': subj_data['target_region'],
                'sampling_rate': subj_data['sampling_rate'],
                'n_source_channels': subj_data['n_source_channels'],
                'n_target_channels': subj_data['n_target_channels'],
                'n_samples': split_point,
            })
            total_train_samples += split_point

            # Last 30% for validation
            val_portions.append({
                'subject_id': subj_data['subject_id'],
                'source': subj_data['source'][:, split_point:],
                'target': subj_data['target'][:, split_point:],
                'source_region': subj_data['source_region'],
                'target_region': subj_data['target_region'],
                'sampling_rate': subj_data['sampling_rate'],
                'n_source_channels': subj_data['n_source_channels'],
                'n_target_channels': subj_data['n_target_channels'],
                'n_samples': n_samples - split_point,
            })
            total_val_samples += (n_samples - split_point)

        if verbose:
            _print_primary(f"  Temporal split: {total_train_samples} train samples, {total_val_samples} val samples")

        # Now create windows from each portion (no overlap between train/val)
        train_dataset = DANDIMovieDataset(
            train_portions, window_size, stride, verbose=False,
            n_source_channels=min_source_channels, n_target_channels=min_target_channels,
        )
        val_dataset = DANDIMovieDataset(
            val_portions, window_size, stride, verbose=False,
            n_source_channels=min_source_channels, n_target_channels=min_target_channels,
        )

        if verbose:
            _print_primary(f"DANDIMovieDataset [LOSO]: {len(train_data)} subjects, "
                  f"{len(train_dataset)} train + {len(val_dataset)} val windows (NO overlap), "
                  f"window_size={window_size}, stride={stride}, "
                  f"source_ch={min_source_channels}, target_ch={min_target_channels}")
    else:
        train_dataset = DANDIMovieDataset(
            train_data, window_size, stride, verbose=verbose,
            n_source_channels=min_source_channels, n_target_channels=min_target_channels,
        )
        val_dataset = DANDIMovieDataset(
            val_data, window_size, stride, verbose=verbose,
            n_source_channels=min_source_channels, n_target_channels=min_target_channels,
        )

    test_dataset = DANDIMovieDataset(
        test_data, window_size, stride, verbose=verbose,
        n_source_channels=min_source_channels, n_target_channels=min_target_channels,
    )

    return {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
        "source_region": source_region,
        "target_region": target_region,
        "sampling_rate": DANDI_SAMPLING_RATE_HZ,
        "window_size": window_size,
        "stride": stride,
        "dataset_type": DatasetType.DANDI_MOVIE,
        "n_source_channels": min_source_channels,
        "n_target_channels": min_target_channels,
    }


def create_dandi_dataloaders(
    data_dir: Path = DANDI_RAW_PATH,
    source_region: str = "amygdala",
    target_region: str = "hippocampus",
    window_size: int = 5000,
    stride: int = 2500,
    batch_size: int = 32,
    num_workers: int = 4,
    distributed: bool = False,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """Create DataLoaders for DANDI 000623 dataset.

    Args:
        data_dir: Directory containing NWB files
        source_region: Source brain region
        target_region: Target brain region
        window_size: Window size in samples
        stride: Stride between windows
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        distributed: Whether to use distributed samplers
        seed: Random seed

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    # Prepare data
    data = prepare_dandi_data(
        data_dir=data_dir,
        source_region=source_region,
        target_region=target_region,
        window_size=window_size,
        stride=stride,
        seed=seed,
    )

    train_dataset = data["train_dataset"]
    val_dataset = data["val_dataset"]
    test_dataset = data["test_dataset"]

    # Create samplers for distributed training
    train_sampler = DistributedSampler(train_dataset, seed=seed) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=seed) if distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False, seed=seed) if distributed else None

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
    }

    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            drop_last=True,
            **loader_kwargs,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=val_sampler,
            drop_last=False,
            **loader_kwargs,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=test_sampler,
            drop_last=False,
            **loader_kwargs,
        ),
    }

    _print_primary(f"\nDANDI DataLoaders created:")
    _print_primary(f"  Train: {len(train_dataset)} windows, {len(dataloaders['train'])} batches")
    _print_primary(f"  Val: {len(val_dataset)} windows, {len(dataloaders['val'])} batches")
    _print_primary(f"  Test: {len(test_dataset)} windows, {len(dataloaders['test'])} batches")

    return dataloaders
