"""Shared infrastructure for all dataset modules.

Contains:
- Distributed-training helpers (_is_primary_rank, _print_primary)
- DatasetType enum
- _DATA_DIR (environment-configurable root for all datasets)
- Channel selection strategies used by ECoG and Boran loaders
- NormalizationStats dataclass with save/load
- compute_normalization / normalize / denormalize
- Cropping and time-axis utilities
- Generic label/info helpers (get_odor_name, get_label_name, get_data_info)
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

# Suppress hdmf namespace version warnings (harmless version mismatch in NWB files)
warnings.filterwarnings("ignore", message="Ignoring the following cached namespace")
warnings.filterwarnings("ignore", module="hdmf.spec.namespace")

import numpy as np
import torch
import torch.distributed as dist


# =============================================================================
# Distributed Training Helpers (to avoid 8x printing on multi-GPU)
# =============================================================================

def _is_primary_rank() -> bool:
    """Check if this is the primary rank (rank 0) or not in distributed mode.

    Returns True if:
    - Not in distributed training mode
    - In distributed mode and rank == 0

    Use this to gate print statements so they only execute once.
    """
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def _print_primary(*args, **kwargs):
    """Print only on primary rank to avoid duplicate output in distributed training."""
    if _is_primary_rank():
        print(*args, **kwargs)


# =============================================================================
# Dataset Type Enum
# =============================================================================

class DatasetType(Enum):
    """Supported dataset types."""
    OLFACTORY = "olfactory"      # OB/PCx dataset
    PFC_HPC = "pfc_hpc"          # PFC/Hippocampus (CA1) dataset
    DANDI_MOVIE = "dandi_movie"  # DANDI 000623: Human iEEG movie watching
    ECOG = "ecog"                # Miller ECoG Library: inter-region cortical translation
    BORAN_MTL = "boran_mtl"      # Boran et al. MTL Working Memory (depth electrodes)


# =============================================================================
# Data Directory (shared across all dataset modules)
# =============================================================================
# Set UNET_DATA_DIR to override the default data location
_DATA_DIR = Path(os.environ.get("UNET_DATA_DIR", "/data"))


# =============================================================================
# Olfactory Cropping Constants
# =============================================================================
# These derive from the olfactory timing parameters but are used generically
# by crop_to_target_torch / crop_to_target_np which are called from train.py.
SAMPLING_RATE_HZ = 1000
T_INPUT_START_S = 0.0
T_INPUT_END_S = 5.0
INPUT_START_IDX = int(T_INPUT_START_S * SAMPLING_RATE_HZ)

T_TARGET_START_S = 0.5
T_TARGET_END_S = 4.5
TARGET_START_IDX = int(T_TARGET_START_S * SAMPLING_RATE_HZ)
TARGET_END_IDX = int(T_TARGET_END_S * SAMPLING_RATE_HZ)
TARGET_WINDOW = TARGET_END_IDX - TARGET_START_IDX
CROP_START = TARGET_START_IDX - INPUT_START_IDX
CROP_END = CROP_START + TARGET_WINDOW

# PFC sampling rate (referenced by get_data_info)
PFC_SAMPLING_RATE_HZ = 1250


# =============================================================================
# Channel Selection (ECoG / Boran)
# =============================================================================

# Channel selection strategies for ECoG inter-region translation.
# When subjects have different channel counts, we need a consistent strategy
# to select K channels from N available (K <= N).
ECOG_CHANNEL_SELECTION_STRATEGIES = [
    "evenly_spaced",  # Sample channels at uniform spatial intervals (default)
    "variance",       # Pick highest-variance (most informative) channels
    "first",          # Take first K channels (original naive approach)
]


def _select_channels(
    data: np.ndarray,
    n_keep: int,
    strategy: str = "spatial_coverage",
    locs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Select n_keep channels from data using the given strategy.

    The Miller ECoG Library provides 3D electrode coordinates ('locs' field)
    for each channel. When available, spatial strategies use these to ensure
    consistent coverage across the electrode array, which is critical because
    different subjects have different electrode placements.

    Args:
        data: (n_channels, n_samples) array -- all channels for one region
        n_keep: Number of channels to select
        strategy: Selection method:
            - "spatial_coverage" (default): Use 3D electrode coordinates to
              select channels that maximally cover the spatial extent of the
              region. Falls back to "evenly_spaced" if locs unavailable.
            - "evenly_spaced": Uniform sampling across channel indices.
              Preserves spatial coverage when electrodes are on a regular grid.
            - "variance": Pick highest-variance channels (most neural signal).
              Excludes flat/dead channels. Maintains spatial order.
            - "first": Take the first n_keep channels (legacy behavior).
        locs: (n_channels, 3) array of 3D electrode coordinates, or None.
            Required for "spatial_coverage" strategy; ignored otherwise.

    Returns:
        (n_keep, n_samples) array of selected channels
    """
    n_channels = data.shape[0]
    if n_channels <= n_keep:
        return data  # Nothing to select

    if strategy == "spatial_coverage":
        if locs is not None and len(locs) >= n_channels:
            # Use electrode coordinates for spatially-aware selection.
            # Strategy: greedy farthest-point sampling -- start with the channel
            # closest to the centroid, then iteratively add the channel that is
            # farthest from all already-selected channels. This maximizes the
            # spatial coverage of the selected subset.
            coords = np.array(locs[:n_channels], dtype=np.float64)
            centroid = coords.mean(axis=0)
            # Start with channel closest to centroid
            dists_to_centroid = np.linalg.norm(coords - centroid, axis=1)
            selected = [int(np.argmin(dists_to_centroid))]

            for _ in range(n_keep - 1):
                # Distance from each unselected channel to nearest selected channel
                min_dists = np.full(n_channels, np.inf)
                for s in selected:
                    d = np.linalg.norm(coords - coords[s], axis=1)
                    min_dists = np.minimum(min_dists, d)
                # Already-selected channels get -inf so they won't be picked
                for s in selected:
                    min_dists[s] = -np.inf
                selected.append(int(np.argmax(min_dists)))

            indices = np.sort(selected)  # Maintain spatial order
        else:
            # Fallback: uniform sampling across channel indices
            indices = np.round(np.linspace(0, n_channels - 1, n_keep)).astype(int)
    elif strategy == "evenly_spaced":
        # Uniform spatial sampling -- preserves full spatial coverage
        indices = np.round(np.linspace(0, n_channels - 1, n_keep)).astype(int)
    elif strategy == "variance":
        # Pick highest-variance channels (most informative)
        channel_var = data.var(axis=1)
        top_k = np.argsort(channel_var)[-n_keep:]
        indices = np.sort(top_k)  # Maintain spatial order
    elif strategy == "first":
        indices = np.arange(n_keep)
    else:
        raise ValueError(
            f"Unknown channel selection strategy '{strategy}'. "
            f"Options: {ECOG_CHANNEL_SELECTION_STRATEGIES}"
        )

    return data[indices]


# =============================================================================
# Normalization Stats
# =============================================================================

@dataclass
class NormalizationStats:
    """Statistics for z-score normalization."""
    mean: np.ndarray
    std: np.ndarray

    def save(self, path: Path) -> None:
        payload = {"mean": self.mean.tolist(), "std": self.std.tolist()}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "NormalizationStats":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return NormalizationStats(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )


# =============================================================================
# Normalization Functions
# =============================================================================

def compute_normalization(windowed: np.ndarray, train_idx: np.ndarray) -> NormalizationStats:
    """Compute normalization statistics from training set only.

    Works for both dataset formats:
    - Olfactory: (trials, 2, channels, time) - normalizes over axis (0, 3)
    - PFC: (trials, channels, time) - normalizes over axis (0, 2)
    """
    subset = windowed[train_idx]
    if subset.ndim == 4:
        # Olfactory format: (trials, 2, channels, time)
        mean = subset.mean(axis=(0, 3), keepdims=True).astype(np.float32)
        std = subset.std(axis=(0, 3), keepdims=True).astype(np.float32)
    elif subset.ndim == 3:
        # PFC format: (trials, channels, time)
        mean = subset.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        std = subset.std(axis=(0, 2), keepdims=True).astype(np.float32)
    else:
        raise ValueError(f"Unexpected array shape: {subset.shape}")

    std[std < 1e-6] = 1e-6
    return NormalizationStats(mean=mean, std=std)


def normalize(windowed: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    """Apply z-score normalization."""
    normalized = (windowed - stats.mean) / stats.std
    return normalized.astype(np.float32)


def denormalize(normalized: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    """Reverse z-score normalization."""
    return normalized * stats.std + stats.mean


# =============================================================================
# Cropping / Time-Axis Utilities
# =============================================================================

def crop_to_target_torch(x: torch.Tensor) -> torch.Tensor:
    """Crop signal to target window (remove edge artifacts)."""
    return x[..., CROP_START:CROP_END]


def crop_to_target_np(x: np.ndarray) -> np.ndarray:
    """Crop numpy array to target window."""
    return x[..., CROP_START:CROP_END]


def time_axis(num_points: int, start_time: float = T_TARGET_START_S) -> np.ndarray:
    """Generate time axis for plotting."""
    return np.arange(num_points) / SAMPLING_RATE_HZ + start_time


# =============================================================================
# Generic Label / Info Helpers
# =============================================================================

def get_odor_name(vocab: Dict[str, int], odor_id: int) -> str:
    """Get odor name from ID."""
    for name, idx in vocab.items():
        if idx == odor_id:
            return name
    return f"odor_{odor_id}"


def get_label_name(vocab: Dict[str, int], label_id: int) -> str:
    """Get label name from ID (works for odors, trial types, etc)."""
    for name, idx in vocab.items():
        if idx == label_id:
            return name
    return f"label_{label_id}"


def get_data_info(data: Dict[str, Any]) -> Dict[str, Any]:
    """Get summary information about loaded data.

    Works for both olfactory and PFC datasets.
    """
    # Determine dataset type
    if "ob" in data:
        # Olfactory dataset
        return {
            "dataset_type": "olfactory",
            "n_trials": data["ob"].shape[0],
            "n_channels_source": data["ob"].shape[1],
            "n_channels_target": data["pcx"].shape[1],
            "n_timepoints": data["ob"].shape[2],
            "n_labels": data.get("n_odors", len(data["vocab"])),
            "label_names": list(data["vocab"].keys()),
            "train_size": len(data["train_idx"]),
            "val_size": len(data["val_idx"]),
            "test_size": len(data["test_idx"]),
        }
    elif "pfc" in data:
        # PFC dataset
        return {
            "dataset_type": "pfc_hpc",
            "n_trials": data["pfc"].shape[0],
            "n_channels_source": data["pfc"].shape[1],
            "n_channels_target": data["ca1"].shape[1],
            "n_timepoints": data["pfc"].shape[2],
            "n_labels": data.get("n_labels", len(data["vocab"])),
            "label_names": list(data["vocab"].keys()),
            "train_size": len(data["train_idx"]),
            "val_size": len(data["val_idx"]),
            "test_size": len(data["test_idx"]),
            "sampling_rate": data.get("sampling_rate", PFC_SAMPLING_RATE_HZ),
        }
    else:
        raise ValueError("Unknown data format")
