"""Miller ECoG Library inter-region cortical translation dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .base import (
    _DATA_DIR,
    ECOG_CHANNEL_SELECTION_STRATEGIES,
    NormalizationStats,
    _is_primary_rank,
    _print_primary,
    _select_channels,
    compute_normalization,
    normalize,
)


# =============================================================================
# Constants - Miller ECoG Library (Human Subdural ECoG)
# =============================================================================
# Reference: Miller, K.J. (2019). A library of human electrocorticographic
# data and analyses. Nature Human Behaviour, 3(11), 1225-1235.
# DOI: 10.1038/s41562-019-0678-3
# Repository: https://purl.stanford.edu/zk881ps0522
# Preprocessed data via Neuromatch Academy (OSF)

_ECOG_DATA_DIR = _DATA_DIR / "ECoG"
ECOG_SAMPLING_RATE_HZ = 1000  # All recordings at 1kHz (verified from actual data, fallback only)

# Available experiments with OSF download URLs
ECOG_EXPERIMENTS = {
    "fingerflex": "https://osf.io/5m47z/download",
    "faceshouses": "https://osf.io/argh7/download",
    "motor_imagery": "https://osf.io/ksqv8/download",
    "joystick_track": "https://osf.io/6jncm/download",
    "memory_nback": "https://osf.io/xfc7e/download",
}

# Brain lobes for region-based source/target pairing
# Raw lobe annotations in the data are e.g. "Frontal Lobe", "Temporal Lobe" etc.
# We normalize to lowercase single-word keys.
ECOG_BRAIN_LOBES = ["frontal", "temporal", "parietal", "occipital", "limbic"]


# =============================================================================
# Miller ECoG Library - Dataset and Loading Functions
# =============================================================================
# Inter-region cortical translation using subdural ECoG recordings.
# Electrodes are grouped by brain lobe (frontal, temporal, parietal, etc.)
# and paired as source -> target for neural signal translation.
#
# Data format (OSF/Neuromatch preprocessed NPZ files):
#   alldat = np.load('exp.npz', allow_pickle=True)['dat']
#   alldat.shape = (n_subjects, n_blocks)  — 2D object array
#   alldat[subj][block] -> dict with keys:
#     'V': float16 (n_samples, n_channels) — voltage data
#     'srate': int or [[int]] — sampling rate (format varies!)
#     'lobe': list of str — e.g. "Frontal Lobe", "Temporal Lobe"
#     'gyrus', 'Brodmann_Area', 'hemisphere', 'locs': anatomical info
#     (experiment-specific keys: 'dg', 'stim_id', 't_on', 't_off', etc.)
#
# IMPORTANT: Some experiments (fingerflex, joystick_track) store different
# patients as "blocks" of a single "subject" row. We detect this by checking
# if channel counts vary across blocks (different electrode grids = different
# patients). These blocks are unpacked into separate subjects automatically.


def _parse_ecog_lobe(raw_lobe: str) -> str:
    """Normalize a raw lobe annotation to a canonical lowercase name.

    The data contains strings like "Frontal Lobe", "Temporal Lobe",
    "Limbic Lobe", "Sub-lobar", "Anterior Lobe", etc.

    Mapping rules:
    - "Frontal Lobe" -> "frontal"
    - "Temporal Lobe" -> "temporal"
    - "Parietal Lobe" -> "parietal"
    - "Occipital Lobe" -> "occipital"
    - "Limbic Lobe" -> "limbic"
    - "Sub-lobar" -> "limbic" (insula, thalamus, basal ganglia — deep structures)
    - "Anterior Lobe" -> None (cerebellum — not cortical, excluded)
    - Other -> None (excluded with warning on first occurrence)

    Returns:
        Canonical lobe name, or None if the region should be excluded.
    """
    s = raw_lobe.strip().lower()
    for known in ("frontal", "temporal", "parietal", "occipital", "limbic"):
        if known in s:
            return known
    # Sub-lobar structures (insula, thalamus, basal ganglia) are anatomically
    # closest to limbic system / deep cortical structures
    if "sub-lobar" in s or "sub lobar" in s:
        return "limbic"
    # "Anterior Lobe" = cerebellum, not cortical ECoG — exclude
    if "anterior" in s:
        return None
    # Unknown annotation — exclude and warn
    if not hasattr(_parse_ecog_lobe, "_warned"):
        _parse_ecog_lobe._warned = set()
    if s not in _parse_ecog_lobe._warned:
        _parse_ecog_lobe._warned.add(s)
        _print_primary(f"  WARNING: Unrecognized lobe annotation '{raw_lobe}', excluding channel")
    return None


def _parse_ecog_srate(dat: dict) -> int:
    """Extract sampling rate from a block dict, handling format variations.

    The srate field can be: int, float, np.int64, np.ndarray([[1000]]),
    or missing entirely.
    """
    sr = dat.get("srate", ECOG_SAMPLING_RATE_HZ)
    if isinstance(sr, np.ndarray):
        return int(sr.flat[0])
    return int(sr)


def _enumerate_ecog_recordings(
    alldat: np.ndarray,
) -> List[Tuple[int, int, str]]:
    """Enumerate all individual recordings (patient x block) in an experiment.

    Some experiments pack multiple patients as blocks of 1 "subject" row
    (detectable when channel counts differ across blocks). This function
    returns a flat list of (subject_row, block_col, recording_id) where
    recording_id is unique per patient.

    For multi-subject experiments (n_subj > 1), only block 0 is used per
    subject (the primary/longest recording). For single-subject experiments
    where blocks represent different patients (different channel counts),
    each block becomes a separate recording.

    Returns:
        List of (row_idx, col_idx, recording_id) tuples
    """
    n_subj, n_blocks = alldat.shape
    recordings = []

    for si in range(n_subj):
        # Check if blocks within this subject have varying channel counts
        # (indicating they are actually different patients)
        block_channels = []
        for bi in range(n_blocks):
            dat = alldat[si][bi]
            if dat is not None and "V" in dat:
                block_channels.append(np.float32(dat["V"]).shape[1])

        blocks_are_patients = (
            len(set(block_channels)) > 1 and n_subj == 1
        )

        if blocks_are_patients:
            # Single-subject experiment where blocks = different patients
            for bi in range(n_blocks):
                dat = alldat[si][bi]
                if dat is None or "V" not in dat:
                    continue
                rec_id = f"ecog_s{si:02d}_b{bi:02d}"
                recordings.append((si, bi, rec_id))
        elif n_subj > 1:
            # Multi-subject experiment: use block 0 only per subject
            dat = alldat[si][0]
            if dat is not None and "V" in dat:
                rec_id = f"ecog_s{si:02d}"
                recordings.append((si, 0, rec_id))
        else:
            # Single subject, single block (or identical channel counts)
            for bi in range(n_blocks):
                dat = alldat[si][bi]
                if dat is None or "V" not in dat:
                    continue
                rec_id = f"ecog_s{si:02d}_b{bi:02d}"
                recordings.append((si, bi, rec_id))

    return recordings


def list_ecog_subjects(
    data_dir: Optional[Path] = None,
    experiment: str = "fingerflex",
) -> List[str]:
    """List available subject/recording identifiers for an ECoG experiment.

    For multi-subject experiments (faceshouses, motor_imagery, memory_nback),
    returns one ID per subject using block 0.
    For single-subject experiments where blocks are different patients
    (fingerflex, joystick_track), returns one ID per block.

    Args:
        data_dir: Directory containing .npz files (default: _ECOG_DATA_DIR)
        experiment: Experiment name

    Returns:
        List of recording identifiers like ["ecog_s00", "ecog_s01", ...] or
        ["ecog_s00_b00", "ecog_s00_b01", ...] for block-as-patient experiments.
    """
    data_dir = data_dir or _ECOG_DATA_DIR
    filepath = data_dir / f"{experiment}.npz"

    if not filepath.exists():
        raise FileNotFoundError(
            f"ECoG data file not found: {filepath}\n"
            f"Run: python scripts/download_ecog.py --experiments {experiment}"
        )

    alldat = np.load(filepath, allow_pickle=True)["dat"]
    recordings = _enumerate_ecog_recordings(alldat)

    # _enumerate_ecog_recordings already deduplicates: for multi-subject
    # experiments it yields only block 0 per subject.
    return [rec_id for _, _, rec_id in recordings]


def _get_ecog_region_channels(
    dat: dict,
    source_region: str,
    target_region: str,
) -> Tuple[List[int], List[int]]:
    """Get channel indices for source and target brain regions.

    Electrodes are grouped by their anatomical lobe annotation.
    Raw lobe strings (e.g. "Frontal Lobe") are normalized via _parse_ecog_lobe.

    Args:
        dat: Single block data dict from the .npz file
        source_region: Canonical lobe name (e.g., "frontal")
        target_region: Canonical lobe name (e.g., "temporal")

    Returns:
        Tuple of (source_channel_indices, target_channel_indices)
    """
    if "lobe" not in dat:
        return [], []

    V = np.float32(dat["V"])
    n_channels = V.shape[1]
    lobes = [_parse_ecog_lobe(str(l)) for l in dat["lobe"]]

    if len(lobes) != n_channels:
        _print_primary(
            f"  WARNING: lobe annotations ({len(lobes)}) != channel count ({n_channels}), "
            f"using min({len(lobes)}, {n_channels})"
        )

    src = source_region.lower()
    tgt = target_region.lower()

    source_chs = [i for i, l in enumerate(lobes) if l == src and i < n_channels]
    target_chs = [i for i, l in enumerate(lobes) if l == tgt and i < n_channels]

    return source_chs, target_chs


def load_ecog_subject(
    subject_idx: int = 0,
    block_idx: int = 0,
    data_dir: Optional[Path] = None,
    experiment: str = "fingerflex",
    source_region: str = "frontal",
    target_region: str = "temporal",
    zscore: bool = True,
    min_channels: int = 4,
    _alldat: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Load a single recording's ECoG data for inter-region translation.

    Groups electrodes by brain lobe and creates source/target pairs.

    Args:
        subject_idx: Subject row index in the NPZ array
        block_idx: Block column index in the NPZ array
        data_dir: Directory containing .npz files
        experiment: Experiment name
        source_region: Source brain lobe (canonical name)
        target_region: Target brain lobe (canonical name)
        zscore: Whether to z-score normalize the data
        min_channels: Minimum channels required per region
        _alldat: Pre-loaded alldat array (avoids re-reading the file)

    Returns:
        Dict with keys: source, target, subject_id, n_source_channels,
        n_target_channels, n_samples, metadata. Returns None if the
        recording doesn't have enough channels in both regions.
    """
    if _alldat is None:
        data_dir = data_dir or _ECOG_DATA_DIR
        filepath = data_dir / f"{experiment}.npz"
        if not filepath.exists():
            raise FileNotFoundError(
                f"ECoG data file not found: {filepath}\n"
                f"Run: python scripts/download_ecog.py --experiments {experiment}"
            )
        _alldat = np.load(filepath, allow_pickle=True)["dat"]

    if subject_idx >= _alldat.shape[0]:
        return None
    if block_idx >= _alldat.shape[1]:
        return None

    dat = _alldat[subject_idx][block_idx]
    if dat is None or "V" not in dat:
        return None

    # Get voltage data (stored as float16, convert to float32)
    V = np.float32(dat["V"])  # (n_samples, n_channels)

    # Get region channel indices
    source_chs, target_chs = _get_ecog_region_channels(dat, source_region, target_region)

    if len(source_chs) < min_channels or len(target_chs) < min_channels:
        _print_primary(
            f"  S{subject_idx} B{block_idx}: insufficient channels "
            f"({source_region}={len(source_chs)}, {target_region}={len(target_chs)}), "
            f"need >= {min_channels} each, skipping"
        )
        return None

    # Extract source and target signals: (channels, samples)
    source = V[:, source_chs].T.copy()  # (n_source_channels, n_samples)
    target = V[:, target_chs].T.copy()  # (n_target_channels, n_samples)

    # Extract electrode coordinates for spatial channel selection
    # Miller ECoG Library provides 3D positions in 'locs' field
    source_locs = None
    target_locs = None
    if "locs" in dat:
        all_locs = np.array(dat["locs"], dtype=np.float64)
        if all_locs.ndim == 2 and all_locs.shape[0] >= V.shape[1]:
            source_locs = all_locs[source_chs]
            target_locs = all_locs[target_chs]

    # Extract gyrus and Brodmann area per selected channel (for metadata)
    source_gyri = None
    target_gyri = None
    if "gyrus" in dat:
        all_gyri = [str(g) for g in dat["gyrus"]]
        source_gyri = [all_gyri[i] for i in source_chs if i < len(all_gyri)]
        target_gyri = [all_gyri[i] for i in target_chs if i < len(all_gyri)]

    source_brodmann = None
    target_brodmann = None
    if "Brodmann_Area" in dat:
        all_ba = dat["Brodmann_Area"]
        source_brodmann = [all_ba[i] for i in source_chs if i < len(all_ba)]
        target_brodmann = [all_ba[i] for i in target_chs if i < len(all_ba)]

    # Z-score per channel
    if zscore:
        src_mean = source.mean(axis=1, keepdims=True)
        src_std = source.std(axis=1, keepdims=True) + 1e-8
        source = (source - src_mean) / src_std

        tgt_mean = target.mean(axis=1, keepdims=True)
        tgt_std = target.std(axis=1, keepdims=True) + 1e-8
        target = (target - tgt_mean) / tgt_std

    subject_id = f"ecog_s{subject_idx:02d}" if _alldat.shape[0] > 1 else f"ecog_s{subject_idx:02d}_b{block_idx:02d}"
    srate = _parse_ecog_srate(dat)

    metadata = {
        "experiment": experiment,
        "subject_idx": subject_idx,
        "block_idx": block_idx,
        "source_region": source_region,
        "target_region": target_region,
        "n_source_channels_raw": len(source_chs),
        "n_target_channels_raw": len(target_chs),
        "srate": srate,
        "source_gyri": source_gyri,
        "target_gyri": target_gyri,
        "source_brodmann": source_brodmann,
        "target_brodmann": target_brodmann,
    }

    return {
        "source": source,
        "target": target,
        "source_locs": source_locs,
        "target_locs": target_locs,
        "subject_id": subject_id,
        "n_source_channels": len(source_chs),
        "n_target_channels": len(target_chs),
        "n_samples": V.shape[0],
        "metadata": metadata,
    }


class ECoGDataset(Dataset):
    """PyTorch Dataset for Miller ECoG Library inter-region translation.

    Provides sliding window segments from ECoG recordings for neural signal
    translation between brain regions (e.g., frontal -> temporal cortex).

    Args:
        subjects_data: List of subject data dicts from load_ecog_subject()
        window_size: Size of each window in samples (default: 5000 = 5s at 1kHz)
        stride: Stride between windows (default: 2500 = 2.5s)
        zscore_per_window: Whether to z-score each window independently
        verbose: Whether to print info messages
        n_source_channels: Fixed number of source channels (None = use min)
        n_target_channels: Fixed number of target channels (None = use min)
        channel_selection: Strategy for selecting channels when a subject has
            more than n_source/target_channels. Options:
            - "evenly_spaced" (default): Uniform spatial sampling across the
              electrode array. Ensures consistent spatial coverage regardless
              of how many channels each subject has.
            - "variance": Pick highest-variance channels (most neural signal).
            - "first": Take first N channels (legacy behavior).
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
        channel_selection: str = "evenly_spaced",
    ):
        self.window_size = window_size
        self.stride = stride
        self.zscore_per_window = zscore_per_window

        # Determine channel counts - use minimum across subjects for consistent shapes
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
            n_windows = max(0, (n_samples - window_size) // stride + 1)

            for w in range(n_windows):
                start = w * stride
                self.windows.append((subj_idx, start))

        # Select channels using the chosen strategy
        self.subjects_data = []
        for s in subjects_data:
            src = _select_channels(
                s["source"], self.n_source_channels, channel_selection,
                locs=s.get("source_locs"),
            )
            tgt = _select_channels(
                s["target"], self.n_target_channels, channel_selection,
                locs=s.get("target_locs"),
            )
            # Ensure contiguous for fast window slicing
            if not src.flags['C_CONTIGUOUS']:
                src = np.ascontiguousarray(src)
            if not tgt.flags['C_CONTIGUOUS']:
                tgt = np.ascontiguousarray(tgt)
            self.subjects_data.append({
                "source": src,
                "target": tgt,
                "subject_id": s.get("subject_id", ""),
            })

        if verbose:
            _print_primary(
                f"ECoGDataset: {len(subjects_data)} recordings, "
                f"{len(self.windows)} windows, "
                f"window_size={window_size}, stride={stride}, "
                f"source_ch={self.n_source_channels}, target_ch={self.n_target_channels}, "
                f"channel_selection={channel_selection}"
            )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        subj_idx, start = self.windows[idx]
        subj_data = self.subjects_data[subj_idx]

        end = start + self.window_size

        # Extract window (channels already pre-sliced in __init__)
        source = subj_data["source"][:, start:end].copy()
        target = subj_data["target"][:, start:end].copy()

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


def prepare_ecog_data(
    data_dir: Optional[Path] = None,
    experiment: str = "fingerflex",
    source_region: str = "frontal",
    target_region: str = "temporal",
    window_size: int = 5000,
    stride: int = 2500,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    zscore: bool = True,
    verbose: bool = True,
    min_channels: int = 4,
    val_subjects: Optional[List[str]] = None,
    test_subjects: Optional[List[str]] = None,
    channel_selection: str = "spatial_coverage",
) -> Dict[str, Any]:
    """Complete data preparation pipeline for Miller ECoG Library.

    Loads ECoG data, groups electrodes by brain lobe, and creates
    train/val/test datasets for inter-region neural signal translation.

    Handles the two data layout patterns in the NPZ files:
    - Multi-subject: alldat.shape = (N, B) where N > 1 subjects, B blocks each.
      Each subject uses block 0 (longest/primary recording).
    - Single-subject with block-as-patient: alldat.shape = (1, B) where blocks
      have different channel counts (= different patients). Each block becomes
      a separate "subject" for LOSO.

    Args:
        data_dir: Directory containing .npz files
        experiment: Experiment name (fingerflex, faceshouses, etc.)
        source_region: Source brain lobe for translation
        target_region: Target brain lobe for translation
        window_size: Window size in samples
        stride: Stride between windows
        train_ratio: Fraction of subjects for training
        val_ratio: Fraction of subjects for validation
        seed: Random seed
        zscore: Whether to z-score normalize
        verbose: Whether to print progress
        min_channels: Minimum channels required per region
        val_subjects: Explicit subjects for validation (LOSO mode)
        test_subjects: Explicit subjects for testing (LOSO mode)

    Returns:
        Dictionary with train/val/test datasets and metadata
    """
    data_dir = data_dir or _ECOG_DATA_DIR

    if verbose:
        _print_primary(f"Preparing ECoG Library dataset...")
        _print_primary(f"  Experiment: {experiment}")
        _print_primary(f"  Data directory: {data_dir}")
        _print_primary(f"  Source region: {source_region}")
        _print_primary(f"  Target region: {target_region}")

    # Load NPZ file once
    filepath = data_dir / f"{experiment}.npz"
    if not filepath.exists():
        raise FileNotFoundError(
            f"ECoG data file not found: {filepath}\n"
            f"Run: python scripts/download_ecog.py --experiments {experiment}"
        )

    alldat = np.load(filepath, allow_pickle=True)["dat"]
    recordings = _enumerate_ecog_recordings(alldat)

    if verbose:
        _print_primary(f"  NPZ shape: {alldat.shape} ({len(recordings)} recordings)")

    # In LOSO mode with temporal split, defer z-scoring to after split
    # to prevent val statistics leaking into training normalization.
    loso_mode_no_val_precheck = (
        test_subjects is not None and len(test_subjects) > 0 and
        (val_subjects is None or len(val_subjects) == 0)
    )
    load_zscore = False if (zscore and loso_mode_no_val_precheck) else zscore

    # Load each recording
    subjects_data = []
    valid_subject_ids = []

    for si, bi, rec_id in recordings:
        subj_data = load_ecog_subject(
            subject_idx=si,
            block_idx=bi,
            experiment=experiment,
            source_region=source_region,
            target_region=target_region,
            zscore=load_zscore,
            min_channels=min_channels,
            _alldat=alldat,
        )
        if subj_data is not None:
            # Override subject_id with the recording_id from enumeration
            subj_data["subject_id"] = rec_id
            subjects_data.append(subj_data)
            valid_subject_ids.append(rec_id)

    if verbose:
        _print_primary(f"  Valid recordings: {len(valid_subject_ids)}/{len(recordings)}")
        _print_primary(f"  IDs: {valid_subject_ids}")

    if len(valid_subject_ids) < 3:
        raise ValueError(
            f"Need at least 3 valid recordings for train/val/test split, "
            f"but only {len(valid_subject_ids)} have >= {min_channels} "
            f"channels in both {source_region} and {target_region}. "
            f"Try different region pairs or a different experiment."
        )

    # Determine train/val/test split
    if val_subjects is not None or test_subjects is not None:
        # Explicit subject holdout (LOSO mode)
        val_subjects = val_subjects or []
        test_subjects = test_subjects or []

        for subj in val_subjects + test_subjects:
            if subj not in valid_subject_ids:
                raise ValueError(
                    f"Subject '{subj}' not found in valid recordings. "
                    f"Available: {valid_subject_ids}"
                )

        holdout = set(val_subjects) | set(test_subjects)
        train_subject_ids = [s for s in valid_subject_ids if s not in holdout]
        val_subject_ids = val_subjects
        test_subject_ids = test_subjects

        if verbose:
            _print_primary(f"  [LOSO MODE] Explicit subject holdout:")
            _print_primary(f"    Train: {train_subject_ids}")
            _print_primary(f"    Val: {val_subject_ids}")
            _print_primary(f"    Test: {test_subject_ids}")
    else:
        # Random split
        rng = np.random.default_rng(seed)
        indices = list(range(len(valid_subject_ids)))
        rng.shuffle(indices)

        n_train = max(1, int(len(indices) * train_ratio))
        n_val = max(1, int(len(indices) * val_ratio))

        train_subject_ids = [valid_subject_ids[i] for i in indices[:n_train]]
        val_subject_ids = [valid_subject_ids[i] for i in indices[n_train:n_train + n_val]]
        test_subject_ids = [valid_subject_ids[i] for i in indices[n_train + n_val:]]

        if not test_subject_ids and len(val_subject_ids) > 1:
            test_subject_ids = [val_subject_ids.pop()]

        if verbose:
            _print_primary(f"  Random split:")
            _print_primary(f"    Train ({len(train_subject_ids)}): {train_subject_ids}")
            _print_primary(f"    Val ({len(val_subject_ids)}): {val_subject_ids}")
            _print_primary(f"    Test ({len(test_subject_ids)}): {test_subject_ids}")

    # Build subject data lists for each split
    subj_id_to_data = {s["subject_id"]: s for s in subjects_data}
    train_data = [subj_id_to_data[sid] for sid in train_subject_ids]
    val_data = [subj_id_to_data[sid] for sid in val_subject_ids]
    test_data = [subj_id_to_data[sid] for sid in test_subject_ids]

    # Determine normalized channel counts across ALL valid recordings.
    # Using min ensures consistent tensor shapes. Subjects with more channels
    # get truncated to this count (first N channels in grid order).
    all_n_src = [s["n_source_channels"] for s in subjects_data]
    all_n_tgt = [s["n_target_channels"] for s in subjects_data]
    n_source_channels = min(all_n_src)
    n_target_channels = min(all_n_tgt)

    if verbose:
        _print_primary(f"  Channel counts per subject ({source_region}): {all_n_src}")
        _print_primary(f"  Channel counts per subject ({target_region}): {all_n_tgt}")
        _print_primary(f"  Normalized to min: source={n_source_channels}, target={n_target_channels}")
        if max(all_n_src) > 2 * n_source_channels or max(all_n_tgt) > 2 * n_target_channels:
            _print_primary(
                f"  WARNING: Large channel count disparity! "
                f"Source range: {n_source_channels}-{max(all_n_src)}, "
                f"Target range: {n_target_channels}-{max(all_n_tgt)}. "
                f"Consider raising min_channels to exclude low-channel subjects."
            )

    # Create datasets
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

            src_train = subj_data['source'][:, :split_point]
            tgt_train = subj_data['target'][:, :split_point]
            src_val = subj_data['source'][:, split_point:]
            tgt_val = subj_data['target'][:, split_point:]

            # Re-normalize each portion independently to prevent data leakage.
            # The global z-score in load_ecog_subject used full-recording stats,
            # which leaks val statistics into train. Re-normalize from raw scale.
            if zscore:
                # Train portion: normalize using only train statistics
                src_mean = src_train.mean(axis=1, keepdims=True)
                src_std = src_train.std(axis=1, keepdims=True) + 1e-8
                src_train = (src_train - src_mean) / src_std
                tgt_mean = tgt_train.mean(axis=1, keepdims=True)
                tgt_std = tgt_train.std(axis=1, keepdims=True) + 1e-8
                tgt_train = (tgt_train - tgt_mean) / tgt_std

                # Val portion: normalize using TRAIN statistics (no leakage)
                src_val = (src_val - src_mean) / src_std
                tgt_val = (tgt_val - tgt_mean) / tgt_std

            train_portions.append({
                'subject_id': subj_data['subject_id'],
                'source': src_train,
                'target': tgt_train,
                'n_source_channels': subj_data['n_source_channels'],
                'n_target_channels': subj_data['n_target_channels'],
                'n_samples': split_point,
                'metadata': subj_data['metadata'],
            })
            total_train_samples += split_point

            val_portions.append({
                'subject_id': subj_data['subject_id'],
                'source': src_val,
                'target': tgt_val,
                'n_source_channels': subj_data['n_source_channels'],
                'n_target_channels': subj_data['n_target_channels'],
                'n_samples': n_samples - split_point,
                'metadata': subj_data['metadata'],
            })
            total_val_samples += (n_samples - split_point)

        if verbose:
            _print_primary(f"  Temporal split: {total_train_samples} train samples, {total_val_samples} val samples")

        train_dataset = ECoGDataset(
            train_portions, window_size=window_size, stride=stride,
            n_source_channels=n_source_channels, n_target_channels=n_target_channels,
            channel_selection=channel_selection, verbose=verbose,
        )
        val_dataset = ECoGDataset(
            val_portions, window_size=window_size, stride=window_size,
            n_source_channels=n_source_channels, n_target_channels=n_target_channels,
            channel_selection=channel_selection, verbose=verbose,
        )

        if verbose:
            _print_primary(f"ECoGDataset [LOSO]: {len(train_data)} subjects, "
                  f"{len(train_dataset)} train + {len(val_dataset)} val windows (NO overlap), "
                  f"window_size={window_size}, stride={stride}, "
                  f"source_ch={n_source_channels}, target_ch={n_target_channels}")
    else:
        train_dataset = ECoGDataset(
            train_data, window_size=window_size, stride=stride,
            n_source_channels=n_source_channels, n_target_channels=n_target_channels,
            channel_selection=channel_selection, verbose=verbose,
        )
        val_dataset = ECoGDataset(
            val_data, window_size=window_size, stride=window_size,
            n_source_channels=n_source_channels, n_target_channels=n_target_channels,
            channel_selection=channel_selection, verbose=verbose,
        )

    # In LOSO mode, data was loaded without z-scoring to prevent leakage.
    # Normalize test data per-channel using its own statistics.
    if loso_mode_no_val and zscore:
        for subj_data in test_data:
            src = subj_data['source']
            tgt = subj_data['target']
            subj_data['source'] = (src - src.mean(axis=1, keepdims=True)) / (src.std(axis=1, keepdims=True) + 1e-8)
            subj_data['target'] = (tgt - tgt.mean(axis=1, keepdims=True)) / (tgt.std(axis=1, keepdims=True) + 1e-8)

    test_dataset = ECoGDataset(
        test_data, window_size=window_size, stride=window_size,
        n_source_channels=n_source_channels, n_target_channels=n_target_channels,
        channel_selection=channel_selection, verbose=verbose,
    )

    return {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "n_source_channels": n_source_channels,
        "n_target_channels": n_target_channels,
        "all_subjects": valid_subject_ids,
        "train_subjects": train_subject_ids,
        "val_subjects": val_subject_ids,
        "test_subjects": test_subject_ids,
        "experiment": experiment,
        "source_region": source_region,
        "target_region": target_region,
        "sampling_rate": _parse_ecog_srate(alldat[0, 0]) if alldat.size > 0 else ECOG_SAMPLING_RATE_HZ,
    }
