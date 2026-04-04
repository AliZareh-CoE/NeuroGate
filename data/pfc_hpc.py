"""PFC/Hippocampus (CA1) dataset loading and preprocessing.

This module handles all data operations for the prefrontal cortex / hippocampal
dataset:
- Loading PFC/CA1 recordings from .npy files
- Trial metadata and label loading from CSV
- Stratified and session-based train/val/test splits
- Normalization (z-score per channel)
- PyTorch Dataset classes for paired and sliding-window data

Dataset details:
    Shape: (trials, 6250, 96) at 1.25 kHz
    Channels 0-63: PFC, 64-95: CA1
    Labels: trial_type (Right/Left)
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.model_selection import StratifiedShuffleSplit

from .base import (
    _DATA_DIR,
    _is_primary_rank,
    _print_primary,
    NormalizationStats,
    compute_normalization,
    normalize,
    denormalize,
)


# =============================================================================
# Constants - PFC/Hippocampus Dataset
# =============================================================================
_PFC_DATA_DIR = _DATA_DIR / "pfc" / "processed_data"
PFC_DATA_PATH = _PFC_DATA_DIR / "neural_data.npy"
PFC_META_PATH = _PFC_DATA_DIR / "metadata.csv"
PFC_TRAIN_SPLIT_PATH = _PFC_DATA_DIR / "train_indices.npy"
PFC_VAL_SPLIT_PATH = _PFC_DATA_DIR / "val_indices.npy"
PFC_TEST_SPLIT_PATH = _PFC_DATA_DIR / "test_indices.npy"

# PFC dataset specifics
PFC_SAMPLING_RATE_HZ = 1250
PFC_DURATION_S = 5.0
PFC_TIME_POINTS = 6250  # 5.0 * 1250
PFC_TOTAL_CHANNELS = 96
PFC_CHANNELS = 64       # Channels 0-63
CA1_CHANNELS = 32       # Channels 64-95
PFC_CHANNEL_START = 0
PFC_CHANNEL_END = 64
CA1_CHANNEL_START = 64
CA1_CHANNEL_END = 96

# Trial type labels for PFC dataset
NUM_TRIAL_TYPES = 2  # Right, Left


# =============================================================================
# Data Loading Functions
# =============================================================================

def load_pfc_signals(path: Path = PFC_DATA_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Load PFC/Hippocampus neural signals from .npy file.

    Input shape from file: (trials, time, channels) = (494, 6250, 96)
    - trials: 494 distinct trials
    - time: 6250 time steps (5.0 seconds at 1250 Hz)
    - channels: 96 total
        - Indices 0-63: Prefrontal Cortex (PFC)
        - Indices 64-95: Hippocampus (CA1)

    Returns:
        pfc: PFC signals array [n_samples, channels, time] = [494, 64, 6250]
        ca1: CA1 signals array [n_samples, channels, time] = [494, 32, 6250]
    """
    if not path.exists():
        raise FileNotFoundError(f"PFC signal file not found: {path}")

    arr = np.load(path).astype(np.float32)

    if arr.ndim != 3:
        raise ValueError(f"Expected shape (trials, time, channels), got {arr.shape}")

    n_trials, n_time, n_channels = arr.shape
    _print_primary(f"Loaded PFC data: {n_trials} trials, {n_time} time points, {n_channels} channels")

    if n_channels != PFC_TOTAL_CHANNELS:
        raise ValueError(f"Expected {PFC_TOTAL_CHANNELS} channels, got {n_channels}")

    # Transpose from (trials, time, channels) to (trials, channels, time)
    arr = arr.transpose(0, 2, 1)  # Now: (494, 96, 6250)

    # Split into PFC and CA1
    pfc = arr[:, PFC_CHANNEL_START:PFC_CHANNEL_END, :]  # (494, 64, 6250)
    ca1 = arr[:, CA1_CHANNEL_START:CA1_CHANNEL_END, :]  # (494, 32, 6250)

    _print_primary(f"Split into PFC: {pfc.shape}, CA1: {ca1.shape}")

    return pfc, ca1


def load_pfc_metadata(
    csv_path: Path = PFC_META_PATH,
    num_trials: Optional[int] = None
) -> Tuple[np.ndarray, Dict[str, int], pd.DataFrame]:
    """Load PFC trial metadata from CSV file.

    The CSV contains:
        - session: Recording session ID (e.g., 'EE.049')
        - rat: Subject ID (e.g., 'EE')
        - trial_id: Original trial index within session
        - trial_type: Task condition ('Right' or 'Left')
        - original_duration: Raw length before processing
        - status: How trial was fitted to 5s window

    Returns:
        trial_types: Array of integer trial type IDs (0=Left, 1=Right or similar)
        vocab: Mapping from trial type name to ID
        df: Full metadata DataFrame for additional filtering
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"PFC metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "trial_type" not in df.columns:
        raise ValueError("CSV must contain 'trial_type' column")

    if num_trials is not None and len(df) != num_trials:
        raise ValueError(f"Metadata count ({len(df)}) must match trials ({num_trials})")

    # Create vocabulary for trial types
    trial_type_names = df["trial_type"].astype(str).tolist()
    vocab: Dict[str, int] = {}
    ids = np.empty(len(trial_type_names), dtype=np.int64)

    for idx, name in enumerate(trial_type_names):
        if name not in vocab:
            vocab[name] = len(vocab)
        ids[idx] = vocab[name]

    _print_primary(f"PFC trial types: {vocab}")
    _print_primary(f"Trial type distribution: {np.bincount(ids)}")

    return ids, vocab, df


def load_pfc_session_ids(
    csv_path: Path = PFC_META_PATH,
    num_trials: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    """Load session IDs from PFC metadata for session-based splitting.

    Args:
        csv_path: Path to metadata CSV
        num_trials: Expected number of trials (for validation)

    Returns:
        session_ids: Array of integer session indices for each trial
        session_to_idx: Dict mapping session name -> integer index
        idx_to_session: Dict mapping integer index -> session name
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "session" not in df.columns:
        raise ValueError("CSV must contain 'session' column")

    raw_sessions = df["session"].astype(str).values

    if num_trials is not None and len(raw_sessions) != num_trials:
        raise ValueError(f"Session count ({len(raw_sessions)}) must match trials ({num_trials})")

    # Map unique session names to integer indices
    unique_sessions = sorted(set(raw_sessions))
    session_to_idx = {name: idx for idx, name in enumerate(unique_sessions)}
    idx_to_session = {idx: name for name, idx in session_to_idx.items()}

    session_ids = np.array([session_to_idx[s] for s in raw_sessions], dtype=np.int64)

    _print_primary(f"Found {len(unique_sessions)} unique PFC sessions: {unique_sessions[:5]}{'...' if len(unique_sessions) > 5 else ''}")

    return session_ids, session_to_idx, idx_to_session


def load_pfc_rat_ids(
    csv_path: Path = PFC_META_PATH,
    num_trials: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    """Load rat/subject IDs from PFC metadata for subject-based splitting.

    This enables leave-one-subject-out cross-validation.

    Returns:
        rat_ids: Array of integer rat indices for each trial
        rat_to_idx: Dict mapping rat name -> integer index
        idx_to_rat: Dict mapping integer index -> rat name
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "rat" not in df.columns:
        raise ValueError("CSV must contain 'rat' column")

    raw_rats = df["rat"].astype(str).values

    if num_trials is not None and len(raw_rats) != num_trials:
        raise ValueError(f"Rat count ({len(raw_rats)}) must match trials ({num_trials})")

    # Map unique rat names to integer indices
    unique_rats = sorted(set(raw_rats))
    rat_to_idx = {name: idx for idx, name in enumerate(unique_rats)}
    idx_to_rat = {idx: name for name, idx in rat_to_idx.items()}

    rat_ids = np.array([rat_to_idx[r] for r in raw_rats], dtype=np.int64)

    _print_primary(f"Found {len(unique_rats)} unique rats: {unique_rats}")

    return rat_ids, rat_to_idx, idx_to_rat


# =============================================================================
# Split Functions
# =============================================================================

def load_or_create_pfc_stratified_splits(
    trial_types: np.ndarray,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    force_recreate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create or load stratified train/val/test splits for PFC dataset.

    Splits are stratified by trial type (Right/Left) to ensure balanced representation.

    Args:
        trial_types: Array of trial type labels for each trial
        seed: Random seed for reproducibility
        train_ratio: Fraction of data for training (default: 0.7)
        val_ratio: Fraction of data for validation (default: 0.15)
        force_recreate: If True, recreate splits even if they exist
    """
    # Check if splits already exist
    if (not force_recreate and
        PFC_TRAIN_SPLIT_PATH.exists() and
        PFC_VAL_SPLIT_PATH.exists() and
        PFC_TEST_SPLIT_PATH.exists()):
        train_idx = np.load(PFC_TRAIN_SPLIT_PATH)
        val_idx = np.load(PFC_VAL_SPLIT_PATH)
        test_idx = np.load(PFC_TEST_SPLIT_PATH)
        _print_primary(f"Loaded existing PFC splits: {len(train_idx)} train, {len(val_idx)} val, {len(test_idx)} test")
        return train_idx, val_idx, test_idx

    rng = np.random.default_rng(seed)
    total_trials = trial_types.shape[0]
    all_indices = np.arange(total_trials)

    # Use stratified splitting to maintain class balance
    # First split: train vs (val+test)
    test_size = 1.0 - train_ratio
    primary_split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx_mask, temp_idx_mask = next(primary_split.split(all_indices.reshape(-1, 1), trial_types))
    train_idx = all_indices[train_idx_mask]
    temp_idx = all_indices[temp_idx_mask]

    # Second split: val vs test
    temp_labels = trial_types[temp_idx]
    val_fraction = val_ratio / (val_ratio + (1.0 - train_ratio - val_ratio))
    secondary_split = StratifiedShuffleSplit(n_splits=1, test_size=1-val_fraction, random_state=seed + 1)
    val_mask, test_mask = next(secondary_split.split(temp_idx.reshape(-1, 1), temp_labels))
    val_idx = temp_idx[val_mask]
    test_idx = temp_idx[test_mask]

    # Print split statistics
    _print_primary(f"\nPFC Dataset Splits:")
    _print_primary(f"  Train: {len(train_idx)} samples")
    for tt in np.unique(trial_types):
        count = np.sum(trial_types[train_idx] == tt)
        _print_primary(f"    - Type {tt}: {count}")
    _print_primary(f"  Val: {len(val_idx)} samples")
    _print_primary(f"  Test: {len(test_idx)} samples")

    # Save splits
    PFC_TRAIN_SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(PFC_TRAIN_SPLIT_PATH, train_idx)
    np.save(PFC_VAL_SPLIT_PATH, val_idx)
    np.save(PFC_TEST_SPLIT_PATH, test_idx)

    return train_idx, val_idx, test_idx


def load_or_create_pfc_session_splits(
    session_ids: np.ndarray,
    trial_types: np.ndarray,
    n_test_sessions: int = 1,
    n_val_sessions: int = 1,
    seed: int = 42,
    force_recreate: bool = False,
    idx_to_session: Optional[Dict[int, str]] = None,
    # Explicit session holdout for LOSO cross-validation
    val_sessions: Optional[List[str]] = None,
    test_sessions: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Create train/val/test splits by holding out entire PFC recording sessions.

    Args:
        session_ids: Array of integer session indices for each trial
        trial_types: Array of trial type labels for each trial
        n_test_sessions: Number of sessions to hold out for testing (ignored if val_sessions provided)
        n_val_sessions: Number of sessions to hold out for validation (ignored if val_sessions provided)
        seed: Random seed for reproducibility
        force_recreate: If True, recreate splits even if they exist
        idx_to_session: Optional mapping from integer index to original session name
        val_sessions: Explicit list of session names for validation (for LOSO). Overrides n_val_sessions.
        test_sessions: Explicit list of session names for testing (for LOSO). Overrides n_test_sessions.

    Returns:
        train_idx, val_idx, test_idx: Split indices
        split_info: Dictionary with split metadata

    Note:
        For LOSO cross-validation, use val_sessions to specify the held-out session.
        All other sessions will be used for training. Example:
            load_or_create_pfc_session_splits(session_ids, trial_types, val_sessions=["session_1"])
    """
    rng = np.random.default_rng(seed)
    unique_sessions = np.unique(session_ids)
    n_sessions = len(unique_sessions)

    # Build mapping from session name to integer ID if not provided
    if idx_to_session is None:
        idx_to_session = {i: str(i) for i in unique_sessions}
    session_to_idx = {name: idx for idx, name in idx_to_session.items()}

    # Check for explicit session holdout (LOSO mode)
    if val_sessions is not None or test_sessions is not None:
        # Explicit session holdout mode (for LOSO)
        test_sessions = test_sessions or []

        # Auto-assign val sessions when only test_sessions is specified
        # and n_val_sessions > 0.  Without this, LOSO folds called with
        # test_sessions but no val_sessions would produce 0 val trials,
        # breaking --recompute-intra (intra-subject) validation.
        if val_sessions is None and n_val_sessions > 0 and test_sessions:
            test_set = set(test_sessions)
            remaining = sorted([idx_to_session[i] for i in unique_sessions
                                if idx_to_session[i] not in test_set])
            rng_val = np.random.default_rng(seed)
            rng_val.shuffle(remaining)
            val_sessions = list(remaining[:n_val_sessions])
        else:
            val_sessions = val_sessions or []

        # Validate that specified sessions exist
        available_sessions = set(idx_to_session.values())
        for sess in val_sessions + test_sessions:
            if sess not in available_sessions:
                raise ValueError(
                    f"Session '{sess}' not found in dataset. "
                    f"Available sessions: {sorted(available_sessions)}"
                )

        # Check for overlap between val and test
        overlap = set(val_sessions) & set(test_sessions)
        if overlap:
            raise ValueError(
                f"Overlap between val and test sessions: {overlap}. "
                f"This would cause data leakage!"
            )

        # Convert session names to integer IDs
        val_session_ids = set(session_to_idx[s] for s in val_sessions)
        test_session_ids = set(session_to_idx[s] for s in test_sessions)
        holdout_ids = val_session_ids | test_session_ids
        train_session_ids = set(i for i in unique_sessions if i not in holdout_ids)

        _print_primary(f"[LOSO MODE] Explicit PFC session holdout:")
        _print_primary(f"  Train sessions ({len(train_session_ids)}): {sorted([idx_to_session[i] for i in train_session_ids])}")
        _print_primary(f"  Val sessions ({len(val_session_ids)}): {val_sessions}")
        _print_primary(f"  Test sessions ({len(test_session_ids)}): {test_sessions}")

        # Don't load/save cached splits in LOSO mode - always create fresh
    else:
        # Random split mode - check for cached splits
        pfc_session_train = _PFC_DATA_DIR / "session_train_indices.npy"
        pfc_session_val = _PFC_DATA_DIR / "session_val_indices.npy"
        pfc_session_test = _PFC_DATA_DIR / "session_test_indices.npy"
        pfc_session_info = _PFC_DATA_DIR / "session_split_info.json"

        if (not force_recreate and
            pfc_session_train.exists() and
            pfc_session_val.exists() and
            pfc_session_test.exists() and
            pfc_session_info.exists()):

            train_idx = np.load(pfc_session_train)
            val_idx = np.load(pfc_session_val)
            test_idx = np.load(pfc_session_test)
            split_info = json.loads(pfc_session_info.read_text())
            _print_primary(f"Loaded existing PFC session splits: {split_info['n_train_sessions']} train, "
                  f"{split_info['n_val_sessions']} val, {split_info['n_test_sessions']} test sessions")
            return train_idx, val_idx, test_idx, split_info

        if n_test_sessions + n_val_sessions >= n_sessions:
            raise ValueError(
                f"Cannot hold out {n_test_sessions} test + {n_val_sessions} val sessions "
                f"from only {n_sessions} total sessions."
            )

        # Shuffle sessions
        shuffled_sessions = unique_sessions.copy()
        rng.shuffle(shuffled_sessions)

        # Assign sessions to splits
        test_session_ids = set(shuffled_sessions[:n_test_sessions].tolist())
        val_session_ids = set(shuffled_sessions[n_test_sessions:n_test_sessions + n_val_sessions].tolist())
        train_session_ids = set(shuffled_sessions[n_test_sessions + n_val_sessions:].tolist())

    # Create index arrays
    all_indices = np.arange(len(session_ids))
    train_idx = all_indices[np.isin(session_ids, list(train_session_ids))]
    val_idx = all_indices[np.isin(session_ids, list(val_session_ids))]
    test_idx = all_indices[np.isin(session_ids, list(test_session_ids))]

    # Shuffle within splits
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    # Convert to session names for display
    def ids_to_names(ids):
        if idx_to_session is not None:
            return sorted([idx_to_session[i] for i in ids])
        return sorted(ids)

    split_info = {
        "split_type": "pfc_session_holdout",
        "seed": seed,
        "n_total_sessions": n_sessions,
        "n_train_sessions": len(train_session_ids),
        "n_val_sessions": len(val_session_ids),
        "n_test_sessions": len(test_session_ids),
        "train_sessions": ids_to_names(train_session_ids),
        "val_sessions": ids_to_names(val_session_ids),
        "test_sessions": ids_to_names(test_session_ids),
        "n_train_trials": len(train_idx),
        "n_val_trials": len(val_idx),
        "n_test_trials": len(test_idx),
    }

    _print_primary(f"\nPFC SESSION-BASED SPLIT:")
    _print_primary(f"  Train sessions: {split_info['train_sessions']} ({len(train_idx)} trials)")
    _print_primary(f"  Val sessions: {split_info['val_sessions']} ({len(val_idx)} trials)")
    _print_primary(f"  Test sessions: {split_info['test_sessions']} ({len(test_idx)} trials)")

    # Save cached splits (only in random-split mode, not LOSO where
    # test_sessions is provided and splits are always created fresh)
    if not test_sessions:
        pfc_session_train.parent.mkdir(parents=True, exist_ok=True)
        np.save(pfc_session_train, train_idx)
        np.save(pfc_session_val, val_idx)
        np.save(pfc_session_test, test_idx)
        pfc_session_info.write_text(json.dumps(split_info, indent=2))

    return train_idx, val_idx, test_idx, split_info


# =============================================================================
# Data Preparation Pipeline
# =============================================================================

def prepare_pfc_data(
    data_path: Path = PFC_DATA_PATH,
    meta_path: Path = PFC_META_PATH,
    seed: int = 42,
    split_by_session: bool = False,
    split_by_rat: bool = False,
    n_test_sessions: int = 1,
    n_val_sessions: int = 1,
    force_recreate_splits: bool = False,
    resample_to_1khz: bool = False,
    # Explicit session holdout for LOSO cross-validation
    val_sessions: Optional[List[str]] = None,
    test_sessions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Complete data preparation pipeline for PFC/Hippocampus dataset.

    This dataset contains prefrontal cortex (PFC) and hippocampal CA1 recordings
    during a left/right decision task.

    Args:
        data_path: Path to neural_data.npy file
        meta_path: Path to metadata.csv file
        seed: Random seed for reproducibility
        split_by_session: If True, hold out entire sessions for test/val
        split_by_rat: If True, hold out entire subjects (rats) for test/val
        n_test_sessions: Number of sessions/rats to hold out for testing (ignored if val_sessions provided)
        n_val_sessions: Number of sessions/rats to hold out for validation (ignored if val_sessions provided)
        force_recreate_splits: If True, recreate splits even if they exist
        resample_to_1khz: If True, downsample from 1250Hz to 1000Hz
        val_sessions: Explicit list of session names for validation (for LOSO). Overrides n_val_sessions.
        test_sessions: Explicit list of session names for testing (for LOSO). Overrides n_test_sessions.

    Returns dictionary with:
    - pfc: Normalized PFC signal array [trials, 64, time]
    - ca1: Normalized CA1 signal array [trials, 32, time]
    - trial_types: Trial type label array (0=Left, 1=Right or similar)
    - vocab: Trial type name to ID mapping
    - metadata: Full metadata DataFrame
    - train_idx, val_idx, test_idx: Split indices
    - norm_stats_pfc, norm_stats_ca1: Normalization statistics for each region
    - dataset_type: DatasetType.PFC_HPC
    - split_info: (if split_by_session/rat) metadata about splits
    """
    from .base import DatasetType, SAMPLING_RATE_HZ

    _print_primary(f"\n{'='*60}")
    _print_primary("Loading PFC/Hippocampus Dataset")
    _print_primary(f"{'='*60}")

    # Load raw signals
    pfc, ca1 = load_pfc_signals(data_path)
    num_trials = pfc.shape[0]

    # Optionally resample to match olfactory dataset
    if resample_to_1khz:
        from scipy.signal import resample
        target_len = int(PFC_TIME_POINTS * SAMPLING_RATE_HZ / PFC_SAMPLING_RATE_HZ)
        _print_primary(f"Resampling from {PFC_TIME_POINTS} to {target_len} time points (1250Hz -> 1000Hz)")
        pfc_resampled = np.zeros((num_trials, PFC_CHANNELS, target_len), dtype=np.float32)
        ca1_resampled = np.zeros((num_trials, CA1_CHANNELS, target_len), dtype=np.float32)
        for i in range(num_trials):
            for c in range(PFC_CHANNELS):
                pfc_resampled[i, c] = resample(pfc[i, c], target_len)
            for c in range(CA1_CHANNELS):
                ca1_resampled[i, c] = resample(ca1[i, c], target_len)
        pfc = pfc_resampled
        ca1 = ca1_resampled

    # Load metadata
    trial_types, vocab, metadata = load_pfc_metadata(meta_path, num_trials)

    # Create splits
    split_info = None
    if split_by_rat:
        # Subject-based holdout (leave-one-subject-out style)
        rat_ids, rat_to_idx, idx_to_rat = load_pfc_rat_ids(meta_path, num_trials)
        train_idx, val_idx, test_idx, split_info = load_or_create_pfc_session_splits(
            session_ids=rat_ids,  # Reuse session split logic with rat IDs
            trial_types=trial_types,
            n_test_sessions=n_test_sessions,
            n_val_sessions=n_val_sessions,
            seed=seed,
            force_recreate=force_recreate_splits,
            idx_to_session=idx_to_rat,
        )
        split_info["split_type"] = "pfc_rat_holdout"
    elif split_by_session:
        # Session-based holdout
        session_ids, session_to_idx, idx_to_session = load_pfc_session_ids(meta_path, num_trials)
        train_idx, val_idx, test_idx, split_info = load_or_create_pfc_session_splits(
            session_ids=session_ids,
            trial_types=trial_types,
            n_test_sessions=n_test_sessions,
            n_val_sessions=n_val_sessions,
            seed=seed,
            force_recreate=force_recreate_splits,
            idx_to_session=idx_to_session,
            val_sessions=val_sessions,
            test_sessions=test_sessions,
        )
    else:
        # Random stratified splits
        train_idx, val_idx, test_idx = load_or_create_pfc_stratified_splits(
            trial_types, seed, force_recreate=force_recreate_splits
        )

    # Compute normalization from training set ONLY (separately for each region)
    norm_stats_pfc = compute_normalization(pfc, train_idx)
    norm_stats_ca1 = compute_normalization(ca1, train_idx)

    # Normalize
    pfc_normalized = normalize(pfc, norm_stats_pfc)
    ca1_normalized = normalize(ca1, norm_stats_ca1)

    _print_primary(f"\nFinal shapes:")
    _print_primary(f"  PFC: {pfc_normalized.shape}")
    _print_primary(f"  CA1: {ca1_normalized.shape}")
    _print_primary(f"  Trial types: {len(vocab)} classes - {vocab}")
    _print_primary(f"  Splits: {len(train_idx)} train, {len(val_idx)} val, {len(test_idx)} test")

    result = {
        # Signal arrays (analogous to ob/pcx in olfactory dataset)
        "pfc": pfc_normalized,
        "ca1": ca1_normalized,
        # For compatibility with existing code expecting source/target naming
        "source": pfc_normalized,  # PFC -> CA1 translation
        "target": ca1_normalized,
        # Alternative naming for CA1 -> PFC translation
        "region_a": pfc_normalized,
        "region_b": ca1_normalized,
        # Labels
        "trial_types": trial_types,
        "labels": trial_types,  # Generic name for compatibility
        "vocab": vocab,
        "metadata": metadata,
        # Splits
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        # Normalization
        "norm_stats_pfc": norm_stats_pfc,
        "norm_stats_ca1": norm_stats_ca1,
        "norm_stats": norm_stats_pfc,  # Default to PFC stats for source
        # Dataset info
        "dataset_type": DatasetType.PFC_HPC,
        "n_labels": len(vocab),
        "n_channels_source": PFC_CHANNELS,
        "n_channels_target": CA1_CHANNELS,
        "sampling_rate": PFC_SAMPLING_RATE_HZ if not resample_to_1khz else SAMPLING_RATE_HZ,
    }

    if split_info is not None:
        result["split_info"] = split_info

    return result


# =============================================================================
# DataLoader Creation
# =============================================================================

def create_pfc_dataloaders(
    data: Dict[str, Any],
    batch_size: int = 16,
    num_workers: int = 4,
    filter_label_id: Optional[int] = None,
    data_fraction: float = 1.0,
    distributed: bool = False,
    reverse_direction: bool = False,
) -> Dict[str, DataLoader]:
    """Create DataLoaders for PFC/CA1 train/val/test splits.

    Args:
        data: Output from prepare_pfc_data()
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        filter_label_id: If provided, only include samples with this trial type
        data_fraction: Fraction of training data to use
        distributed: If True, use DistributedSampler
        reverse_direction: If True, use CA1 as source and PFC as target

    Returns dictionary with 'train', 'val', 'test' DataLoaders.
    """
    from .base import PairedNeuralDataset

    # Use PFC as source and CA1 as target (or reverse)
    if reverse_direction:
        source = data["ca1"]
        target = data["pfc"]
    else:
        source = data["pfc"]
        target = data["ca1"]
    trial_types = data["trial_types"]

    # Create datasets using the generic PairedNeuralDataset
    train_dataset = PairedNeuralDataset(
        source, target, trial_types, data["train_idx"],
        filter_label_id=filter_label_id,
        data_fraction=data_fraction,
    )
    val_dataset = PairedNeuralDataset(
        source, target, trial_types, data["val_idx"],
        filter_label_id=filter_label_id,
    )
    test_dataset = PairedNeuralDataset(
        source, target, trial_types, data["test_idx"],
        filter_label_id=filter_label_id,
    )

    # Create samplers for distributed training (seed=42 for reproducibility)
    train_sampler = DistributedSampler(train_dataset, seed=42) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=42) if distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False, seed=42) if distributed else None

    # Create dataloaders with optimized settings
    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    # For small datasets, reduce batch size to ensure we get at least 1 batch per GPU
    # This is especially important for distributed training where samples are split across GPUs
    train_batch_size = batch_size
    val_batch_size = batch_size
    test_batch_size = batch_size
    train_drop_last = True  # Default: drop incomplete batches for training stability
    if distributed:
        import torch.distributed as dist
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        # Samples per GPU
        train_per_gpu = len(train_dataset) // world_size
        val_per_gpu = len(val_dataset) // world_size
        test_per_gpu = len(test_dataset) // world_size
        # Ensure at least 1 batch per GPU for training
        if train_per_gpu < batch_size:
            # Either reduce batch size or set drop_last=False
            if train_per_gpu >= batch_size // 2:
                train_batch_size = max(1, train_per_gpu)
            else:
                # Very few samples - don't drop last batch
                train_drop_last = False
        # Ensure at least 1 batch per GPU for val/test
        if val_per_gpu < batch_size:
            val_batch_size = max(1, val_per_gpu)
        if test_per_gpu < batch_size:
            test_batch_size = max(1, test_per_gpu)

    # Reproducibility: create generator and worker_init_fn for deterministic data loading
    g = torch.Generator()
    g.manual_seed(42)

    def worker_init_fn(worker_id):
        worker_seed = 42 + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=train_drop_last,
        persistent_workers=persistent,
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,  # Don't drop for val - we want all samples evaluated
        persistent_workers=persistent,
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn,
        generator=g,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,  # Don't drop for test - we want all samples evaluated
        persistent_workers=persistent,
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn,
        generator=g,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "train_sampler": train_sampler,
    }


# =============================================================================
# Utility Functions
# =============================================================================

def crop_to_target_torch(x: torch.Tensor) -> torch.Tensor:
    """Crop signal to target window (remove edge artifacts).

    Uses olfactory dataset crop boundaries (CROP_START/CROP_END).
    """
    from .base import CROP_START, CROP_END
    return x[..., CROP_START:CROP_END]


def crop_to_target_np(x: np.ndarray) -> np.ndarray:
    """Crop numpy array to target window.

    Uses olfactory dataset crop boundaries (CROP_START/CROP_END).
    """
    from .base import CROP_START, CROP_END
    return x[..., CROP_START:CROP_END]


def time_axis(num_points: int, start_time: float = None) -> np.ndarray:
    """Generate time axis for plotting.

    Uses olfactory dataset timing constants (T_TARGET_START_S, SAMPLING_RATE_HZ).
    """
    from .base import T_TARGET_START_S, SAMPLING_RATE_HZ
    if start_time is None:
        start_time = T_TARGET_START_S
    return np.arange(num_points) / SAMPLING_RATE_HZ + start_time


# =============================================================================
# PFC Sliding Window Dataset (for continuous-style training from trial data)
# =============================================================================

class SlidingWindowPFCDataset(Dataset):
    """PyTorch Dataset for PFC data with sliding windows within trials.

    Creates overlapping windows from trial-based recordings for training
    neural translation models with more data augmentation.

    Args:
        pfc: PFC signals [n_trials, n_channels, n_samples] = [N, 64, 6250]
        ca1: CA1 signals [n_trials, n_channels, n_samples] = [N, 32, 6250]
        trial_indices: Which trials to include (e.g., train_idx)
        trial_types: Trial type labels for each trial
        window_size: Window size in samples (default: 2500 = 2 seconds at 1250 Hz)
        stride: Stride between windows in samples (default: window_size // 2)
        zscore_per_window: Whether to z-score each window independently
        session_ids: Optional session IDs for each trial
    """
    def __init__(
        self,
        pfc: np.ndarray,
        ca1: np.ndarray,
        trial_indices: np.ndarray,
        trial_types: Optional[np.ndarray] = None,
        window_size: int = 2500,
        stride: Optional[int] = None,
        zscore_per_window: bool = False,
        session_ids: Optional[np.ndarray] = None,
    ):
        self.pfc = pfc.astype(np.float32)
        self.ca1 = ca1.astype(np.float32)
        self.trial_indices = trial_indices
        self.trial_types = trial_types
        self.window_size = window_size
        self.stride = stride if stride is not None else window_size // 2
        self.zscore_per_window = zscore_per_window
        self.session_ids = session_ids

        # Get trial length
        self.trial_length = pfc.shape[2]

        # Calculate number of windows per trial
        self.windows_per_trial = max(0, (self.trial_length - window_size) // self.stride + 1)

        # Build index mapping: global_idx -> (trial_idx, local_window_idx)
        self.window_mapping = []
        for trial_idx in trial_indices:
            for local_idx in range(self.windows_per_trial):
                self.window_mapping.append((trial_idx, local_idx))

        _print_primary(f"SlidingWindowPFCDataset: {len(trial_indices)} trials, "
              f"{self.windows_per_trial} windows/trial, "
              f"{len(self.window_mapping)} total windows")

    def __len__(self) -> int:
        return len(self.window_mapping)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        trial_idx, local_idx = self.window_mapping[idx]

        start = local_idx * self.stride
        end = start + self.window_size

        pfc_window = self.pfc[trial_idx, :, start:end].copy()
        ca1_window = self.ca1[trial_idx, :, start:end].copy()

        if self.zscore_per_window:
            pfc_window = (pfc_window - pfc_window.mean(axis=1, keepdims=True)) / \
                         (pfc_window.std(axis=1, keepdims=True) + 1e-8)
            ca1_window = (ca1_window - ca1_window.mean(axis=1, keepdims=True)) / \
                         (ca1_window.std(axis=1, keepdims=True) + 1e-8)

        # Return trial type as label (for compatibility with training loop)
        label = self.trial_types[trial_idx] if self.trial_types is not None else 0
        return torch.from_numpy(pfc_window), torch.from_numpy(ca1_window), int(label)

    def get_session_id(self, idx: int) -> Optional[int]:
        """Get session ID for a given window index."""
        if self.session_ids is None:
            return None
        trial_idx, _ = self.window_mapping[idx]
        return self.session_ids[trial_idx]


class MultiSessionSlidingWindowPFCDataset(Dataset):
    """Dataset combining multiple PFC sessions with sliding windows.

    Groups trials by session and provides session-aware batching.

    Args:
        pfc: PFC signals [n_trials, n_channels, n_samples]
        ca1: CA1 signals [n_trials, n_channels, n_samples]
        trial_indices: Which trials to include
        session_ids: Session ID for each trial
        trial_types: Trial type labels
        window_size: Window size in samples
        stride: Stride between windows
        zscore_per_window: Whether to z-score each window
        idx_to_session: Mapping from session index to session name
    """
    def __init__(
        self,
        pfc: np.ndarray,
        ca1: np.ndarray,
        trial_indices: np.ndarray,
        session_ids: np.ndarray,
        trial_types: Optional[np.ndarray] = None,
        window_size: int = 2500,
        stride: Optional[int] = None,
        zscore_per_window: bool = False,
        idx_to_session: Optional[Dict[int, str]] = None,
    ):
        self.pfc = pfc.astype(np.float32)
        self.ca1 = ca1.astype(np.float32)
        self.trial_indices = trial_indices
        self.session_ids = session_ids
        self.trial_types = trial_types
        self.window_size = window_size
        self.stride = stride if stride is not None else window_size // 2
        self.zscore_per_window = zscore_per_window
        self.idx_to_session = idx_to_session or {}

        self.trial_length = pfc.shape[2]
        self.windows_per_trial = max(0, (self.trial_length - window_size) // self.stride + 1)

        # Build index mapping: global_idx -> (trial_idx, local_window_idx, session_idx)
        self.window_mapping = []
        session_window_counts = {}

        for trial_idx in trial_indices:
            sess_idx = session_ids[trial_idx]
            for local_idx in range(self.windows_per_trial):
                self.window_mapping.append((trial_idx, local_idx, sess_idx))
                session_window_counts[sess_idx] = session_window_counts.get(sess_idx, 0) + 1

        # Store unique sessions
        self.unique_sessions = sorted(set(session_ids[trial_indices]))

        _print_primary(f"MultiSessionSlidingWindowPFCDataset: {len(trial_indices)} trials, "
              f"{len(self.unique_sessions)} sessions, "
              f"{len(self.window_mapping)} total windows")
        for sess_idx, count in sorted(session_window_counts.items()):
            sess_name = self.idx_to_session.get(sess_idx, f"session_{sess_idx}")
            _print_primary(f"  {sess_name}: {count} windows")

    def __len__(self) -> int:
        return len(self.window_mapping)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        trial_idx, local_idx, sess_idx = self.window_mapping[idx]

        start = local_idx * self.stride
        end = start + self.window_size

        pfc_window = self.pfc[trial_idx, :, start:end].copy()
        ca1_window = self.ca1[trial_idx, :, start:end].copy()

        if self.zscore_per_window:
            pfc_window = (pfc_window - pfc_window.mean(axis=1, keepdims=True)) / \
                         (pfc_window.std(axis=1, keepdims=True) + 1e-8)
            ca1_window = (ca1_window - ca1_window.mean(axis=1, keepdims=True)) / \
                         (ca1_window.std(axis=1, keepdims=True) + 1e-8)

        label = self.trial_types[trial_idx] if self.trial_types is not None else 0
        return torch.from_numpy(pfc_window), torch.from_numpy(ca1_window), int(label)

    def get_session_name(self, sess_idx: int) -> str:
        """Get session name by index."""
        return self.idx_to_session.get(sess_idx, f"session_{sess_idx}")


def create_pfc_sliding_window_dataloaders(
    data: Dict[str, Any],
    window_size: int = 2500,
    stride: Optional[int] = None,
    val_stride: Optional[int] = None,
    batch_size: int = 32,
    zscore_per_window: bool = False,
    num_workers: int = 4,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
    use_sessions: bool = False,
    distributed: bool = False,
    reverse_direction: bool = False,
) -> Dict[str, Any]:
    """Create DataLoaders for PFC data with sliding windows.

    Args:
        data: Output from prepare_pfc_data()
        window_size: Window size in samples (default: 2500 = 2s at 1250Hz)
        stride: Training stride (default: window_size // 2)
        val_stride: Validation stride (default: window_size for non-overlapping)
        batch_size: Batch size for DataLoader
        zscore_per_window: Whether to z-score each window
        num_workers: Number of DataLoader workers
        persistent_workers: Keep workers alive between batches
        prefetch_factor: Prefetch multiplier
        use_sessions: If True, use session-aware dataset
        distributed: If True, use DistributedSampler for DDP
        reverse_direction: If True, use CA1 as source and PFC as target

    Returns:
        Dictionary with train/val/test loaders and metadata
    """
    if reverse_direction:
        pfc = data["ca1"]   # source = CA1
        ca1 = data["pfc"]   # target = PFC
    else:
        pfc = data["pfc"]
        ca1 = data["ca1"]
    trial_types = data.get("trial_types")
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    test_idx = data["test_idx"]

    stride = stride if stride is not None else window_size // 2
    val_stride = val_stride if val_stride is not None else window_size

    # Get session info if available
    session_ids = None
    idx_to_session = None
    if use_sessions and "split_info" in data and data["split_info"] is not None:
        # Session-based split - load session IDs
        session_ids, _, idx_to_session = load_pfc_session_ids(num_trials=pfc.shape[0])

    # Create datasets
    if use_sessions and session_ids is not None:
        train_dataset = MultiSessionSlidingWindowPFCDataset(
            pfc, ca1, train_idx, session_ids, trial_types,
            window_size=window_size, stride=stride,
            zscore_per_window=zscore_per_window,
            idx_to_session=idx_to_session,
        )
        val_dataset = MultiSessionSlidingWindowPFCDataset(
            pfc, ca1, val_idx, session_ids, trial_types,
            window_size=window_size, stride=val_stride,
            zscore_per_window=zscore_per_window,
            idx_to_session=idx_to_session,
        )
        test_dataset = MultiSessionSlidingWindowPFCDataset(
            pfc, ca1, test_idx, session_ids, trial_types,
            window_size=window_size, stride=val_stride,
            zscore_per_window=zscore_per_window,
            idx_to_session=idx_to_session,
        )
    else:
        train_dataset = SlidingWindowPFCDataset(
            pfc, ca1, train_idx, trial_types,
            window_size=window_size, stride=stride,
            zscore_per_window=zscore_per_window,
            session_ids=session_ids,
        )
        val_dataset = SlidingWindowPFCDataset(
            pfc, ca1, val_idx, trial_types,
            window_size=window_size, stride=val_stride,
            zscore_per_window=zscore_per_window,
            session_ids=session_ids,
        )
        test_dataset = SlidingWindowPFCDataset(
            pfc, ca1, test_idx, trial_types,
            window_size=window_size, stride=val_stride,
            zscore_per_window=zscore_per_window,
            session_ids=session_ids,
        )

    # Create samplers for distributed training
    train_sampler = DistributedSampler(train_dataset, seed=42) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=42) if distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False, seed=42) if distributed else None

    # For small datasets, adjust batch size to ensure at least 1 batch per GPU
    train_batch_size = batch_size
    train_drop_last = True  # Default: drop incomplete batches for training stability
    if distributed:
        import torch.distributed as dist
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        train_per_gpu = len(train_dataset) // world_size
        if train_per_gpu < batch_size:
            if train_per_gpu >= batch_size // 2:
                train_batch_size = max(1, train_per_gpu)
            else:
                train_drop_last = False

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=(train_sampler is None),  # Don't shuffle when using sampler
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers and num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=train_drop_last,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers and num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers and num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )

    _print_primary(f"\nPFC Sliding Window DataLoaders created:")
    _print_primary(f"  Window size: {window_size} samples")
    _print_primary(f"  Train stride: {stride}, Val/Test stride: {val_stride}")
    _print_primary(f"  Train: {len(train_dataset)} windows")
    _print_primary(f"  Val: {len(val_dataset)} windows")
    _print_primary(f"  Test: {len(test_dataset)} windows")

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "window_size": window_size,
        "stride": stride,
        "val_stride": val_stride,
        "n_channels_source": pfc.shape[1],
        "n_channels_target": ca1.shape[1],
    }
