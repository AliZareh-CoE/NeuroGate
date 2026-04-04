"""PCx1 continuous OB/PCx dataset loading and preprocessing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from .base import _DATA_DIR, _is_primary_rank, _print_primary


# =============================================================================
# PCx1 Continuous Recording Dataset (OB/PCx at 1kHz)
# =============================================================================

# Paths for PCx1 continuous dataset
PCX1_CONTINUOUS_PATH = _DATA_DIR / "PCx1" / "extracted" / "continuous_1khz"
PCX1_SAMPLING_RATE = 1000  # Hz
PCX1_N_CHANNELS = 32  # per region (OB and PCx)


def list_pcx1_sessions(path: Path = PCX1_CONTINUOUS_PATH) -> List[str]:
    """List available PCx1 continuous sessions.

    Returns:
        List of session names (e.g., ['141208-1', '141208-2', ...])
    """
    if not path.exists():
        raise FileNotFoundError(f"PCx1 continuous data path not found: {path}")

    sessions = sorted([
        d.name for d in path.iterdir()
        if d.is_dir() and (d / 'OB.npy').exists()
    ])
    return sessions


def load_pcx1_session_metadata(
    session: str,
    path: Path = PCX1_CONTINUOUS_PATH
) -> Dict[str, Any]:
    """Load metadata for a PCx1 session.

    Args:
        session: Session name (e.g., '141208-1')
        path: Base path to continuous_1khz folder

    Returns:
        Dictionary containing session metadata
    """
    session_path = path / session
    metadata_path = session_path / 'metadata.json'

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found for session {session}: {metadata_path}")

    with open(metadata_path) as f:
        return json.load(f)


def load_pcx1_session(
    session: str,
    path: Path = PCX1_CONTINUOUS_PATH,
    load_resp: bool = True,
    load_trials: bool = True,
    zscore: bool = False,
) -> Dict[str, Any]:
    """Load a single PCx1 session's continuous data.

    Args:
        session: Session name (e.g., '141208-1')
        path: Base path to continuous_1khz folder
        load_resp: Whether to load respiration signal
        load_trials: Whether to load trial info CSVs
        zscore: Whether to z-score normalize the data (per channel)

    Returns:
        Dictionary containing:
            - ob: OB signals [32, n_samples]
            - pcx: PCx signals [32, n_samples]
            - resp: Respiration signal [n_samples] (if load_resp=True)
            - breath_times: Array of breath timestamps (if exists)
            - trials: DataFrame of valid trials (if load_trials=True)
            - metadata: Session metadata dict
            - session: Session name
            - sampling_rate: 1000 Hz
    """
    session_path = path / session

    if not session_path.exists():
        raise FileNotFoundError(f"Session not found: {session_path}")

    # Load neural data
    ob = np.load(session_path / 'OB.npy').astype(np.float32)
    pcx = np.load(session_path / 'PCx.npy').astype(np.float32)

    # Optional z-score normalization (per channel)
    if zscore:
        ob = (ob - ob.mean(axis=1, keepdims=True)) / (ob.std(axis=1, keepdims=True) + 1e-8)
        pcx = (pcx - pcx.mean(axis=1, keepdims=True)) / (pcx.std(axis=1, keepdims=True) + 1e-8)

    result = {
        'ob': ob,
        'pcx': pcx,
        'session': session,
        'sampling_rate': PCX1_SAMPLING_RATE,
    }

    # Load respiration
    if load_resp:
        resp_path = session_path / 'Resp.npy'
        if resp_path.exists():
            result['resp'] = np.load(resp_path).astype(np.float32)

        breath_path = session_path / 'breath_times.npy'
        if breath_path.exists():
            result['breath_times'] = np.load(breath_path)

    # Load trial info
    if load_trials:
        trials_path = session_path / 'valid_trials.csv'
        if trials_path.exists():
            result['trials'] = pd.read_csv(trials_path)

    # Load metadata
    metadata_path = session_path / 'metadata.json'
    if metadata_path.exists():
        with open(metadata_path) as f:
            result['metadata'] = json.load(f)

    return result


def load_pcx1_all_sessions(
    path: Path = PCX1_CONTINUOUS_PATH,
    sessions: Optional[List[str]] = None,
    zscore: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Load all PCx1 sessions.

    Args:
        path: Base path to continuous_1khz folder
        sessions: List of session names to load (None = all)
        zscore: Whether to z-score normalize

    Returns:
        Dictionary mapping session name to session data
    """
    if sessions is None:
        sessions = list_pcx1_sessions(path)

    all_data = {}
    for session in sessions:
        _print_primary(f"Loading session {session}...")
        all_data[session] = load_pcx1_session(session, path, zscore=zscore)

    return all_data


class ContinuousLFPDataset(Dataset):
    """PyTorch Dataset for continuous LFP data with sliding window.

    Creates windows from continuous recordings for training neural translation models.

    Args:
        ob: OB signals [n_channels, n_samples] or [n_samples, n_channels]
        pcx: PCx signals [n_channels, n_samples] or [n_samples, n_channels]
        window_size: Window size in samples (default: 5000 = 5 seconds at 1kHz)
        stride: Stride between windows in samples (default: window_size // 2)
        zscore_per_window: Whether to z-score each window independently
        channels_first: If True, expect input as [n_channels, n_samples]
    """
    def __init__(
        self,
        ob: np.ndarray,
        pcx: np.ndarray,
        window_size: int = 5000,
        stride: Optional[int] = None,
        zscore_per_window: bool = False,
        channels_first: bool = True,
    ):
        # Ensure channels-first format: [n_channels, n_samples]
        if not channels_first:
            ob = ob.T
            pcx = pcx.T

        self.ob = ob.astype(np.float32)
        self.pcx = pcx.astype(np.float32)
        self.window_size = window_size
        self.stride = stride if stride is not None else window_size // 2
        self.zscore_per_window = zscore_per_window

        # Calculate number of windows
        n_samples = self.ob.shape[1]
        self.n_windows = max(0, (n_samples - window_size) // self.stride + 1)

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        start = idx * self.stride
        end = start + self.window_size

        ob_window = self.ob[:, start:end].copy()
        pcx_window = self.pcx[:, start:end].copy()

        if self.zscore_per_window:
            ob_window = (ob_window - ob_window.mean(axis=1, keepdims=True)) / \
                        (ob_window.std(axis=1, keepdims=True) + 1e-8)
            pcx_window = (pcx_window - pcx_window.mean(axis=1, keepdims=True)) / \
                         (pcx_window.std(axis=1, keepdims=True) + 1e-8)

        # Return dummy label 0 for compatibility with training loop
        return torch.from_numpy(ob_window), torch.from_numpy(pcx_window), 0


class MultiSessionContinuousDataset(Dataset):
    """PyTorch Dataset combining multiple sessions with sliding windows.

    Useful for training on data from multiple recording sessions.

    Args:
        sessions_data: List of session data dicts (from load_pcx1_session)
        window_size: Window size in samples
        stride: Stride between windows
        zscore_per_window: Whether to z-score each window
    """
    def __init__(
        self,
        sessions_data: List[Dict[str, Any]],
        window_size: int = 5000,
        stride: Optional[int] = None,
        zscore_per_window: bool = False,
    ):
        self.window_size = window_size
        self.stride = stride if stride is not None else window_size // 2
        self.zscore_per_window = zscore_per_window

        # Build index mapping: global_idx -> (session_idx, local_window_idx)
        self.sessions = []
        self.window_mapping = []

        for sess_idx, sess_data in enumerate(sessions_data):
            ob = sess_data['ob'].astype(np.float32)
            pcx = sess_data['pcx'].astype(np.float32)
            n_samples = ob.shape[1]
            n_windows = max(0, (n_samples - window_size) // self.stride + 1)

            self.sessions.append({
                'ob': ob,
                'pcx': pcx,
                'name': sess_data.get('session', f'session_{sess_idx}'),
                'n_windows': n_windows,
            })

            for local_idx in range(n_windows):
                self.window_mapping.append((sess_idx, local_idx))

        _print_primary(f"MultiSessionContinuousDataset: {len(sessions_data)} sessions, "
              f"{len(self.window_mapping)} total windows")

    def __len__(self) -> int:
        return len(self.window_mapping)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        sess_idx, local_idx = self.window_mapping[idx]
        sess = self.sessions[sess_idx]

        start = local_idx * self.stride
        end = start + self.window_size

        ob_window = sess['ob'][:, start:end].copy()
        pcx_window = sess['pcx'][:, start:end].copy()

        if self.zscore_per_window:
            ob_window = (ob_window - ob_window.mean(axis=1, keepdims=True)) / \
                        (ob_window.std(axis=1, keepdims=True) + 1e-8)
            pcx_window = (pcx_window - pcx_window.mean(axis=1, keepdims=True)) / \
                         (pcx_window.std(axis=1, keepdims=True) + 1e-8)

        return torch.from_numpy(ob_window), torch.from_numpy(pcx_window), sess_idx

    def get_session_name(self, sess_idx: int) -> str:
        """Get session name by index."""
        return self.sessions[sess_idx]['name']


def create_pcx1_dataloaders(
    train_sessions: List[str],
    val_sessions: List[str],
    test_sessions: Optional[List[str]] = None,
    window_size: int = 5000,
    stride: Optional[int] = None,
    val_stride: Optional[int] = None,
    batch_size: int = 32,
    zscore_per_window: bool = False,  # Model handles input normalization internally
    num_workers: int = 4,
    path: Path = PCX1_CONTINUOUS_PATH,
    separate_val_sessions: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
    loso_mode: bool = False,
    loso_val_ratio: float = 0.3,
    seed: int = 42,
    distributed: bool = False,  # Use DistributedSampler for multi-GPU training
    reverse_direction: bool = False,  # If True, translate PCx -> OB instead of OB -> PCx
    channel_transform: Optional[Callable] = None,  # Optional transform applied to each session dict after loading
) -> Dict[str, Any]:
    """Create DataLoaders for PCx1 continuous data with session-based splits.

    Args:
        train_sessions: List of session names for training
        val_sessions: List of session names for validation (ignored if loso_mode=True)
        test_sessions: List of session names for testing (optional)
        window_size: Window size in samples (5000 = 5 seconds)
        stride: Stride between windows for training (default: window_size // 2)
        val_stride: Stride for validation (default: same as stride). Use larger for faster eval.
        batch_size: Batch size for DataLoader
        zscore_per_window: Whether to z-score each window
        num_workers: Number of DataLoader workers
        path: Base path to continuous_1khz folder
        separate_val_sessions: If True, also create per-session val loaders
        persistent_workers: Keep workers alive between epochs (faster)
        prefetch_factor: Number of batches to prefetch per worker
        loso_mode: If True, combine all train_sessions and do 70/30 data split (not session split)
        loso_val_ratio: Fraction of data for validation in LOSO mode (default 0.3 = 30%)
        seed: Random seed for LOSO data split
        reverse_direction: If True, swap OB and PCx so the model translates PCx -> OB

    Returns:
        Dictionary with 'train', 'val', and optionally 'test' and 'val_sessions' DataLoaders
    """
    # Default strides
    if stride is None:
        stride = window_size // 2
    if val_stride is None:
        val_stride = stride

    # Helper to swap OB/PCx for reverse direction
    def _maybe_reverse(sess_data):
        if reverse_direction:
            sess_data['ob'], sess_data['pcx'] = sess_data['pcx'], sess_data['ob']
        return sess_data

    # Helper to apply custom channel transform (e.g., in-region split)
    def _apply_transforms(sess_data):
        if channel_transform is not None:
            sess_data = channel_transform(sess_data)
        return _maybe_reverse(sess_data)

    if reverse_direction:
        _print_primary("PCx1 REVERSE MODE: translating PCx -> OB (swapping source/target)")
    if channel_transform is not None:
        _print_primary("PCx1 CHANNEL TRANSFORM: custom channel transform applied")

    # persistent_workers requires num_workers > 0
    use_persistent = persistent_workers and num_workers > 0

    # Common DataLoader kwargs for speed
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )

    if loso_mode:
        # LOSO MODE: Split raw samples TEMPORALLY first, then create windows
        # This prevents data leakage from overlapping windows
        _print_primary(f"Loading {len(train_sessions)} training sessions for LOSO...")
        all_train_data = [_apply_transforms(load_pcx1_session(s, path)) for s in train_sessions]

        # Split each session's raw samples temporally (70% train, 30% val)
        # This ensures NO overlap between train and val windows
        train_portions = []
        val_portions = []
        total_train_samples = 0
        total_val_samples = 0

        for sess_data in all_train_data:
            n_samples = sess_data['ob'].shape[1]
            split_point = int(n_samples * (1.0 - loso_val_ratio))

            # First 70% for training
            train_portions.append({
                'session': sess_data['session'],
                'ob': sess_data['ob'][:, :split_point],
                'pcx': sess_data['pcx'][:, :split_point],
            })
            total_train_samples += split_point

            # Last 30% for validation
            val_portions.append({
                'session': sess_data['session'],
                'ob': sess_data['ob'][:, split_point:],
                'pcx': sess_data['pcx'][:, split_point:],
            })
            total_val_samples += (n_samples - split_point)

        _print_primary(f"  Temporal split: {total_train_samples} train samples, {total_val_samples} val samples")

        # Now create windows from each portion (no overlap between train/val)
        train_dataset = MultiSessionContinuousDataset(
            train_portions, window_size, stride, zscore_per_window
        )
        val_dataset = MultiSessionContinuousDataset(
            val_portions, window_size, stride, zscore_per_window
        )

        _print_primary(f"  LOSO windows: {len(train_dataset)} train, {len(val_dataset)} val (NO overlap)")

        # Create samplers for distributed training
        train_sampler = DistributedSampler(train_dataset, seed=seed) if distributed else None
        val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=seed) if distributed else None

        dataloaders = {
            'train': DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=(train_sampler is None),  # Only shuffle if not using sampler
                sampler=train_sampler,
                **loader_kwargs,
            ),
            'val': DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                sampler=val_sampler,
                **loader_kwargs,
            ),
        }

        if distributed:
            _print_primary(f"  Using DistributedSampler for {dist.get_world_size()} GPUs")

        # No per-session val loaders in LOSO mode (data is mixed)

    else:
        # STANDARD MODE: Separate session-based splits
        _print_primary("Loading training sessions...")
        train_data = [_apply_transforms(load_pcx1_session(s, path)) for s in train_sessions]
        _print_primary("Loading validation sessions...")
        val_data = [_apply_transforms(load_pcx1_session(s, path)) for s in val_sessions]

        # Create datasets (val can use larger stride for faster eval)
        train_dataset = MultiSessionContinuousDataset(
            train_data, window_size, stride, zscore_per_window
        )
        val_dataset = MultiSessionContinuousDataset(
            val_data, window_size, val_stride, zscore_per_window
        )

        # Create samplers for distributed training
        train_sampler = DistributedSampler(train_dataset, seed=seed) if distributed else None
        val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=seed) if distributed else None

        dataloaders = {
            'train': DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                **loader_kwargs,
            ),
            'val': DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                sampler=val_sampler,
                **loader_kwargs,
            ),
        }

        if distributed:
            _print_primary(f"  Using DistributedSampler for {dist.get_world_size()} GPUs")

        # Create per-session validation loaders for separate evaluation
        if separate_val_sessions:
            val_sessions_loaders = {}
            for sess_data in val_data:
                sess_name = sess_data['session']
                sess_dataset = ContinuousLFPDataset(
                    ob=sess_data['ob'],
                    pcx=sess_data['pcx'],
                    window_size=window_size,
                    stride=val_stride,  # Use val_stride for faster eval
                    zscore_per_window=zscore_per_window,
                )
                val_sessions_loaders[sess_name] = DataLoader(
                    sess_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    **loader_kwargs,
                )
            dataloaders['val_sessions'] = val_sessions_loaders

    if test_sessions:
        _print_primary("Loading test sessions...")
        test_data = [_apply_transforms(load_pcx1_session(s, path)) for s in test_sessions]
        test_dataset = MultiSessionContinuousDataset(
            test_data, window_size, val_stride, zscore_per_window  # Use val_stride for test too
        )
        test_sampler = DistributedSampler(test_dataset, shuffle=False, seed=seed) if distributed else None
        dataloaders['test'] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=test_sampler,
            **loader_kwargs,
        )

        # Create per-session test loaders for LOSO evaluation
        test_sessions_loaders = {}
        for sess_data in test_data:
            sess_name = sess_data['session']
            sess_dataset = ContinuousLFPDataset(
                ob=sess_data['ob'],
                pcx=sess_data['pcx'],
                window_size=window_size,
                stride=val_stride,
                zscore_per_window=zscore_per_window,
            )
            test_sessions_loaders[sess_name] = DataLoader(
                sess_dataset,
                batch_size=batch_size,
                shuffle=False,
                **loader_kwargs,
            )
        dataloaders['test_sessions'] = test_sessions_loaders

    return dataloaders


def get_pcx1_session_splits(
    seed: int = 42,
    n_val: int = 2,
    n_test: int = 2,
    path: Path = PCX1_CONTINUOUS_PATH,
) -> Tuple[List[str], List[str], List[str]]:
    """Get random session-based train/val/test splits for PCx1.

    Args:
        seed: Random seed for reproducibility
        n_val: Number of validation sessions
        n_test: Number of test sessions
        path: Base path to continuous_1khz folder

    Returns:
        Tuple of (train_sessions, val_sessions, test_sessions)
    """
    sessions = list_pcx1_sessions(path)
    rng = np.random.default_rng(seed)
    rng.shuffle(sessions)

    test_sessions = sessions[:n_test]
    val_sessions = sessions[n_test:n_test + n_val]
    train_sessions = sessions[n_test + n_val:]

    _print_primary(f"PCx1 Session Split (seed={seed}):")
    _print_primary(f"  Train: {train_sessions}")
    _print_primary(f"  Val:   {val_sessions}")
    _print_primary(f"  Test:  {test_sessions}")

    return train_sessions, val_sessions, test_sessions
