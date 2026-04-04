# Adding a New Dataset to NeuroGate

This guide walks you through adding a new neural signal dataset to NeuroGate's LOSO cross-validation pipeline.

**Estimated effort**: ~1-2 hours for a straightforward sliding-window dataset.

## Prerequisites

Your data should be organized as:
- **Neural signals**: NumPy arrays with shape `(channels, time)` per session/subject
- **Sampling rate**: Known and consistent across recordings (resample if needed)
- **Session/subject IDs**: A way to enumerate independent recording sessions or subjects for LOSO

## Overview

Adding a dataset requires changes in **4 files** (and optionally a 5th for CLI flags):

| Step | File | What to add |
|------|------|-------------|
| 1 | `data/<name>.py` | Data loading, Dataset class, `prepare_<name>_data()` |
| 2 | `data/__init__.py` | Re-export public symbols |
| 3 | `config.py` | `DatasetConfig` entry in `DATASET_CONFIGS` |
| 4 | `loso.py` | Adapter class + register in `_ADAPTERS` |
| 5 | `cli.py` *(optional)* | Dataset-specific CLI flags |

---

## Step 1: Create the data module

Create `data/<your_dataset>.py`. Use `data/ecog.py` as the canonical template (most self-contained sliding-window dataset).

### Minimum required components

```python
"""My new dataset — brief description."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .base import (
    _DATA_DIR,
    _is_primary_rank,
    _print_primary,
    _select_channels,       # if you need channel subsampling
    NormalizationStats,
    compute_normalization,
    normalize,
)


# ── Constants ────────────────────────────────────────────────────────────────

_MY_DATA_DIR = _DATA_DIR / "my_dataset" / "processed"
MY_SAMPLING_RATE_HZ = 1000


# ── Loading functions ────────────────────────────────────────────────────────

def list_my_subjects() -> List[str]:
    """Enumerate all available subjects/sessions.

    Returns:
        Sorted list of subject/session identifiers (e.g., filenames, IDs).
    """
    subjects = sorted([
        p.stem for p in _MY_DATA_DIR.glob("*.npy")
    ])
    _print_primary(f"Found {len(subjects)} subjects")
    return subjects


def load_my_subject(
    subject_id: str,
    source_region: str,
    target_region: str,
) -> Optional[Dict[str, Any]]:
    """Load data for a single subject/session.

    Returns:
        Dict with keys:
            'source': np.ndarray (n_source_channels, n_samples)
            'target': np.ndarray (n_target_channels, n_samples)
            'sampling_rate': int
        Or None if loading fails.
    """
    path = _MY_DATA_DIR / f"{subject_id}.npy"
    if not path.exists():
        _print_primary(f"WARNING: File not found: {path}")
        return None

    data = np.load(path, allow_pickle=True).item()
    source = data[source_region].astype(np.float32)  # (channels, time)
    target = data[target_region].astype(np.float32)

    return {
        "source": source,
        "target": target,
        "sampling_rate": MY_SAMPLING_RATE_HZ,
    }


# ── Dataset class ────────────────────────────────────────────────────────────
# You can reuse ECoGDataset from data/ecog.py if your data follows the
# sliding-window pattern. Otherwise, define your own:

class MyDataset(Dataset):
    """PyTorch Dataset for my neural signal data."""

    def __init__(
        self,
        subjects_data: List[Dict[str, Any]],
        window_size: int = 5000,
        stride: int = 2500,
    ):
        self.windows = []
        for subj_idx, subj in enumerate(subjects_data):
            source = subj["source"]  # (channels, time)
            target = subj["target"]
            n_samples = source.shape[1]
            for start in range(0, n_samples - window_size + 1, stride):
                self.windows.append((subj_idx, start, start + window_size))
        self.subjects_data = subjects_data
        self.window_size = window_size

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        subj_idx, start, end = self.windows[idx]
        subj = self.subjects_data[subj_idx]
        source = torch.from_numpy(subj["source"][:, start:end].copy())
        target = torch.from_numpy(subj["target"][:, start:end].copy())
        return {
            "source": source,       # (n_source_channels, window_size)
            "target": target,        # (n_target_channels, window_size)
            "subject_idx": subj_idx,
            "start_sample": start,
        }


# ── Preparation pipeline ────────────────────────────────────────────────────

def prepare_my_data(
    test_subject: str,
    all_subjects: List[str],
    source_region: str = "region_a",
    target_region: str = "region_b",
    window_size: int = 5000,
    stride_ratio: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Prepare train/val/test data for one LOSO fold.

    Args:
        test_subject: Subject held out for testing
        all_subjects: All available subjects
        source_region: Source brain region name
        target_region: Target brain region name
        window_size: Sliding window size in samples
        stride_ratio: Stride as fraction of window_size
        seed: Random seed

    Returns:
        Dict with train_dataset, val_dataset, test_dataset,
        n_source_channels, n_target_channels, sampling_rate.
    """
    stride = int(window_size * stride_ratio)

    # Separate subjects
    train_subjects = [s for s in all_subjects if s != test_subject]

    # Load all subjects
    train_data = []
    for subj_id in train_subjects:
        subj = load_my_subject(subj_id, source_region, target_region)
        if subj is not None:
            train_data.append(subj)

    test_subj = load_my_subject(test_subject, source_region, target_region)
    test_data = [test_subj] if test_subj is not None else []

    # Use last training subject as validation (simple approach)
    rng = np.random.default_rng(seed)
    rng.shuffle(train_data)
    val_data = [train_data.pop()] if len(train_data) > 1 else train_data[:1]

    # Create datasets
    train_dataset = MyDataset(train_data, window_size, stride)
    val_dataset = MyDataset(val_data, window_size, stride)
    test_dataset = MyDataset(test_data, window_size, stride)

    n_src = train_data[0]["source"].shape[0]
    n_tgt = train_data[0]["target"].shape[0]

    _print_primary(f"  Train: {len(train_dataset)} windows from {len(train_data)} subjects")
    _print_primary(f"  Val:   {len(val_dataset)} windows")
    _print_primary(f"  Test:  {len(test_dataset)} windows ({test_subject})")

    return {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "n_source_channels": n_src,
        "n_target_channels": n_tgt,
        "sampling_rate": MY_SAMPLING_RATE_HZ,
    }
```

---

## Step 2: Update data/\_\_init\_\_.py

Add re-exports for your new module's public symbols:

```python
# ── my_dataset ────────────────────────────────────────────────────────────────
from .my_dataset import (
    list_my_subjects,
    load_my_subject,
    MyDataset,
    prepare_my_data,
)
```

---

## Step 3: Register in config.py

Add a `DatasetConfig` entry to the `DATASET_CONFIGS` dict:

```python
"my_dataset": DatasetConfig(
    name="my_dataset",
    description="Brief description of the dataset",
    session_type="subject",        # "session" or "subject" for LOSO
    in_channels=0,                 # 0 = variable (detected at runtime)
    out_channels=0,
    sampling_rate=1000,
    source_region="region_a",
    target_region="region_b",
    uses_sliding_window=True,
    default_window_size=5000,
    default_stride_ratio=0.5,
    train_py_dataset_name="my_dataset",
),
```

### DatasetConfig fields explained

| Field | Type | Description |
|-------|------|-------------|
| `name` | str | Unique identifier (used as CLI argument) |
| `description` | str | One-line description shown in `--list-datasets` |
| `session_type` | str | `"session"` or `"subject"` — determines LOSO granularity |
| `in_channels` | int | Source channels (0 = detected at runtime for variable-channel datasets) |
| `out_channels` | int | Target channels |
| `sampling_rate` | int | Sampling rate in Hz |
| `source_region` | str | Default source brain region |
| `target_region` | str | Default target brain region |
| `uses_sliding_window` | bool | Whether data uses sliding-window extraction |
| `default_window_size` | int | Default window size in samples |
| `default_stride_ratio` | float | Default stride as fraction of window size |
| `train_py_dataset_name` | str | Name used by train.py for dataset-specific branching |

---

## Step 4: Create LOSO adapter

Add a class in `loso.py` that inherits from `DatasetAdapter`:

```python
class MyDatasetAdapter(DatasetAdapter):
    """Adapter for my_dataset."""

    def discover(self) -> Tuple[List[str], Dict[str, int]]:
        from .data import list_my_subjects, load_my_subject

        subjects = list_my_subjects()
        trials_per = {}
        for subj in subjects:
            data = load_my_subject(subj, self.ds_config.source_region,
                                   self.ds_config.target_region)
            if data is not None:
                trials_per[subj] = data["source"].shape[1]  # n_samples
        all_items = sorted(trials_per.keys())
        return all_items, trials_per

    def prepare_fold(self, fold_idx, test_item, all_items, seed):
        from .data import prepare_my_data

        prod_cfg = self.cfg.to_production_config()
        result = prepare_my_data(
            test_subject=test_item,
            all_subjects=all_items,
            source_region=self.ds_config.source_region,
            target_region=self.ds_config.target_region,
            window_size=self.ds_config.default_window_size,
            stride_ratio=self.ds_config.default_stride_ratio,
            seed=seed,
        )

        config = {
            "dataset_type": "my_dataset",
            "in_channels": result["n_source_channels"],
            "out_channels": result["n_target_channels"],
            "sampling_rate": result["sampling_rate"],
            "n_odors": 1,  # no conditioning labels
            "_ecog_datasets": {  # reuse the ecog/dandi convention
                "train_dataset": result["train_dataset"],
                "val_dataset": result["val_dataset"],
                "test_dataset": result["test_dataset"],
            },
            **self._common_train_params(prod_cfg, fold_idx, test_item),
        }

        data = {}  # data is embedded in the datasets above
        return data, config
```

Then register it in the `_ADAPTERS` dict:

```python
_ADAPTERS: Dict[str, type] = {
    # ... existing entries ...
    "my_dataset": MyDatasetAdapter,
}
```

---

## Step 5: Add CLI arguments (optional)

Only needed if your dataset has user-configurable parameters (e.g., region selection, window size). Add an argument group in `cli.py`:

```python
my = p.add_argument_group("my_dataset options",
                          "Only used when dataset is my_dataset")
my.add_argument("--my-source-region", default="region_a",
                help="Source region (default: region_a)")
my.add_argument("--my-target-region", default="region_b",
                help="Target region (default: region_b)")
```

Then forward the values through `LOSOConfig` to your adapter.

---

## Checklist

- [ ] Created `data/<name>.py` with loading functions, Dataset class, and `prepare_*_data()`
- [ ] Added re-exports to `data/__init__.py`
- [ ] Added `DatasetConfig` to `DATASET_CONFIGS` in `config.py`
- [ ] Created adapter class in `loso.py` with `discover()` and `prepare_fold()`
- [ ] Registered adapter in `_ADAPTERS` dict
- [ ] (Optional) Added CLI argument group in `cli.py`
- [ ] (Optional) Added dataset-specific fields to `LOSOConfig` and `ProductionConfig`
- [ ] Verified: `python -m production --list-datasets` shows the new dataset
- [ ] Verified: `python -m production --info my_dataset` shows correct config
- [ ] Verified: `python -m production my_dataset -e 5` runs without errors

## Tips

- **Reuse `ECoGDataset`**: If your data is sliding-window based with variable channels, you can import and reuse `ECoGDataset` from `data/ecog.py` instead of writing your own Dataset class. See `data/boran.py` for an example.
- **Channel selection**: Use `_select_channels()` from `data/base.py` when subjects have different channel counts and you need consistent dimensions.
- **Data paths**: Use `_DATA_DIR` from `data/base.py` as the root. Users override it with the `UNET_DATA_DIR` environment variable.
- **Distributed training**: Use `_is_primary_rank()` and `_print_primary()` to avoid duplicate prints in multi-GPU mode.
