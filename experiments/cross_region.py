"""Cross-regional effect experiment.

Investigates whether combining NeuroGate predictions from two source regions
improves prediction of a target region vs single-source predictions.

Datasets: Boran MTL (3 regions), ECoG motor_imagery (3 regions)

Methods compared:
1. Affine scale/offset baseline (single-source, post-hoc)
2. Ridge regression (multi-source)
3. Wiener filter (multi-source)
4. NeuroGate (multi-source, retrained)

Splits:
  - Val  = within-subject performance (intra-subject)
  - Test = LOSO performance (held-out subject)

Usage:
    python -m production.experiments.cross_region --dataset boran
    python -m production.experiments.cross_region --dataset ecog
    python -m production.experiments.cross_region --dataset all
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg
from sklearn.linear_model import Ridge

# ============================================================================
# Dataset Configuration
# ============================================================================

DATASET_CONFIGS = {
    "boran": {
        "base_path": "Boran_MTL",
        "regions": ["hippocampus", "amygdala", "entorhinal_cortex"],
        "sampling_rate": 1000,
    },
    "ecog": {
        "base_path": "ECoG/motor_imagery",
        "regions": ["frontal", "temporal", "parietal"],
        "sampling_rate": 1000,
    },
}


# ============================================================================
# Data Loading
# ============================================================================


def discover_subjects(pathway_dir: str) -> Dict[str, Dict[str, Any]]:
    """Discover subjects and their fold directories in a pathway.

    Returns:
        {subject_name: {'test': path, 'val': path, 'fold_idx': int}}
    """
    subjects: Dict[str, Dict[str, Any]] = {}
    for entry in sorted(os.listdir(pathway_dir)):
        full_path = os.path.join(pathway_dir, entry)
        if not os.path.isdir(full_path):
            continue

        # Parse fold_N_SUBJECT_{test,val}
        parts = entry.rsplit("_", 1)
        if len(parts) != 2 or parts[1] not in ("test", "val"):
            continue

        split = parts[1]
        prefix = parts[0]  # e.g. fold_0_S01

        fold_parts = prefix.split("_", 2)
        if len(fold_parts) < 3 or fold_parts[0] != "fold":
            continue

        fold_idx = int(fold_parts[1])
        subject = fold_parts[2]

        if subject not in subjects:
            subjects[subject] = {"fold_idx": fold_idx}
        subjects[subject][split] = full_path

    return {s: info for s, info in subjects.items() if "test" in info and "val" in info}


def find_overlapping_subjects(pathway1_dir: str, pathway2_dir: str) -> List[str]:
    """Find subjects present in both pathways."""
    s1 = set(discover_subjects(pathway1_dir).keys())
    s2 = set(discover_subjects(pathway2_dir).keys())
    return sorted(s1 & s2)


def load_npy(directory: str, filename: str) -> np.ndarray:
    return np.load(os.path.join(directory, filename))


def load_fold_data(fold_dir: str) -> Dict[str, np.ndarray]:
    return {
        "predicted": load_npy(fold_dir, "predicted.npy"),
        "target": load_npy(fold_dir, "target.npy"),
        "source": load_npy(fold_dir, "source.npy"),
        "labels": load_npy(fold_dir, "labels.npy"),
    }


def load_concatenated(
    dirs: List[str], key: str = "predicted"
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and concatenate data from multiple directories along window axis."""
    preds, targets = [], []
    for d in dirs:
        preds.append(load_npy(d, f"{key}.npy"))
        targets.append(load_npy(d, "target.npy"))
    return np.concatenate(preds, axis=0), np.concatenate(targets, axis=0)


def build_loso_splits(
    subjects: Dict[str, Dict[str, Any]], test_subject: str
) -> Dict[str, Any]:
    """Build LOSO train/val/test split.

    - test: test_subject's _test dir
    - val: test_subject's _val dir
    - train: all OTHER subjects' _test dirs (held-out predictions, no leakage)
    """
    return {
        "train": [info["test"] for s, info in subjects.items() if s != test_subject],
        "val": subjects[test_subject]["val"],
        "test": subjects[test_subject]["test"],
    }


# ============================================================================
# Metrics
# ============================================================================


def compute_metrics(predicted: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Compute MSE, MAE, Pearson r, R² (all pooled across channels and time)."""
    pred_flat = predicted.flatten().astype(np.float64)
    targ_flat = target.flatten().astype(np.float64)

    mse = float(np.mean((pred_flat - targ_flat) ** 2))
    mae = float(np.mean(np.abs(pred_flat - targ_flat)))

    pred_c = pred_flat - pred_flat.mean()
    targ_c = targ_flat - targ_flat.mean()
    num = np.dot(pred_c, targ_c)
    den = np.sqrt(np.dot(pred_c, pred_c)) * np.sqrt(np.dot(targ_c, targ_c))
    pearson_r = float(np.clip(num / max(den, 1e-12), -1.0, 1.0))

    ss_res = np.sum((pred_flat - targ_flat) ** 2)
    ss_tot = np.sum(targ_c**2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    return {"mse": mse, "mae": mae, "pearson_r": pearson_r, "r2": r2}


# ============================================================================
# Affine Scale/Offset
# ============================================================================


def fit_affine(
    predicted: np.ndarray, target: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-channel affine: target_c = alpha_c * predicted_c + beta_c."""
    n_channels = predicted.shape[1]
    alpha = np.zeros(n_channels)
    beta = np.zeros(n_channels)

    for c in range(n_channels):
        x = predicted[:, c, :].flatten().astype(np.float64)
        y = target[:, c, :].flatten().astype(np.float64)
        var_x = np.var(x)
        if var_x < 1e-12:
            alpha[c] = 0.0
            beta[c] = np.mean(y)
        else:
            cov_xy = np.mean((x - x.mean()) * (y - y.mean()))
            alpha[c] = cov_xy / var_x
            beta[c] = y.mean() - alpha[c] * x.mean()

    return alpha, beta


def apply_affine(
    predicted: np.ndarray, alpha: np.ndarray, beta: np.ndarray
) -> np.ndarray:
    """Apply per-channel affine: out[:, c, :] = alpha[c] * pred[:, c, :] + beta[c]."""
    return predicted * alpha[np.newaxis, :, np.newaxis] + beta[np.newaxis, :, np.newaxis]


# ============================================================================
# Ridge Regression
# ============================================================================


def train_ridge(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
) -> Tuple[Ridge, float]:
    """Train multi-output Ridge with alpha tuning on val Pearson r.

    Input/output shapes: (N, C, T).
    Regression is per-timepoint: (N*T, C_in) -> (N*T, C_out).
    """
    C_in = X_train.shape[1]
    C_out = Y_train.shape[1]

    X_tr = X_train.transpose(0, 2, 1).reshape(-1, C_in).astype(np.float32)
    Y_tr = Y_train.transpose(0, 2, 1).reshape(-1, C_out).astype(np.float32)
    X_v = X_val.transpose(0, 2, 1).reshape(-1, C_in).astype(np.float32)
    Y_v = Y_val.transpose(0, 2, 1).reshape(-1, C_out).astype(np.float32)

    alphas = [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0]
    best_r, best_model, best_alpha = -np.inf, None, 1.0

    for a in alphas:
        model = Ridge(alpha=a, fit_intercept=True)
        model.fit(X_tr, Y_tr)
        Y_pred = model.predict(X_v)

        pf = Y_pred.flatten()
        tf = Y_v.flatten()
        pc, tc = pf - pf.mean(), tf - tf.mean()
        r = np.dot(pc, tc) / max(
            np.sqrt(np.dot(pc, pc)) * np.sqrt(np.dot(tc, tc)), 1e-12
        )
        if r > best_r:
            best_r, best_model, best_alpha = r, model, a

    return best_model, best_alpha


def predict_ridge(model: Ridge, X: np.ndarray) -> np.ndarray:
    """Predict with Ridge. (N, C_in, T) -> (N, C_out, T)."""
    N, C_in, T = X.shape
    X_flat = X.transpose(0, 2, 1).reshape(-1, C_in).astype(np.float32)
    Y_flat = model.predict(X_flat)
    C_out = Y_flat.shape[1]
    return Y_flat.reshape(N, T, C_out).transpose(0, 2, 1)


# ============================================================================
# Wiener Filter
# ============================================================================


def _fit_wiener(
    X: np.ndarray, Y: np.ndarray, n_taps: int, reg: float = 1e-6,
    max_windows: int = 300,
) -> np.ndarray:
    """Fit multichannel FIR Wiener filter via Wiener-Hopf equation.

    Subsamples windows if N > max_windows for speed.
    Computes R_xx and r_xy per-window to avoid building the full design matrix.

    Args:
        X: (N, C_in, T)
        Y: (N, C_out, T)
        n_taps: FIR filter length
        reg: Tikhonov regularization
        max_windows: subsample to this many windows for speed

    Returns:
        weights: (C_out, n_taps * C_in)
    """
    N, C_in, T = X.shape
    C_out = Y.shape[1]
    dim = n_taps * C_in
    T_valid = T - n_taps + 1

    # Subsample windows if too many
    if N > max_windows:
        idx = np.linspace(0, N - 1, max_windows, dtype=int)
        X = X[idx]
        Y = Y[idx]
        N = max_windows

    R_xx = np.zeros((dim, dim), dtype=np.float64)
    r_xy = np.zeros((dim, C_out), dtype=np.float64)
    total_samples = 0

    for n in range(N):
        X_win = sliding_window_view(X[n], n_taps, axis=1)  # (C_in, T_valid, n_taps)
        X_des = X_win.transpose(1, 0, 2).reshape(T_valid, dim).astype(np.float64)
        Y_des = Y[n, :, n_taps - 1 :].T.astype(np.float64)  # (T_valid, C_out)

        R_xx += X_des.T @ X_des
        r_xy += X_des.T @ Y_des
        total_samples += T_valid

    R_xx /= total_samples
    r_xy /= total_samples

    # Tikhonov regularization
    R_xx += reg * np.trace(R_xx) / dim * np.eye(dim)

    weights = linalg.solve(R_xx, r_xy, assume_a="pos")  # (dim, C_out)
    return weights.T  # (C_out, dim)


def _predict_wiener(
    weights: np.ndarray, X: np.ndarray, n_taps: int
) -> np.ndarray:
    """Apply Wiener filter. Returns (N, C_out, T) with zeros for t < n_taps-1."""
    N, C_in, T = X.shape
    C_out = weights.shape[0]
    T_valid = T - n_taps + 1

    Y_pred = np.zeros((N, C_out, T), dtype=np.float32)
    for n in range(N):
        X_win = sliding_window_view(X[n], n_taps, axis=1)
        X_des = X_win.transpose(1, 0, 2).reshape(T_valid, -1).astype(np.float32)
        Y_pred[n, :, n_taps - 1 :] = (X_des @ weights.T).T

    return Y_pred


def train_wiener(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    tap_candidates: Optional[List[int]] = None,
    reg: float = 1e-6,
) -> Tuple[np.ndarray, int]:
    """Train Wiener filter with n_taps tuning on val Pearson r."""
    if tap_candidates is None:
        tap_candidates = [25, 50, 100]

    best_r, best_weights, best_taps = -np.inf, None, tap_candidates[0]

    for n_taps in tap_candidates:
        weights = _fit_wiener(X_train, Y_train, n_taps, reg)
        Y_pred = _predict_wiener(weights, X_val, n_taps)

        # Evaluate on valid region only
        trim = n_taps - 1
        pf = Y_pred[:, :, trim:].flatten()
        tf = Y_val[:, :, trim:].flatten()
        pc, tc = pf - pf.mean(), tf - tf.mean()
        r = np.dot(pc, tc) / max(
            np.sqrt(np.dot(pc, pc)) * np.sqrt(np.dot(tc, tc)), 1e-12
        )

        print(f"      wiener n_taps={n_taps}: val r={r:.4f}")
        if r > best_r:
            best_r, best_weights, best_taps = r, weights, n_taps

    return best_weights, best_taps


# ============================================================================
# NeuroGate Multi-Source
# ============================================================================


class _DictDataset:
    """Dataset returning dicts compatible with ecog_collate_fn in train.py."""

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        import torch

        self.sources = torch.from_numpy(X).float()
        self.targets = torch.from_numpy(Y).float()

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, idx):
        return {"source": self.sources[idx], "target": self.targets[idx]}


def train_neurogate_multi(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_hp: np.ndarray,
    Y_hp: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    X_val_within: Optional[np.ndarray] = None,
    Y_val_within: Optional[np.ndarray] = None,
    sampling_rate: int = 1000,
    epochs: int = 80,
    batch_size: int = 64,
    seed: int = 42,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Train NeuroGate on multi-source concatenated predictions.

    Args:
        X_train, Y_train: training data
        X_hp, Y_hp: HP-tuning split (used as val during training for early stopping)
        X_test, Y_test: LOSO test data
        X_val_within, Y_val_within: within-subject val data (for reporting)

    Returns:
        (val_metrics, test_metrics)
    """
    import torch
    from torch.utils.data import DataLoader

    from dataclasses import asdict

    from ..config import ProductionConfig
    from ..train import train as neurogate_train, evaluate

    C_in = X_train.shape[1]
    C_out = Y_train.shape[1]

    train_ds = _DictDataset(X_train, Y_train)
    hp_ds = _DictDataset(X_hp, Y_hp)
    test_ds = _DictDataset(X_test, Y_test)

    import tempfile

    ckpt_dir = Path(tempfile.mkdtemp(prefix="ng_ckpt_"))

    config = asdict(ProductionConfig())
    config.update(
        {
            "in_channels": C_in,
            "out_channels": C_out,
            "n_odors": 1,
            "dataset_type": "ecog",
            "conditioning_source": config.get("conditioning", "spectro_temporal"),
            "sampling_rate": sampling_rate,
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "checkpoint_dir": ckpt_dir,
            "_ecog_datasets": {
                "train_dataset": train_ds,
                "val_dataset": hp_ds,
                "test_dataset": test_ds,
            },
        }
    )

    results = neurogate_train(config, {})

    # Extract test metrics from training results
    tm = results.get("test_metrics", {})
    test_metrics = {
        "mse": tm.get("mse", 0),
        "mae": tm.get("mae", 0),
        "pearson_r": tm.get("corr", 0),
        "r2": tm.get("r2", 0),
    }

    # Evaluate within-subject val using the trained model
    if X_val_within is not None and Y_val_within is not None:
        val_ds_within = _DictDataset(X_val_within, Y_val_within)
        device = next(results["model"].parameters()).device

        def _collate(batch):
            return (
                torch.stack([b["source"] for b in batch]),
                torch.stack([b["target"] for b in batch]),
                torch.zeros(len(batch), dtype=torch.long),
                torch.zeros(len(batch), dtype=torch.long),
            )

        val_loader = DataLoader(
            val_ds_within,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=_collate,
        )
        vm = evaluate(
            results["model"],
            val_loader,
            device,
            config=config,
            cond_encoder=results.get("cond_encoder"),
            sampling_rate=sampling_rate,
        )
        val_metrics = {
            "mse": vm.get("mse", 0),
            "mae": vm.get("mae", 0),
            "pearson_r": vm.get("corr", 0),
            "r2": vm.get("r2", 0),
        }
    else:
        # Fallback: use HP split metrics
        vm = results.get("val_metrics", {})
        val_metrics = {
            "mse": vm.get("mse", 0),
            "mae": vm.get("mae", 0),
            "pearson_r": vm.get("corr", 0),
            "r2": vm.get("r2", 0),
        }

    return val_metrics, test_metrics


# ============================================================================
# Multi-Source Data Loading
# ============================================================================


def load_multi_source_subjects(
    subjects1: Dict[str, Dict[str, Any]],
    subjects2: Dict[str, Dict[str, Any]],
    subject_list: List[str],
    split: str = "test",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and concatenate multi-source data for a list of subjects.

    If window counts differ between pathways for a subject, truncates to the
    minimum. Returns (X, Y) where X has channels from both pathways concatenated.
    """
    all_X, all_Y = [], []
    for subj in subject_list:
        pred1 = load_npy(subjects1[subj][split], "predicted.npy")
        pred2 = load_npy(subjects2[subj][split], "predicted.npy")
        target = load_npy(subjects1[subj][split], "target.npy")

        # Truncate to minimum window count if they differ
        n_min = min(pred1.shape[0], pred2.shape[0], target.shape[0])
        pred1 = pred1[:n_min]
        pred2 = pred2[:n_min]
        target = target[:n_min]

        all_X.append(np.concatenate([pred1, pred2], axis=1))
        all_Y.append(target)

    return np.concatenate(all_X, axis=0), np.concatenate(all_Y, axis=0)


# ============================================================================
# Experiment Runners
# ============================================================================


def run_affine_baseline(
    pathway_dir: str,
    subjects: Dict[str, Dict[str, Any]],
    test_subjects: List[str],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run affine baseline for a single pathway.

    - Val:  fit affine on train only, apply to val (clean out-of-sample)
    - Test: fit affine on train+val, apply to test (no leakage)

    Returns: {subject: {'val': metrics, 'test': metrics}}
    """
    results = {}

    for test_subj in test_subjects:
        splits = build_loso_splits(subjects, test_subj)

        # Load train predictions
        train_pred, train_targ = load_concatenated(splits["train"], "predicted")

        # Val: fit on train only
        alpha_val, beta_val = fit_affine(train_pred, train_targ)
        val_data = load_fold_data(splits["val"])
        val_cal = apply_affine(val_data["predicted"], alpha_val, beta_val)
        val_metrics = compute_metrics(val_cal, val_data["target"])

        # Test: fit on train + val
        fit_pred = np.concatenate([train_pred, val_data["predicted"]], axis=0)
        fit_targ = np.concatenate([train_targ, val_data["target"]], axis=0)
        alpha_test, beta_test = fit_affine(fit_pred, fit_targ)
        test_data = load_fold_data(splits["test"])
        test_cal = apply_affine(test_data["predicted"], alpha_test, beta_test)
        test_metrics = compute_metrics(test_cal, test_data["target"])

        results[test_subj] = {"val": val_metrics, "test": test_metrics}
        print(
            f"    {test_subj}: val r={val_metrics['pearson_r']:.4f}, "
            f"test r={test_metrics['pearson_r']:.4f}"
        )

    return results


def run_multi_source_method(
    pathway1_dir: str,
    pathway2_dir: str,
    subjects1: Dict,
    subjects2: Dict,
    overlapping_subjects: List[str],
    method: str,
    sampling_rate: int = 1000,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run one multi-source method across all LOSO folds.

    - Train: 70% of other subjects' test folds (aligned across pathways)
    - HP tuning: remaining 30% of other subjects' test folds
    - Val metric: original val data (within-subject, truncated to min windows)
    - Test metric: test fold (LOSO, held-out subject)

    Returns: {subject: {'val': metrics, 'test': metrics}}
    """
    results = {}

    for test_subj in overlapping_subjects:
        remaining = [s for s in overlapping_subjects if s != test_subj]

        # 70/30 split for training / HP tuning
        n_hp = max(1, round(len(remaining) * 0.3))
        hp_subjs = remaining[-n_hp:]
        train_subjs = remaining[:-n_hp]

        # Training and HP-tuning data (from test folds — aligned)
        train_X, train_Y = load_multi_source_subjects(
            subjects1, subjects2, train_subjs, "test"
        )
        hp_X, hp_Y = load_multi_source_subjects(
            subjects1, subjects2, hp_subjs, "test"
        )

        # Within-subject val (original val data, truncated to min windows)
        val_X, val_Y = load_multi_source_subjects(
            subjects1, subjects2, [test_subj], "val"
        )

        # LOSO test
        test_X, test_Y = load_multi_source_subjects(
            subjects1, subjects2, [test_subj], "test"
        )

        print(
            f"    {test_subj}: train={train_X.shape}, hp={hp_X.shape}, "
            f"val={val_X.shape}, test={test_X.shape}"
        )

        if method == "ridge":
            # Tune alpha on hp split, then evaluate on val and test
            model, best_alpha = train_ridge(train_X, train_Y, hp_X, hp_Y)
            print(f"      best alpha={best_alpha}")
            val_pred = predict_ridge(model, val_X)
            test_pred = predict_ridge(model, test_X)
            val_metrics = compute_metrics(val_pred, val_Y)
            test_metrics = compute_metrics(test_pred, test_Y)

        elif method == "wiener":
            weights, best_taps = train_wiener(train_X, train_Y, hp_X, hp_Y)
            print(f"      best n_taps={best_taps}")
            trim = best_taps - 1
            val_pred = _predict_wiener(weights, val_X, best_taps)
            test_pred = _predict_wiener(weights, test_X, best_taps)
            val_metrics = compute_metrics(val_pred[:, :, trim:], val_Y[:, :, trim:])
            test_metrics = compute_metrics(test_pred[:, :, trim:], test_Y[:, :, trim:])

        elif method == "neurogate":
            val_metrics, test_metrics = train_neurogate_multi(
                train_X,
                train_Y,
                hp_X,
                hp_Y,
                test_X,
                test_Y,
                X_val_within=val_X,
                Y_val_within=val_Y,
                sampling_rate=sampling_rate,
            )

        else:
            raise ValueError(f"Unknown method: {method}")

        results[test_subj] = {"val": val_metrics, "test": test_metrics}
        print(
            f"      -> val r={val_metrics['pearson_r']:.4f}, "
            f"test r={test_metrics['pearson_r']:.4f}"
        )

    return results


def aggregate_results(
    results: Dict[str, Dict[str, Dict[str, float]]]
) -> Dict[str, Dict[str, float]]:
    """Aggregate per-subject results to mean +/- std."""
    agg = {}
    for split in ["val", "test"]:
        metrics_lists: Dict[str, List[float]] = {}
        for subj_results in results.values():
            for metric, value in subj_results[split].items():
                metrics_lists.setdefault(metric, []).append(value)

        agg[split] = {}
        for metric, values in metrics_lists.items():
            agg[split][f"{metric}_mean"] = float(np.mean(values))
            agg[split][f"{metric}_std"] = float(np.std(values))

    return agg


# ============================================================================
# Main Experiment
# ============================================================================


def run_neurogate_parallel(
    pw1_dir: str,
    pw2_dir: str,
    subjects1: Dict,
    subjects2: Dict,
    overlapping_subjects: List[str],
    sampling_rate: int = 1000,
    n_gpus: int = 8,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run NeuroGate multi-source across LOSO folds in parallel (1 GPU per fold).

    Launches separate subprocesses to avoid daemon-process DataLoader conflicts.
    """
    import subprocess
    import tempfile

    n_subjects = len(overlapping_subjects)
    print(f"  Launching {n_subjects} NeuroGate folds across {min(n_gpus, n_subjects)} GPUs...")

    # Save fold configs to temp files, launch subprocesses
    procs = []
    result_files = []

    for i, subj in enumerate(overlapping_subjects):
        gpu_id = i % n_gpus

        # Prepare fold config
        remaining = [s for s in overlapping_subjects if s != subj]
        n_hp = max(1, round(len(remaining) * 0.3))
        hp_subjs = remaining[-n_hp:]
        train_subjs = remaining[:-n_hp]

        fold_config = {
            "test_subject": subj,
            "train_subjects": train_subjs,
            "hp_subjects": hp_subjs,
            "pw1_dir": pw1_dir,
            "pw2_dir": pw2_dir,
            "sampling_rate": sampling_rate,
        }

        config_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, prefix=f"ng_fold_{subj}_"
        )
        json.dump(fold_config, config_file)
        config_file.close()

        result_file = config_file.name.replace(".json", "_result.json")
        result_files.append((subj, result_file))

        # Launch subprocess
        cmd = [
            "python", "-c",
            f"""
import json, os, sys, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
sys.path.insert(0, os.getcwd())

from production.experiments.cross_region import (
    load_multi_source_subjects, discover_subjects, train_neurogate_multi
)

with open("{config_file.name}") as f:
    cfg = json.load(f)

subjects1 = discover_subjects(cfg["pw1_dir"])
subjects2 = discover_subjects(cfg["pw2_dir"])
subj = cfg["test_subject"]

train_X, train_Y = load_multi_source_subjects(subjects1, subjects2, cfg["train_subjects"], "test")
hp_X, hp_Y = load_multi_source_subjects(subjects1, subjects2, cfg["hp_subjects"], "test")
val_X, val_Y = load_multi_source_subjects(subjects1, subjects2, [subj], "val")
test_X, test_Y = load_multi_source_subjects(subjects1, subjects2, [subj], "test")

print(f"[GPU {gpu_id}] {{subj}}: train={{train_X.shape}}, test={{test_X.shape}}")

val_metrics, test_metrics = train_neurogate_multi(
    train_X, train_Y, hp_X, hp_Y, test_X, test_Y,
    X_val_within=val_X, Y_val_within=val_Y,
    sampling_rate=cfg["sampling_rate"],
)

print(f"[GPU {gpu_id}] {{subj}} DONE: val r={{val_metrics['pearson_r']:.4f}}, test r={{test_metrics['pearson_r']:.4f}}")

with open("{result_file}", "w") as f:
    json.dump({{"val": val_metrics, "test": test_metrics}}, f)
""",
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        proc = subprocess.Popen(
            cmd,
            cwd=str(Path(__file__).resolve().parents[2]),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        procs.append((subj, gpu_id, proc))
        print(f"    {subj} -> GPU {gpu_id} (pid {proc.pid})")

    # Wait for all processes
    results = {}
    for subj, gpu_id, proc in procs:
        stdout, _ = proc.communicate()
        output = stdout.decode() if stdout else ""
        if output.strip():
            for line in output.strip().split("\n"):
                print(f"    {line}")

        if proc.returncode != 0:
            print(f"    WARNING: {subj} (GPU {gpu_id}) failed (exit {proc.returncode})")
            continue

    # Collect results
    for subj, result_file in result_files:
        if os.path.exists(result_file):
            with open(result_file) as f:
                results[subj] = json.load(f)
            os.unlink(result_file)
        else:
            print(f"    WARNING: no result file for {subj}")

    # Cleanup config files
    for subj, gpu_id, proc in procs:
        cfg_file = [rf for s, rf in result_files if s == subj]

    return results


def run_experiment(
    dataset_name: str,
    data_root: str,
    output_dir: str,
    methods: List[str],
    n_gpus: int = 8,
) -> Dict[str, Any]:
    """Run the full cross-region experiment for one dataset."""
    cfg = DATASET_CONFIGS[dataset_name]
    base_path = os.path.join(data_root, cfg["base_path"])
    regions = cfg["regions"]
    sampling_rate = cfg["sampling_rate"]

    all_results: Dict[str, Any] = {}

    for target_region in regions:
        source_regions = [r for r in regions if r != target_region]
        src1, src2 = source_regions

        pw1_name = f"{src1}_to_{target_region}"
        pw2_name = f"{src2}_to_{target_region}"
        pw1_dir = os.path.join(base_path, pw1_name)
        pw2_dir = os.path.join(base_path, pw2_name)

        if not os.path.isdir(pw1_dir) or not os.path.isdir(pw2_dir):
            print(f"  Skipping target={target_region}: missing pathway dir")
            continue

        subjects1 = discover_subjects(pw1_dir)
        subjects2 = discover_subjects(pw2_dir)
        overlap = find_overlapping_subjects(pw1_dir, pw2_dir)

        if not overlap:
            print(f"  Skipping target={target_region}: no overlapping subjects")
            continue

        print(f"\n{'=' * 70}")
        print(
            f"Target: {target_region} | Sources: {src1} + {src2} | "
            f"Subjects: {len(overlap)}"
        )
        print(f"{'=' * 70}")

        target_results: Dict[str, Any] = {}

        # 1. Single-source affine baselines
        for pw_name, pw_dir, subjects in [
            (pw1_name, pw1_dir, subjects1),
            (pw2_name, pw2_dir, subjects2),
        ]:
            print(f"\n  Affine baseline: {pw_name}")
            affine_res = run_affine_baseline(pw_dir, subjects, overlap)
            target_results[f"affine_{pw_name}"] = {
                "per_subject": affine_res,
                "aggregate": aggregate_results(affine_res),
            }

        # 2. Multi-source methods
        for method in methods:
            print(f"\n  Multi-source {method}:")
            if method == "neurogate":
                method_res = run_neurogate_parallel(
                    pw1_dir,
                    pw2_dir,
                    subjects1,
                    subjects2,
                    overlap,
                    sampling_rate=sampling_rate,
                    n_gpus=n_gpus,
                )
            else:
                method_res = run_multi_source_method(
                    pw1_dir,
                    pw2_dir,
                    subjects1,
                    subjects2,
                    overlap,
                    method=method,
                    sampling_rate=sampling_rate,
                )
            target_results[f"{method}_multi"] = {
                "per_subject": method_res,
                "aggregate": aggregate_results(method_res),
            }

        all_results[target_region] = target_results

    # Save results (merge with existing if present)
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, f"{dataset_name}_results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            existing = json.load(f)
        for target, methods_data in all_results.items():
            if target not in existing:
                existing[target] = {}
            existing[target].update(methods_data)
        all_results = existing
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    print_summary_table(dataset_name, all_results)
    save_summary_csv(dataset_name, all_results, output_dir)

    return all_results


def print_summary_table(dataset_name: str, all_results: Dict) -> None:
    """Print formatted summary table."""
    header = (
        f"{'Target':<18} {'Method':<35} {'Split':<6} "
        f"{'MSE':>12} {'MAE':>12} {'r':>12} {'R²':>12}"
    )
    print(f"\n{'=' * 110}")
    print(f"SUMMARY: {dataset_name.upper()}")
    print(f"{'=' * 110}")
    print(header)
    print(f"{'-' * 110}")

    for target, methods_data in all_results.items():
        for method_name, method_data in methods_data.items():
            agg = method_data["aggregate"]
            for split in ["val", "test"]:
                s = agg[split]
                print(
                    f"{target:<18} {method_name:<35} {split:<6} "
                    f"{s['mse_mean']:>7.4f}±{s['mse_std']:>4.2f} "
                    f"{s['mae_mean']:>7.4f}±{s['mae_std']:>4.2f} "
                    f"{s['pearson_r_mean']:>7.4f}±{s['pearson_r_std']:>4.2f} "
                    f"{s['r2_mean']:>7.4f}±{s['r2_std']:>4.2f}"
                )
        print(f"{'-' * 110}")


def save_summary_csv(
    dataset_name: str, all_results: Dict, output_dir: str
) -> None:
    """Save summary as CSV."""
    rows = []
    for target, methods_data in all_results.items():
        for method_name, method_data in methods_data.items():
            agg = method_data["aggregate"]
            for split in ["val", "test"]:
                s = agg[split]
                rows.append(
                    {
                        "dataset": dataset_name,
                        "target": target,
                        "method": method_name,
                        "split": split,
                        "mse_mean": s["mse_mean"],
                        "mse_std": s["mse_std"],
                        "mae_mean": s["mae_mean"],
                        "mae_std": s["mae_std"],
                        "pearson_r_mean": s["pearson_r_mean"],
                        "pearson_r_std": s["pearson_r_std"],
                        "r2_mean": s["r2_mean"],
                        "r2_std": s["r2_std"],
                    }
                )

    if rows:
        csv_path = os.path.join(output_dir, f"{dataset_name}_summary.csv")
        with open(csv_path, "w") as f:
            f.write(",".join(rows[0].keys()) + "\n")
            for row in rows:
                f.write(",".join(str(v) for v in row.values()) + "\n")
        print(f"Summary CSV saved to {csv_path}")


# ============================================================================
# CLI
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description="Cross-regional effect experiment")
    parser.add_argument(
        "--dataset",
        choices=["boran", "ecog", "all"],
        default="all",
        help="Dataset to run",
    )
    parser.add_argument(
        "--data-root", default="/data/synthetic", help="Root of synthetic data"
    )
    parser.add_argument(
        "--output-dir",
        default="results/cross_region",
        help="Output directory for results",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["ridge", "wiener"],
        choices=["ridge", "wiener", "neurogate"],
        help="Methods to run (neurogate requires GPU)",
    )
    parser.add_argument(
        "--n-gpus", type=int, default=8,
        help="Number of GPUs for parallel NeuroGate training",
    )
    args = parser.parse_args()

    datasets = ["boran", "ecog"] if args.dataset == "all" else [args.dataset]

    for ds in datasets:
        print(f"\n{'#' * 70}")
        print(f"# Dataset: {ds.upper()}")
        print(f"{'#' * 70}")
        run_experiment(ds, args.data_root, args.output_dir, args.methods, args.n_gpus)


if __name__ == "__main__":
    main()
