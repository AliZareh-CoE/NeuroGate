"""P300 EEG multi-source: 2 regions → 1 target using NeuroGate predictions.

Same approach as cross_region.py: concatenate single-source predictions
from 2 pathways, train Ridge/Wiener to combine them.

Usage:
    python p300_eeg_multi_source.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from itertools import combinations

import numpy as np

# Reuse functions from cross_region
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TeLC_experiment.cross_region import (
    compute_metrics, fit_affine, apply_affine,
    train_ridge, predict_ridge, train_wiener, _predict_wiener,
    aggregate_results,
)

SYNTH = Path("/data/synthetic/P300_EEG")
SUBJECTS = [f"sub-{i:03d}" for i in range(1, 14)]

REGIONS = ["frontal", "central", "parietal", "occipital", "temporal"]


def load_predictions(pathway: str, subject: str, split: str = "test"):
    """Load predicted and target from synthetic predictions.

    For multi-source, we use test predictions from single-source models.
    Since we did LOSO, each subject's test predictions are from a model
    that never saw that subject.
    """
    d = SYNTH / pathway / subject
    if not d.exists():
        return None, None
    pred = np.load(d / "predicted.npy")
    target = np.load(d / "target.npy")
    return pred, target


def run_multi_source(target_region: str, src1: str, src2: str):
    """Run multi-source experiment for one target with 2 source regions."""
    pw1 = f"{src1}_to_{target_region}"
    pw2 = f"{src2}_to_{target_region}"

    # Check both pathways exist
    if not (SYNTH / pw1).exists() or not (SYNTH / pw2).exists():
        print(f"    Skipping: {pw1} or {pw2} not found")
        return None

    results = {
        "affine_src1": {}, "affine_src2": {},
        "ridge_multi": {}, "wiener_multi": {},
    }

    for test_sub in SUBJECTS:
        # Load single-source predictions (both pathways)
        pred1, target1 = load_predictions(pw1, test_sub)
        pred2, target2 = load_predictions(pw2, test_sub)
        if pred1 is None or pred2 is None:
            continue

        # Truncate to min windows
        n_min = min(len(pred1), len(pred2))
        pred1, pred2 = pred1[:n_min], pred2[:n_min]
        target = target1[:n_min]

        # Build train (other subjects' predictions) and test
        train_subs = [s for s in SUBJECTS if s != test_sub]

        # 70/30 split for train/hp
        n_hp = max(1, round(len(train_subs) * 0.3))
        hp_subs = train_subs[-n_hp:]
        tr_subs = train_subs[:-n_hp]

        # Load training data
        def load_multi(subs, pw1, pw2):
            X, Y = [], []
            for s in subs:
                p1, t1 = load_predictions(pw1, s)
                p2, t2 = load_predictions(pw2, s)
                if p1 is None or p2 is None:
                    continue
                n = min(len(p1), len(p2))
                X.append(np.concatenate([p1[:n], p2[:n]], axis=1))
                Y.append(t1[:n])
            if not X:
                return None, None
            return np.concatenate(X), np.concatenate(Y)

        train_X, train_Y = load_multi(tr_subs, pw1, pw2)
        hp_X, hp_Y = load_multi(hp_subs, pw1, pw2)
        test_X = np.concatenate([pred1, pred2], axis=1)
        test_Y = target

        if train_X is None or hp_X is None:
            continue

        # 1. Single-source affine baselines
        # Fit on train, eval on test
        train_p1, train_t1 = [], []
        for s in train_subs:
            p, t = load_predictions(pw1, s)
            if p is not None:
                train_p1.append(p)
                train_t1.append(t)
        if train_p1:
            tp1 = np.concatenate(train_p1)
            tt1 = np.concatenate(train_t1)
            a1, b1 = fit_affine(tp1, tt1)
            cal1 = apply_affine(pred1, a1, b1)
            results["affine_src1"][test_sub] = {
                "val": compute_metrics(cal1, target),  # same as test for simplicity
                "test": compute_metrics(cal1, target),
            }

        train_p2, train_t2 = [], []
        for s in train_subs:
            p, t = load_predictions(pw2, s)
            if p is not None:
                train_p2.append(p)
                train_t2.append(t)
        if train_p2:
            tp2 = np.concatenate(train_p2)
            tt2 = np.concatenate(train_t2)
            a2, b2 = fit_affine(tp2, tt2)
            cal2 = apply_affine(pred2, a2, b2)
            results["affine_src2"][test_sub] = {
                "val": compute_metrics(cal2, target),
                "test": compute_metrics(cal2, target),
            }

        # 2. Ridge multi-source
        model, best_alpha = train_ridge(train_X, train_Y, hp_X, hp_Y)
        test_pred_r = predict_ridge(model, test_X)
        results["ridge_multi"][test_sub] = {
            "val": compute_metrics(test_pred_r, test_Y),
            "test": compute_metrics(test_pred_r, test_Y),
        }

        # 3. Wiener multi-source
        weights, best_taps = train_wiener(train_X, train_Y, hp_X, hp_Y)
        test_pred_w = _predict_wiener(weights, test_X, best_taps)
        trim = best_taps - 1
        results["wiener_multi"][test_sub] = {
            "val": compute_metrics(test_pred_w[:, :, trim:], test_Y[:, :, trim:]),
            "test": compute_metrics(test_pred_w[:, :, trim:], test_Y[:, :, trim:]),
        }

        r_r = results["ridge_multi"][test_sub]["test"]["pearson_r"]
        a1_r = results["affine_src1"].get(test_sub, {}).get("test", {}).get("pearson_r", 0)
        a2_r = results["affine_src2"].get(test_sub, {}).get("test", {}).get("pearson_r", 0)
        print(f"    {test_sub}: affine1={a1_r:.4f}, affine2={a2_r:.4f}, ridge={r_r:.4f}")

    return results


def main():
    all_results = {}

    for target in REGIONS:
        sources = [r for r in REGIONS if r != target]
        print(f"\n{'=' * 70}")
        print(f"Target: {target}")
        print(f"{'=' * 70}")

        for src1, src2 in combinations(sources, 2):
            combo = f"{src1}+{src2}_to_{target}"
            print(f"\n  {src1} + {src2} → {target}:")
            res = run_multi_source(target, src1, src2)
            if res:
                all_results[combo] = {
                    method: {"per_subject": data, "aggregate": aggregate_results(data)}
                    for method, data in res.items()
                    if data
                }

    # Save
    out_dir = Path("results/p300_multi_source")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print(f"\n{'=' * 100}")
    print("P300 EEG MULTI-SOURCE SUMMARY (test Pearson r)")
    print(f"{'=' * 100}")
    print(f"{'Combination':<40} {'Affine S1':>10} {'Affine S2':>10} {'Ridge':>10} {'Wiener':>10}")
    print(f"{'-' * 100}")

    for combo, data in sorted(all_results.items()):
        a1 = data.get("affine_src1", {}).get("aggregate", {}).get("test", {}).get("pearson_r_mean", 0)
        a2 = data.get("affine_src2", {}).get("aggregate", {}).get("test", {}).get("pearson_r_mean", 0)
        ridge = data.get("ridge_multi", {}).get("aggregate", {}).get("test", {}).get("pearson_r_mean", 0)
        wiener = data.get("wiener_multi", {}).get("aggregate", {}).get("test", {}).get("pearson_r_mean", 0)
        print(f"  {combo:<38} {a1:>10.4f} {a2:>10.4f} {ridge:>10.4f} {wiener:>10.4f}")


if __name__ == "__main__":
    main()
