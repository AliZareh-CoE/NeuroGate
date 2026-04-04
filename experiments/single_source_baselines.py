"""Single-source baseline experiment: Ridge & Wiener vs NeuroGate (with affine).

For each pathway across all datasets, trains Ridge and Wiener to regress
source -> target directly, and compares against NeuroGate predictions
(raw and affine-calibrated).

Usage:
    python -m production.experiments.single_source_baselines
    python -m production.experiments.single_source_baselines --dataset boran
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from .cross_region import (
    compute_metrics,
    discover_subjects,
    fit_affine,
    apply_affine,
    load_npy,
    load_concatenated,
    build_loso_splits,
    train_ridge,
    predict_ridge,
    train_wiener,
    _fit_wiener,
    _predict_wiener,
)

# ============================================================================
# Dataset / pathway registry
# ============================================================================

ALL_PATHWAYS = {
    "boran": {
        "base": "Boran_MTL",
        "pathways": [
            "amygdala_to_hippocampus",
            "amygdala_to_entorhinal_cortex",
            "entorhinal_cortex_to_hippocampus",
            "entorhinal_cortex_to_amygdala",
            "hippocampus_to_amygdala",
            "hippocampus_to_entorhinal_cortex",
        ],
    },
    "ecog": {
        "base": "ECoG/motor_imagery",
        "pathways": [
            "frontal_to_temporal",
            "frontal_to_parietal",
            "parietal_to_frontal",
            "parietal_to_temporal",
            "temporal_to_frontal",
            "temporal_to_parietal",
        ],
    },
    "pcx1": {
        "base": "PCx1",
        "pathways": ["ob_to_pcx", "pcx_to_ob"],
    },
    "pfc_hpc": {
        "base": "PFC_HPC",
        "pathways": ["pfc_to_ca1", "ca1_to_pfc"],
    },
}


# ============================================================================
# Single-source data loading
# ============================================================================


def load_single_source_subjects(
    subjects: Dict[str, Dict[str, Any]],
    subject_list: List[str],
    split: str = "test",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load source -> target data for a list of subjects."""
    all_src, all_tgt = [], []
    for subj in subject_list:
        src = load_npy(subjects[subj][split], "source.npy")
        tgt = load_npy(subjects[subj][split], "target.npy")
        all_src.append(src)
        all_tgt.append(tgt)
    return np.concatenate(all_src, axis=0), np.concatenate(all_tgt, axis=0)


# ============================================================================
# Run single pathway
# ============================================================================


def run_single_pathway(
    pathway_dir: str,
    pathway_name: str,
) -> Dict[str, Any]:
    """Run all methods on a single pathway.

    For each LOSO fold:
      - NeuroGate raw: predicted.npy vs target.npy
      - NeuroGate + affine: calibrated predictions
      - Ridge: source -> target regression
      - Wiener: source -> target regression
    """
    subjects = discover_subjects(pathway_dir)
    all_subjects = sorted(subjects.keys())

    if len(all_subjects) < 3:
        print(f"    Skipping {pathway_name}: only {len(all_subjects)} subjects")
        return {}

    results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {
        "neurogate_raw": {},
        "neurogate_affine": {},
        "ridge": {},
        "wiener": {},
    }

    for test_subj in all_subjects:
        remaining = [s for s in all_subjects if s != test_subj]
        n_hp = max(1, round(len(remaining) * 0.3))
        hp_subjs = remaining[-n_hp:]
        train_subjs = remaining[:-n_hp]

        # --- NeuroGate raw ---
        test_pred = load_npy(subjects[test_subj]["test"], "predicted.npy")
        test_targ = load_npy(subjects[test_subj]["test"], "target.npy")
        val_pred = load_npy(subjects[test_subj]["val"], "predicted.npy")
        val_targ = load_npy(subjects[test_subj]["val"], "target.npy")

        results["neurogate_raw"][test_subj] = {
            "val": compute_metrics(val_pred, val_targ),
            "test": compute_metrics(test_pred, test_targ),
        }

        # --- NeuroGate + affine ---
        # Fit on train predictions, apply to val and test
        train_pred, train_targ = [], []
        for s in remaining:
            train_pred.append(load_npy(subjects[s]["test"], "predicted.npy"))
            train_targ.append(load_npy(subjects[s]["test"], "target.npy"))
        train_pred_cat = np.concatenate(train_pred, axis=0)
        train_targ_cat = np.concatenate(train_targ, axis=0)

        alpha, beta = fit_affine(train_pred_cat, train_targ_cat)

        val_cal = apply_affine(val_pred, alpha, beta)
        test_cal = apply_affine(test_pred, alpha, beta)
        results["neurogate_affine"][test_subj] = {
            "val": compute_metrics(val_cal, val_targ),
            "test": compute_metrics(test_cal, test_targ),
        }

        # --- Ridge: source -> target ---
        train_src, train_tgt = load_single_source_subjects(
            subjects, train_subjs, "test"
        )
        hp_src, hp_tgt = load_single_source_subjects(subjects, hp_subjs, "test")
        val_src = load_npy(subjects[test_subj]["val"], "source.npy")
        test_src = load_npy(subjects[test_subj]["test"], "source.npy")

        model, best_alpha = train_ridge(train_src, train_tgt, hp_src, hp_tgt)
        val_ridge = predict_ridge(model, val_src)
        test_ridge = predict_ridge(model, test_src)
        results["ridge"][test_subj] = {
            "val": compute_metrics(val_ridge, val_targ),
            "test": compute_metrics(test_ridge, test_targ),
        }

        # --- Wiener: source -> target ---
        weights, best_taps = train_wiener(train_src, train_tgt, hp_src, hp_tgt)
        trim = best_taps - 1
        val_wiener = _predict_wiener(weights, val_src, best_taps)
        test_wiener = _predict_wiener(weights, test_src, best_taps)
        results["wiener"][test_subj] = {
            "val": compute_metrics(
                val_wiener[:, :, trim:], val_targ[:, :, trim:]
            ),
            "test": compute_metrics(
                test_wiener[:, :, trim:], test_targ[:, :, trim:]
            ),
        }

        ng_r = results["neurogate_raw"][test_subj]["test"]["pearson_r"]
        aff_r = results["neurogate_affine"][test_subj]["test"]["pearson_r"]
        rdg_r = results["ridge"][test_subj]["test"]["pearson_r"]
        wnr_r = results["wiener"][test_subj]["test"]["pearson_r"]
        print(
            f"    {test_subj}: NG={ng_r:.4f}  Affine={aff_r:.4f}  "
            f"Ridge={rdg_r:.4f}  Wiener={wnr_r:.4f}"
        )

    return results


def aggregate(per_subject: Dict[str, Dict[str, Dict[str, float]]]) -> Dict:
    """Mean +/- std across subjects."""
    agg = {}
    for split in ["val", "test"]:
        ml: Dict[str, list] = {}
        for subj_res in per_subject.values():
            for metric, val in subj_res[split].items():
                ml.setdefault(metric, []).append(val)
        agg[split] = {
            f"{m}_mean": float(np.mean(v)) for m, v in ml.items()
        }
        agg[split].update(
            {f"{m}_std": float(np.std(v)) for m, v in ml.items()}
        )
    return agg


# ============================================================================
# Main
# ============================================================================


def run_all(
    data_root: str,
    output_dir: str,
    datasets: List[str],
):
    all_results = {}

    for ds_name in datasets:
        ds_cfg = ALL_PATHWAYS[ds_name]
        base = os.path.join(data_root, ds_cfg["base"])

        print(f"\n{'#' * 70}")
        print(f"# {ds_name.upper()}")
        print(f"{'#' * 70}")

        ds_results = {}
        for pw_name in ds_cfg["pathways"]:
            pw_dir = os.path.join(base, pw_name)
            if not os.path.isdir(pw_dir):
                print(f"  Skipping {pw_name}: not found")
                continue

            print(f"\n  Pathway: {pw_name}")
            pw_results = run_single_pathway(pw_dir, pw_name)

            if pw_results:
                ds_results[pw_name] = {
                    method: {
                        "per_subject": per_subj,
                        "aggregate": aggregate(per_subj),
                    }
                    for method, per_subj in pw_results.items()
                }

        all_results[ds_name] = ds_results

    # Save
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "single_source_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print(f"\n{'=' * 120}")
    print("SINGLE-SOURCE SUMMARY (test Pearson r)")
    print(f"{'=' * 120}")
    print(
        f"{'Dataset':<10} {'Pathway':<35} {'NG Raw':>10} {'NG+Affine':>10} "
        f"{'Ridge':>10} {'Wiener':>10}"
    )
    print(f"{'-' * 120}")

    rows = []
    for ds_name, ds_res in all_results.items():
        for pw_name, pw_res in ds_res.items():
            vals = {}
            for method in ["neurogate_raw", "neurogate_affine", "ridge", "wiener"]:
                a = pw_res[method]["aggregate"]["test"]
                m = a["pearson_r_mean"]
                s = a["pearson_r_std"]
                vals[method] = f"{m:.4f}±{s:.2f}"

            print(
                f"{ds_name:<10} {pw_name:<35} "
                f"{vals['neurogate_raw']:>10} {vals['neurogate_affine']:>10} "
                f"{vals['ridge']:>10} {vals['wiener']:>10}"
            )
            rows.append({
                "dataset": ds_name,
                "pathway": pw_name,
                **{
                    f"{method}_{split}_{metric}": pw_res[method]["aggregate"][split][f"{metric}_{stat}"]
                    for method in ["neurogate_raw", "neurogate_affine", "ridge", "wiener"]
                    for split in ["val", "test"]
                    for metric in ["pearson_r", "mse", "mae", "r2"]
                    for stat in ["mean", "std"]
                },
            })
        print(f"{'-' * 120}")

    # CSV
    if rows:
        csv_path = os.path.join(output_dir, "single_source_summary.csv")
        with open(csv_path, "w") as f:
            f.write(",".join(rows[0].keys()) + "\n")
            for row in rows:
                f.write(",".join(str(v) for v in row.values()) + "\n")
        print(f"CSV saved to {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Single-source baselines: Ridge & Wiener vs NeuroGate"
    )
    parser.add_argument(
        "--dataset",
        choices=["boran", "ecog", "pcx1", "pfc_hpc", "all"],
        default="all",
    )
    parser.add_argument("--data-root", default="/data/synthetic")
    parser.add_argument("--output-dir", default="results/single_source")
    args = parser.parse_args()

    datasets = (
        list(ALL_PATHWAYS.keys()) if args.dataset == "all" else [args.dataset]
    )
    run_all(args.data_root, args.output_dir, datasets)


if __name__ == "__main__":
    main()
