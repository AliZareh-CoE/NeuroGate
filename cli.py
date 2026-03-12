#!/usr/bin/env python
"""CLI entry point for NeuroGate LOSO cross-validation."""
from __future__ import annotations

import argparse
import sys

from .config import DATASET_CONFIGS
from .loso import LOSOConfig, run_loso


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="neurogate",
        description="NeuroGate — LOSO cross-validation runner",
    )
    datasets = list(DATASET_CONFIGS.keys())

    # Core
    p.add_argument("dataset", choices=datasets, help="Dataset to run LOSO on")
    p.add_argument("-e", "--epochs", type=int, default=80, help="Epochs per fold (default: 80)")
    p.add_argument("-b", "--batch-size", type=int, default=64, help="Batch size (default: 64)")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("-o", "--output-dir", default="results/loso", help="Output directory")
    p.add_argument("--folds", type=int, nargs="+", default=None, help="Specific fold indices to run")

    # PFC/HPC
    pfc = p.add_argument_group("pfc_hpc options")
    pfc.add_argument("--pfc-reverse", action="store_true", help="Reverse PFC->CA1 to CA1->PFC")
    pfc.add_argument("--pfc-resample", action="store_true", help="Resample PFC to 1kHz")
    pfc.add_argument("--pfc-sliding-window", action="store_true")
    pfc.add_argument("--pfc-window-size", type=int, default=2500)

    # PCx1
    pcx = p.add_argument_group("pcx1 options")
    pcx.add_argument("--pcx1-reverse", action="store_true")
    pcx.add_argument("--pcx1-window-size", type=int, default=5000)
    pcx.add_argument("--pcx1-stride-ratio", type=float, default=0.5)

    # DANDI
    dandi = p.add_argument_group("dandi_movie options")
    dandi.add_argument("--dandi-source-region", default="amygdala")
    dandi.add_argument("--dandi-target-region", default="hippocampus")
    dandi.add_argument("--dandi-window-size", type=int, default=5000)
    dandi.add_argument("--dandi-stride-ratio", type=float, default=0.5)

    # ECoG
    ecog = p.add_argument_group("ecog options")
    ecog.add_argument("--ecog-experiment", default="fingerflex")
    ecog.add_argument("--ecog-source-region", default="frontal")
    ecog.add_argument("--ecog-target-region", default="temporal")
    ecog.add_argument("--ecog-window-size", type=int, default=5000)
    ecog.add_argument("--ecog-stride-ratio", type=float, default=0.5)
    ecog.add_argument("--ecog-channel-selection", default="spatial_coverage")

    # Boran MTL
    boran = p.add_argument_group("boran_mtl options")
    boran.add_argument("--boran-source-region", default="hippocampus")
    boran.add_argument("--boran-target-region", default="entorhinal_cortex")
    boran.add_argument("--boran-window-size", type=int, default=5000)
    boran.add_argument("--boran-stride-ratio", type=float, default=0.5)
    boran.add_argument("--boran-min-channels", type=int, default=4)
    boran.add_argument("--boran-exclude-soz", action="store_true")

    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    cfg = LOSOConfig(
        dataset=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        folds=args.folds,
        pfc_reverse=args.pfc_reverse,
        pfc_resample=args.pfc_resample,
        pfc_sliding_window=args.pfc_sliding_window,
        pfc_window_size=args.pfc_window_size,
        pcx1_reverse=args.pcx1_reverse,
        pcx1_window_size=args.pcx1_window_size,
        pcx1_stride_ratio=args.pcx1_stride_ratio,
        dandi_source_region=args.dandi_source_region,
        dandi_target_region=args.dandi_target_region,
        dandi_window_size=args.dandi_window_size,
        dandi_stride_ratio=args.dandi_stride_ratio,
        ecog_experiment=args.ecog_experiment,
        ecog_source_region=args.ecog_source_region,
        ecog_target_region=args.ecog_target_region,
        ecog_window_size=args.ecog_window_size,
        ecog_stride_ratio=args.ecog_stride_ratio,
        ecog_channel_selection=args.ecog_channel_selection,
        boran_source_region=args.boran_source_region,
        boran_target_region=args.boran_target_region,
        boran_window_size=args.boran_window_size,
        boran_stride_ratio=args.boran_stride_ratio,
        boran_min_channels=args.boran_min_channels,
        boran_exclude_soz=args.boran_exclude_soz,
    )

    print(f"NeuroGate LOSO — dataset={cfg.dataset}, epochs={cfg.epochs}, "
          f"batch_size={cfg.batch_size}, lr={cfg.learning_rate}, seed={cfg.seed}")
    if cfg.folds:
        print(f"  Running folds: {cfg.folds}")
    print()

    results = run_loso(cfg)
    print("\nDone!")
    return results


if __name__ == "__main__":
    main()
