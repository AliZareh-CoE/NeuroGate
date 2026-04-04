#!/usr/bin/env python
"""CLI entry point for NeuroGate LOSO cross-validation."""
from __future__ import annotations

import argparse
import sys
import textwrap

from .config import DATASET_CONFIGS, get_dataset_config
from .loso import LOSOConfig, run_loso


# ── Helper: formatted dataset table ──────────────────────────────────────────

def _dataset_table() -> str:
    """Build a formatted table of available datasets."""
    rows = []
    for name, cfg in DATASET_CONFIGS.items():
        direction = f"{cfg.source_region} -> {cfg.target_region}"
        rows.append((name, cfg.session_type, direction, f"{cfg.sampling_rate} Hz", cfg.description))

    # Column widths
    w_name = max(len(r[0]) for r in rows)
    w_type = max(len(r[1]) for r in rows)
    w_dir = max(len(r[2]) for r in rows)
    w_sr = max(len(r[3]) for r in rows)

    header = f"  {'Dataset':<{w_name}}  {'Type':<{w_type}}  {'Direction':<{w_dir}}  {'Rate':<{w_sr}}  Description"
    sep = f"  {'-'*w_name}  {'-'*w_type}  {'-'*w_dir}  {'-'*w_sr}  {'-'*30}"
    lines = [header, sep]
    for name, typ, direction, sr, desc in rows:
        lines.append(f"  {name:<{w_name}}  {typ:<{w_type}}  {direction:<{w_dir}}  {sr:<{w_sr}}  {desc}")
    return "\n".join(lines)


def _dataset_info(name: str) -> str:
    """Build detailed info string for a single dataset."""
    cfg = get_dataset_config(name)
    lines = [
        f"Dataset: {cfg.name}",
        f"  Description:   {cfg.description}",
        f"  Type:          {cfg.session_type}-based LOSO",
        f"  Direction:     {cfg.source_region} -> {cfg.target_region}",
        f"  In channels:   {cfg.in_channels or 'variable (detected at runtime)'}",
        f"  Out channels:  {cfg.out_channels or 'variable (detected at runtime)'}",
        f"  Sampling rate: {cfg.sampling_rate} Hz",
        f"  Sliding window: {'yes' if cfg.uses_sliding_window else 'no'}",
    ]
    if cfg.uses_sliding_window:
        lines.append(f"  Window size:   {cfg.default_window_size} samples")
        lines.append(f"  Stride ratio:  {cfg.default_stride_ratio}")
    return "\n".join(lines)


# ── Epilog ────────────────────────────────────────────────────────────────────

EPILOG = """\
examples:
  neurogate olfactory -e 80 -b 64          # Run LOSO on olfactory dataset
  neurogate pfc_hpc --folds 0 1 2          # Run specific folds only
  neurogate dandi_movie --dandi-source-region amygdala
  neurogate ecog --ecog-experiment fingerflex --ecog-source-region frontal
  neurogate --list-datasets                # Show all available datasets
  neurogate --info ecog                    # Show details for a dataset

dataset-specific flags (e.g. --pfc-reverse, --dandi-source-region) only
apply when running the corresponding dataset — they are ignored otherwise.
"""


# ── Argument parsing ─────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="neurogate",
        description="NeuroGate — LOSO cross-validation runner for neural signal translation",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    datasets = list(DATASET_CONFIGS.keys())

    # Discovery flags (no dataset required)
    p.add_argument("--list-datasets", action="store_true",
                   help="Show available datasets and exit")
    p.add_argument("--info", metavar="DATASET", default=None,
                   help="Show detailed info for a dataset and exit")

    # Core
    p.add_argument("dataset", nargs="?", choices=datasets, default=None,
                   help="Dataset to run LOSO on")
    p.add_argument("-e", "--epochs", type=int, default=80,
                   help="Epochs per fold (default: 80)")
    p.add_argument("-b", "--batch-size", type=int, default=64,
                   help="Batch size (default: 64)")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Learning rate (default: 1e-3)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed (default: 42)")
    p.add_argument("-o", "--output-dir", default="results/loso",
                   help="Output directory (default: results/loso)")
    p.add_argument("--folds", type=int, nargs="+", default=None,
                   help="Specific fold indices to run (default: all)")

    # PFC/HPC
    pfc = p.add_argument_group("pfc_hpc options",
                               "Only used when dataset is pfc_hpc, pfc_pfc_inregion, or pfc_ca1_inregion")
    pfc.add_argument("--pfc-reverse", action="store_true",
                     help="Reverse direction: CA1->PFC instead of PFC->CA1")
    pfc.add_argument("--pfc-resample", action="store_true",
                     help="Resample PFC data from 1250 Hz to 1000 Hz")
    pfc.add_argument("--pfc-sliding-window", action="store_true",
                     help="Use sliding-window extraction (default: trial-based)")
    pfc.add_argument("--pfc-window-size", type=int, default=2500,
                     help="Window size in samples (default: 2500)")

    # PCx1
    pcx = p.add_argument_group("pcx1 options",
                               "Only used when dataset is pcx1, pcx1_ob_inregion, or pcx1_pcx_inregion")
    pcx.add_argument("--pcx1-reverse", action="store_true",
                     help="Reverse direction: PCx->OB instead of OB->PCx")
    pcx.add_argument("--pcx1-window-size", type=int, default=5000,
                     help="Window size in samples (default: 5000)")
    pcx.add_argument("--pcx1-stride-ratio", type=float, default=0.5,
                     help="Stride as fraction of window size (default: 0.5)")

    # DANDI
    dandi = p.add_argument_group("dandi_movie options",
                                 "Only used when dataset is dandi_movie")
    dandi.add_argument("--dandi-source-region", default="amygdala",
                       help="Source brain region (default: amygdala)")
    dandi.add_argument("--dandi-target-region", default="hippocampus",
                       help="Target brain region (default: hippocampus)")
    dandi.add_argument("--dandi-window-size", type=int, default=5000,
                       help="Window size in samples (default: 5000)")
    dandi.add_argument("--dandi-stride-ratio", type=float, default=0.5,
                       help="Stride as fraction of window size (default: 0.5)")

    # ECoG
    ecog = p.add_argument_group("ecog options",
                                "Only used when dataset is ecog")
    ecog.add_argument("--ecog-experiment", default="fingerflex",
                      help="ECoG experiment name (default: fingerflex)")
    ecog.add_argument("--ecog-source-region", default="frontal",
                      help="Source brain lobe (default: frontal)")
    ecog.add_argument("--ecog-target-region", default="temporal",
                      help="Target brain lobe (default: temporal)")
    ecog.add_argument("--ecog-window-size", type=int, default=5000,
                      help="Window size in samples (default: 5000)")
    ecog.add_argument("--ecog-stride-ratio", type=float, default=0.5,
                      help="Stride as fraction of window size (default: 0.5)")
    ecog.add_argument("--ecog-channel-selection", default="spatial_coverage",
                      help="Channel selection strategy (default: spatial_coverage)")

    # Boran MTL
    boran = p.add_argument_group("boran_mtl options",
                                 "Only used when dataset is boran_mtl")
    boran.add_argument("--boran-source-region", default="hippocampus",
                       help="Source MTL region (default: hippocampus)")
    boran.add_argument("--boran-target-region", default="entorhinal_cortex",
                       help="Target MTL region (default: entorhinal_cortex)")
    boran.add_argument("--boran-window-size", type=int, default=5000,
                       help="Window size in samples (default: 5000)")
    boran.add_argument("--boran-stride-ratio", type=float, default=0.5,
                       help="Stride as fraction of window size (default: 0.5)")
    boran.add_argument("--boran-min-channels", type=int, default=4,
                       help="Minimum channels per region to include subject (default: 4)")
    boran.add_argument("--boran-exclude-soz", action="store_true",
                       help="Exclude seizure onset zone channels")

    args = p.parse_args(argv)

    # Handle discovery flags
    if args.list_datasets:
        print("\nAvailable datasets:\n")
        print(_dataset_table())
        print()
        sys.exit(0)

    if args.info is not None:
        if args.info not in DATASET_CONFIGS:
            available = ", ".join(DATASET_CONFIGS.keys())
            print(f"Unknown dataset: '{args.info}'. Available: {available}", file=sys.stderr)
            sys.exit(1)
        print()
        print(_dataset_info(args.info))
        print()
        sys.exit(0)

    # Dataset is required when not using discovery flags
    if args.dataset is None:
        p.error("the following arguments are required: dataset\n"
                "  Tip: run 'neurogate --list-datasets' to see available datasets")

    return args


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
