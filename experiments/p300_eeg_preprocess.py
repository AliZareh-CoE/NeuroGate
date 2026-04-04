"""P300 EEG Dataset Preprocessor.

Extracts 64-channel EEG from EEGLAB .set files, groups into brain regions,
and saves as continuous numpy arrays ready for NeuroGate training.

Region grouping (based on 10-20 extended montage):
  Frontal (16ch): Fp1,Fp2,Fpz, AF3,AF4,AF7,AF8,AFz, F1-F8,Fz
  Central (13ch): FC1-FC6,FCz, FT7,FT8, C1-C6,Cz
  Parietal (16ch): CP1-CP6,CPz, P1-P10,Pz,POz
  Occipital (8ch): PO3,PO4,PO7,PO8, O1,O2,Oz,Iz
  Temporal (4ch): T7,T8, TP7,TP8

Usage:
    python p300_eeg_preprocess.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import mne
import numpy as np

# ============================================================================
# Configuration
# ============================================================================

RAW_DIR = Path("/data/P300_EEG/downloaded")
OUT_DIR = Path("/data/P300_EEG/extracted")
EVENTS_DIR = Path("/data/P300_EEG/raw")  # git clone has the .tsv files

SUBJECTS = [f"sub-{i:03d}" for i in range(1, 14)]
RUNS = ["run-1", "run-2", "run-3"]

# Exclude known bad runs
EXCLUDE = {("sub-012", "run-1")}  # Only 95s, truncated

# Region definitions
REGIONS = {
    "frontal": [
        "Fp1", "Fp2", "Fpz",
        "AF3", "AF4", "AF7", "AF8", "AFz",
        "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "Fz",
    ],
    "central": [
        "FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FCz",
        "FT7", "FT8",
        "C1", "C2", "C3", "C4", "C5", "C6", "Cz",
    ],
    "parietal": [
        "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz",
        "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "Pz",
        "POz",
    ],
    "occipital": [
        "PO3", "PO4", "PO7", "PO8",
        "O1", "O2", "Oz", "Iz",
    ],
    "temporal": [
        "T7", "T8", "TP7", "TP8",
    ],
}

# Left/right hemisphere split (alternative grouping)
LEFT_HEMISPHERE = [
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7",
    "FT7", "FC5", "FC3", "FC1",
    "C1", "C3", "C5", "T7",
    "TP7", "CP5", "CP3", "CP1",
    "P1", "P3", "P5", "P7", "P9",
    "PO7", "PO3", "O1",
]

RIGHT_HEMISPHERE = [
    "Fp2", "AF8", "AF4", "F2", "F4", "F6", "F8",
    "FT8", "FC6", "FC4", "FC2",
    "C2", "C4", "C6", "T8",
    "TP8", "CP6", "CP4", "CP2",
    "P2", "P4", "P6", "P8", "P10",
    "PO8", "PO4", "O2",
]

MIDLINE = ["Fpz", "AFz", "Fz", "FCz", "Cz", "CPz", "Pz", "POz", "Oz", "Iz"]


def load_eeg(sub: str, run: str) -> tuple:
    """Load EEG data, return (eeg_data, sfreq, ch_names, events_df)."""
    set_file = RAW_DIR / sub / "eeg" / f"{sub}_task-P300_{run}_eeg.set"

    raw = mne.io.read_raw_eeglab(str(set_file), preload=True, verbose=False)
    raw.pick_types(eeg=True)

    data = raw.get_data()  # (64, T) in volts
    sfreq = raw.info["sfreq"]
    ch_names = raw.ch_names

    # Load events from TSV
    events_tsv = EVENTS_DIR / sub / "eeg" / f"{sub}_task-P300_{run}_events.tsv"
    events = None
    if events_tsv.exists():
        import pandas as pd
        events = pd.read_csv(events_tsv, sep="\t")

    return data, sfreq, ch_names, events


def extract_region(data: np.ndarray, ch_names: List[str], region_channels: List[str]) -> np.ndarray:
    """Extract channels belonging to a region. Returns (n_region_ch, T)."""
    indices = [ch_names.index(ch) for ch in region_channels if ch in ch_names]
    return data[indices]


def preprocess_continuous(sub: str):
    """Extract and save continuous EEG per region for one subject."""
    sub_out = OUT_DIR / "continuous" / sub
    if (sub_out / "metadata.json").exists():
        print(f"  {sub}: already done")
        return

    sub_out.mkdir(parents=True, exist_ok=True)

    all_data = {region: [] for region in REGIONS}
    all_events = []
    total_samples = 0

    for run in RUNS:
        if (sub, run) in EXCLUDE:
            print(f"    {sub}/{run}: EXCLUDED")
            continue

        print(f"    {sub}/{run}: loading...", end=" ", flush=True)
        data, sfreq, ch_names, events = load_eeg(sub, run)
        print(f"{data.shape[1] / sfreq:.0f}s, {len(ch_names)}ch")

        # Extract per-region
        for region, channels in REGIONS.items():
            region_data = extract_region(data, ch_names, channels)
            all_data[region].append(region_data)

        # Offset events by accumulated samples
        if events is not None:
            events = events.copy()
            events["sample"] = events["sample"].astype(int) + total_samples
            events["onset"] = events["onset"] + total_samples / sfreq
            all_events.append(events)

        total_samples += data.shape[1]

    # Concatenate all runs
    for region in REGIONS:
        concat = np.concatenate(all_data[region], axis=1).astype(np.float32)
        np.save(sub_out / f"{region}.npy", concat)
        print(f"    {region}: {concat.shape}")

    # Also save full 64ch
    full = np.concatenate(
        [np.concatenate(all_data[r], axis=1) for r in REGIONS], axis=0
    ).astype(np.float32)

    # Save left/right hemisphere
    data_first_run, _, ch_names, _ = load_eeg(sub, RUNS[0] if (sub, RUNS[0]) not in EXCLUDE else RUNS[1])
    left_idx = [ch_names.index(ch) for ch in LEFT_HEMISPHERE if ch in ch_names]
    right_idx = [ch_names.index(ch) for ch in RIGHT_HEMISPHERE if ch in ch_names]
    midline_idx = [ch_names.index(ch) for ch in MIDLINE if ch in ch_names]

    # Reload all runs for hemisphere split
    left_data, right_data, mid_data = [], [], []
    for run in RUNS:
        if (sub, run) in EXCLUDE:
            continue
        data, _, ch_names_r, _ = load_eeg(sub, run)
        left_data.append(data[[ch_names_r.index(ch) for ch in LEFT_HEMISPHERE if ch in ch_names_r]])
        right_data.append(data[[ch_names_r.index(ch) for ch in RIGHT_HEMISPHERE if ch in ch_names_r]])
        mid_data.append(data[[ch_names_r.index(ch) for ch in MIDLINE if ch in ch_names_r]])

    left_concat = np.concatenate(left_data, axis=1).astype(np.float32)
    right_concat = np.concatenate(right_data, axis=1).astype(np.float32)
    mid_concat = np.concatenate(mid_data, axis=1).astype(np.float32)

    np.save(sub_out / "left_hemisphere.npy", left_concat)
    np.save(sub_out / "right_hemisphere.npy", right_concat)
    np.save(sub_out / "midline.npy", mid_concat)
    print(f"    left: {left_concat.shape}, right: {right_concat.shape}, midline: {mid_concat.shape}")

    # Save events
    if all_events:
        import pandas as pd
        events_df = pd.concat(all_events, ignore_index=True)
        events_df.to_csv(sub_out / "events.csv", index=False)
        print(f"    events: {len(events_df)} total")

    # Metadata
    n_runs = sum(1 for r in RUNS if (sub, r) not in EXCLUDE)
    metadata = {
        "subject": sub,
        "n_runs": n_runs,
        "sampling_rate": 256,
        "total_samples": total_samples,
        "duration_sec": float(total_samples / 256),
        "regions": {
            region: {
                "channels": [ch for ch in channels if ch in ch_names],
                "n_channels": len([ch for ch in channels if ch in ch_names]),
            }
            for region, channels in REGIONS.items()
        },
        "left_hemisphere": {"n_channels": left_concat.shape[0], "channels": LEFT_HEMISPHERE},
        "right_hemisphere": {"n_channels": right_concat.shape[0], "channels": RIGHT_HEMISPHERE},
        "midline": {"n_channels": mid_concat.shape[0], "channels": MIDLINE},
    }

    with open(sub_out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def main():
    print("=" * 60)
    print("P300 EEG Preprocessing")
    print("=" * 60)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for sub in SUBJECTS:
        print(f"\n  {sub}:")
        try:
            preprocess_continuous(sub)
        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 60)
    print("Region channel counts:")
    for region, channels in REGIONS.items():
        print(f"  {region}: {len(channels)} channels")
    print(f"  left_hemisphere: {len(LEFT_HEMISPHERE)} channels")
    print(f"  right_hemisphere: {len(RIGHT_HEMISPHERE)} channels")
    print(f"  midline: {len(MIDLINE)} channels")
    print(f"\nOutput: {OUT_DIR}")


if __name__ == "__main__":
    main()
