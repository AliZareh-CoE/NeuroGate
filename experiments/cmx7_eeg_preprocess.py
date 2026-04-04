"""CMx7-MM EEG Dataset Preprocessor.

Extracts 32-channel EEG from BIDS .edf files, groups into brain regions,
and saves as continuous numpy arrays ready for NeuroGate training.

Dataset: Ajra et al. (2026), CMx7-MM Experiment, OpenNeuro ds007554 v1.0.0
30 subjects, 3 sessions, 7 tasks, 32ch g.tec Nautilus, 250 Hz, 10-20 system.

Region grouping (adapted from P300 pipeline for 32-channel montage):
  Frontal  (7ch): FP1, FP2, F7, F8, F3, Fz, F4
  Central  (9ch): FT7, FT8, FC3, FC4, C1, Cz, C2, C3, C4
  Parietal (7ch): CP1, CP2, P7, P3, Pz, P4, P8
  Occipital(5ch): PO7, PO3, PO4, PO8, Oz
  Temporal (4ch): T7, T8, TP7, TP8

Usage:
    python cmx7_eeg_preprocess.py
    python cmx7_eeg_preprocess.py --subjects sub-001 sub-002
    python cmx7_eeg_preprocess.py --tasks motorimagery nback
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import mne
import numpy as np

# ============================================================================
# Configuration
# ============================================================================

RAW_DIR = Path("/run/media/code/TOSHIBA EXT/archive/ds007554")
OUT_DIR = Path("/data/CMx7_EEG/extracted/continuous")

SUBJECTS = [f"sub-{i:03d}" for i in range(1, 31)]
SESSIONS = ["ses-01", "ses-02", "ses-03"]
TASKS = [
    "activemotor",
    "passivemotor",
    "motorimagery",
    "mentalarithmetic",
    "nback",
    "nbackarithmetic",
    "full",
]

SAMPLING_RATE = 250  # native, no resampling needed

# Region definitions for 32-channel 10-20 montage
REGIONS = {
    "frontal": ["FP1", "FP2", "F7", "F8", "F3", "Fz", "F4"],
    "central": ["FT7", "FT8", "FC3", "FC4", "C1", "Cz", "C2", "C3", "C4"],
    "parietal": ["CP1", "CP2", "P7", "P3", "Pz", "P4", "P8"],
    "occipital": ["PO7", "PO3", "PO4", "PO8", "Oz"],
    "temporal": ["T7", "T8", "TP7", "TP8"],
}

# Left/right hemisphere split
LEFT_HEMISPHERE = ["FP1", "F7", "F3", "FT7", "FC3", "T7", "C1", "C3",
                   "TP7", "CP1", "P7", "P3", "PO7", "PO3"]
RIGHT_HEMISPHERE = ["FP2", "F8", "F4", "FT8", "FC4", "T8", "C2", "C4",
                    "TP8", "CP2", "P8", "P4", "PO8", "PO4"]
MIDLINE = ["Fz", "Cz", "Pz", "Oz"]


# ============================================================================
# Helpers
# ============================================================================

def load_eeg(subject: str, session: str, task: str) -> Optional[tuple]:
    """Load one EEG recording from BIDS .edf file.

    Returns (data, sfreq, ch_names) or None if file missing.
    """
    eeg_dir = RAW_DIR / subject / session / "eeg"
    edf_file = eeg_dir / f"{subject}_{session}_task-{task}_eeg.edf"

    if not edf_file.exists():
        return None

    raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)

    # Pick only EEG channels (exclude any stim/misc)
    raw.pick("eeg", exclude="bads")

    # Normalize channel names: uppercase first letter convention
    # g.tec uses FP1 not Fp1, etc.
    ch_names = [ch.upper() for ch in raw.ch_names]
    # Fix: MNE might read them differently
    mapping = {old: new for old, new in zip(raw.ch_names, ch_names)}
    raw.rename_channels(mapping)

    data = raw.get_data()  # (n_channels, n_samples)
    sfreq = raw.info["sfreq"]

    return data, sfreq, list(raw.ch_names)


def preprocess_subject(subject: str, tasks: List[str] = None):
    """Extract regional continuous signals for one subject."""
    if tasks is None:
        tasks = TASKS

    sub_out = OUT_DIR / subject
    sub_out.mkdir(parents=True, exist_ok=True)

    all_data = {region: [] for region in REGIONS}
    total_samples = 0
    n_recordings = 0

    for session in SESSIONS:
        session_dir = RAW_DIR / subject / session
        if not session_dir.exists():
            print(f"    {session}: MISSING, skipping")
            continue

        for task in tasks:
            result = load_eeg(subject, session, task)
            if result is None:
                continue

            data, sfreq, ch_names = result
            n_recordings += 1
            total_samples += data.shape[1]

            # Extract each region
            for region, region_chs in REGIONS.items():
                idx = []
                for ch in region_chs:
                    if ch in ch_names:
                        idx.append(ch_names.index(ch))
                    elif ch.upper() in [c.upper() for c in ch_names]:
                        # Case-insensitive fallback
                        for i, c in enumerate(ch_names):
                            if c.upper() == ch.upper():
                                idx.append(i)
                                break
                if idx:
                    all_data[region].append(data[idx])

    if n_recordings == 0:
        print(f"    NO RECORDINGS FOUND")
        return

    # Concatenate all sessions/tasks per region
    for region in REGIONS:
        if all_data[region]:
            concat = np.concatenate(all_data[region], axis=1).astype(np.float32)
            np.save(sub_out / f"{region}.npy", concat)
            print(f"    {region}: {concat.shape}")
        else:
            print(f"    {region}: NO DATA")

    # Left/right hemisphere
    left_data, right_data, mid_data = [], [], []
    for session in SESSIONS:
        for task in tasks:
            result = load_eeg(subject, session, task)
            if result is None:
                continue
            data, _, ch_names = result

            l_idx = [ch_names.index(ch) for ch in LEFT_HEMISPHERE
                     if ch in ch_names]
            r_idx = [ch_names.index(ch) for ch in RIGHT_HEMISPHERE
                     if ch in ch_names]
            m_idx = [ch_names.index(ch) for ch in MIDLINE
                     if ch in ch_names]

            if l_idx:
                left_data.append(data[l_idx])
            if r_idx:
                right_data.append(data[r_idx])
            if m_idx:
                mid_data.append(data[m_idx])

    if left_data:
        left_concat = np.concatenate(left_data, axis=1).astype(np.float32)
        np.save(sub_out / "left_hemisphere.npy", left_concat)
        print(f"    left: {left_concat.shape}")

    if right_data:
        right_concat = np.concatenate(right_data, axis=1).astype(np.float32)
        np.save(sub_out / "right_hemisphere.npy", right_concat)
        print(f"    right: {right_concat.shape}")

    if mid_data:
        mid_concat = np.concatenate(mid_data, axis=1).astype(np.float32)
        np.save(sub_out / "midline.npy", mid_concat)

    # Metadata
    metadata = {
        "subject": subject,
        "dataset": "CMx7-MM (Ajra et al. 2026, OpenNeuro ds007554)",
        "n_recordings": n_recordings,
        "sampling_rate": SAMPLING_RATE,
        "total_samples": total_samples,
        "duration_sec": float(total_samples / SAMPLING_RATE),
        "tasks": tasks,
        "regions": {
            region: {
                "channels": channels,
                "n_channels": len(channels),
            }
            for region, channels in REGIONS.items()
        },
    }

    with open(sub_out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="CMx7-MM EEG Preprocessor")
    parser.add_argument("--subjects", nargs="+", default=None,
                        help="Specific subjects to process (default: all 30)")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Specific tasks (default: all 7)")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Output directory override")
    args = parser.parse_args()

    global OUT_DIR
    if args.outdir:
        OUT_DIR = Path(args.outdir)

    subjects = args.subjects or SUBJECTS
    tasks = args.tasks or TASKS

    print("=" * 60)
    print("CMx7-MM EEG Preprocessing")
    print(f"  Dataset: {RAW_DIR}")
    print(f"  Output:  {OUT_DIR}")
    print(f"  Subjects: {len(subjects)}")
    print(f"  Tasks: {tasks}")
    print(f"  Sampling rate: {SAMPLING_RATE} Hz (native, no resampling)")
    print("=" * 60)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for sub in subjects:
        print(f"\n  {sub}:")
        try:
            preprocess_subject(sub, tasks)
        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 60)
    print("Region channel counts (32ch montage):")
    for region, channels in REGIONS.items():
        print(f"  {region}: {len(channels)} channels")
    print(f"  left_hemisphere: {len(LEFT_HEMISPHERE)} channels")
    print(f"  right_hemisphere: {len(RIGHT_HEMISPHERE)} channels")
    print(f"  midline: {len(MIDLINE)} channels")
    print(f"\nOutput: {OUT_DIR}")


if __name__ == "__main__":
    main()
