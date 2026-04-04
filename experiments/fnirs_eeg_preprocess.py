"""EEG+fNIRS Dataset Preprocessor (ds004514).

EEG: 64ch Biosemi (A1-A32,B1-B32 → 10-20 names), 2048Hz → downsample to 256Hz
fNIRS: 28ch (14 pairs × 2 wavelengths), 7.8Hz

Same region grouping as P300 EEG for the EEG part.
fNIRS grouped by source optode positions.

Usage:
    python fnirs_eeg_preprocess.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mne
import numpy as np
from scipy.signal import resample_poly

RAW_DIR = Path("/data/EEG_fNIRS/downloaded")
META_DIR = Path("/data/EEG_fNIRS/raw")
OUT_DIR = Path("/data/EEG_fNIRS/extracted")
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 13)]

# Biosemi A1-A32,B1-B32 → 10-20 mapping
BIOSEMI_TO_1020 = [
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3",
    "FC1", "C1", "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1",
    "P3", "P5", "P7", "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz",
    "Pz", "CPz", "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4",
    "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz", "C2", "C4",
    "C6", "T8", "TP8", "CP6", "CP4", "CP2", "P2", "P4", "P6", "P8",
    "P10", "PO8", "PO4", "O2",
]

REGIONS = {
    "frontal": ["Fp1", "Fp2", "Fpz", "AF3", "AF4", "AF7", "AF8", "AFz",
                "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "Fz"],
    "central": ["FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FCz", "FT7", "FT8",
                "C1", "C2", "C3", "C4", "C5", "C6", "Cz"],
    "parietal": ["CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz",
                 "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "Pz", "POz"],
    "occipital": ["PO3", "PO4", "PO7", "PO8", "O1", "O2", "Oz", "Iz"],
    "temporal": ["T7", "T8", "TP7", "TP8"],
}


def process_eeg(sub: str):
    """Load BDF, rename channels, downsample to 256Hz, save per-region."""
    bdf_path = RAW_DIR / sub / "eeg" / f"{sub}_task-eeg_eeg.bdf"
    raw = mne.io.read_raw_bdf(str(bdf_path), preload=True, verbose=False)

    # Pick only EEG channels (A1-A32, B1-B32 = first 64)
    eeg_picks = [f"A{i}" for i in range(1, 33)] + [f"B{i}" for i in range(1, 33)]
    available = [ch for ch in eeg_picks if ch in raw.ch_names]
    raw.pick_channels(available)

    # Rename to 10-20
    rename = {old: new for old, new in zip(available, BIOSEMI_TO_1020[:len(available)])}
    raw.rename_channels(rename)

    # Downsample 2048 → 256 Hz
    raw.resample(256, verbose=False)

    data = raw.get_data().astype(np.float32)  # (64, T)
    ch_names = raw.ch_names

    # Save per-region
    out = OUT_DIR / "eeg" / sub
    out.mkdir(parents=True, exist_ok=True)

    for region, channels in REGIONS.items():
        idx = [ch_names.index(ch) for ch in channels if ch in ch_names]
        region_data = data[idx]
        np.save(out / f"{region}.npy", region_data)

    # Save full
    np.save(out / "full_64ch.npy", data)

    metadata = {
        "subject": sub, "sampling_rate": 256, "n_channels": len(ch_names),
        "total_samples": data.shape[1], "duration_sec": float(data.shape[1] / 256),
        "regions": {r: {"n_channels": len([c for c in chs if c in ch_names])}
                    for r, chs in REGIONS.items()},
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return data.shape, metadata["duration_sec"]


def process_fnirs(sub: str):
    """Load SNIRF, save as numpy."""
    snirf_path = RAW_DIR / sub / "nirs" / f"{sub}_task-nirs_nirs.snirf"
    raw = mne.io.read_raw_snirf(str(snirf_path), preload=True, verbose=False)

    data = raw.get_data().astype(np.float32)  # (28, T)
    ch_names = raw.ch_names
    sfreq = raw.info["sfreq"]

    out = OUT_DIR / "fnirs" / sub
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "fnirs_raw.npy", data)

    # Split by wavelength
    ch_785 = [i for i, ch in enumerate(ch_names) if "785" in ch]
    ch_830 = [i for i, ch in enumerate(ch_names) if "830" in ch]
    np.save(out / "fnirs_785nm.npy", data[ch_785])
    np.save(out / "fnirs_830nm.npy", data[ch_830])

    metadata = {
        "subject": sub, "sampling_rate": float(sfreq),
        "n_channels": len(ch_names), "n_channels_785": len(ch_785),
        "n_channels_830": len(ch_830),
        "total_samples": data.shape[1],
        "duration_sec": float(data.shape[1] / sfreq),
        "channels": ch_names,
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return data.shape, metadata["duration_sec"]


def main():
    print("=" * 60)
    print("EEG + fNIRS Preprocessing (ds004514)")
    print("=" * 60)

    for sub in SUBJECTS:
        print(f"\n  {sub}:")
        try:
            eeg_shape, eeg_dur = process_eeg(sub)
            print(f"    EEG:   {eeg_shape}, {eeg_dur:.0f}s")
        except Exception as e:
            print(f"    EEG ERROR: {e}")

        try:
            fnirs_shape, fnirs_dur = process_fnirs(sub)
            print(f"    fNIRS: {fnirs_shape}, {fnirs_dur:.0f}s")
        except Exception as e:
            print(f"    fNIRS ERROR: {e}")

    print(f"\nOutput: {OUT_DIR}")


if __name__ == "__main__":
    main()
