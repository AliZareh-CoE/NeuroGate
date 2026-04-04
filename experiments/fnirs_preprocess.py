"""fNIRS Preprocessing for ds004514.

fNIRS has variable channels (28ch for sub-01-06, 22ch for sub-07-12) and
variable sampling rates (7.8Hz vs 8.9Hz). We:
1. Use only the common channels (match by source-detector pair names)
2. Resample all to common rate (7.8Hz)
3. Split into 785nm and 830nm wavelengths
4. Group by source optode position (left/right hemisphere)

For NeuroGate training, we treat 785nm→830nm and vice versa as cross-modality,
and left→right as cross-hemisphere within fNIRS.

Usage:
    python fnirs_preprocess.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample

RAW_DIR = Path("/data/EEG_fNIRS/downloaded")
META_DIR = Path("/data/EEG_fNIRS/raw")
OUT_DIR = Path("/data/EEG_fNIRS/extracted/fnirs_processed")
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 13)]


def get_channel_info(sub: str):
    """Parse channel names and optode positions."""
    ch_file = META_DIR / sub / "nirs" / f"{sub}_task-nirs_channels.tsv"
    with open(ch_file) as f:
        lines = f.readlines()

    channels = []
    for line in lines[1:]:
        parts = line.strip().split("\t")
        name = parts[0]
        ch_type = parts[1]
        source = parts[2]
        detector = parts[3]
        wavelength = parts[4]
        status = parts[7] if len(parts) > 7 else "good"
        if "NIRS" in ch_type:
            channels.append({
                "name": name, "source": source, "detector": detector,
                "wavelength": float(wavelength), "status": status,
            })
    return channels


def process_subject(sub: str):
    """Process one subject's fNIRS data."""
    src_dir = Path(f"/data/EEG_fNIRS/extracted/fnirs/{sub}")
    out = OUT_DIR / sub
    out.mkdir(parents=True, exist_ok=True)

    raw = np.load(src_dir / "fnirs_raw.npy")  # (N_ch, T)
    meta = json.load(open(src_dir / "metadata.json"))
    sfreq = meta["sampling_rate"]
    ch_names = meta["channels"]

    # Parse into 785nm and 830nm
    idx_785, idx_830 = [], []
    pair_names_785, pair_names_830 = [], []
    for i, ch in enumerate(ch_names):
        if "785" in ch:
            idx_785.append(i)
            pair_names_785.append(ch.replace(" 785", ""))
        elif "830" in ch:
            idx_830.append(i)
            pair_names_830.append(ch.replace(" 830", ""))

    data_785 = raw[idx_785]  # (N_785, T)
    data_830 = raw[idx_830]  # (N_830, T)

    # Resample to common rate (7.8125 Hz) if needed
    target_sfreq = 7.8125
    if abs(sfreq - target_sfreq) > 0.1:
        target_len = int(raw.shape[1] * target_sfreq / sfreq)
        data_785 = resample(data_785, target_len, axis=1).astype(np.float32)
        data_830 = resample(data_830, target_len, axis=1).astype(np.float32)
        print(f"    Resampled {sfreq:.1f}Hz → {target_sfreq}Hz")

    # Save
    np.save(out / "fnirs_785nm.npy", data_785)
    np.save(out / "fnirs_830nm.npy", data_830)
    np.save(out / "fnirs_all.npy", raw.astype(np.float32))

    # Group by hemisphere based on optode x-coordinate
    # Negative x = left, positive x = right
    optode_file = META_DIR / sub / "nirs" / f"{sub}_optodes.tsv"
    left_785, right_785, left_830, right_830 = [], [], [], []

    if optode_file.exists():
        optodes = {}
        with open(optode_file) as f:
            for line in f.readlines()[1:]:
                parts = line.strip().split("\t")
                optodes[parts[0]] = float(parts[2])  # x coordinate

        for i, pair in enumerate(pair_names_785):
            source = pair.split("_")[0]
            x = optodes.get(source, 0)
            if x < 0:
                left_785.append(i)
            else:
                right_785.append(i)

        for i, pair in enumerate(pair_names_830):
            source = pair.split("_")[0]
            x = optodes.get(source, 0)
            if x < 0:
                left_830.append(i)
            else:
                right_830.append(i)

        if left_785 and right_785:
            np.save(out / "fnirs_785_left.npy", data_785[left_785])
            np.save(out / "fnirs_785_right.npy", data_785[right_785])
            np.save(out / "fnirs_830_left.npy", data_830[left_830])
            np.save(out / "fnirs_830_right.npy", data_830[right_830])

    metadata = {
        "subject": sub,
        "sampling_rate": target_sfreq,
        "n_channels_785": len(idx_785),
        "n_channels_830": len(idx_830),
        "n_channels_total": len(ch_names),
        "duration_sec": float(data_785.shape[1] / target_sfreq),
        "pair_names_785": pair_names_785,
        "pair_names_830": pair_names_830,
        "n_left_785": len(left_785),
        "n_right_785": len(right_785),
        "n_left_830": len(left_830),
        "n_right_830": len(right_830),
        "shape_785": list(data_785.shape),
        "shape_830": list(data_830.shape),
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main():
    print("=" * 60)
    print("fNIRS Preprocessing (ds004514)")
    print("=" * 60)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for sub in SUBJECTS:
        print(f"\n  {sub}:")
        try:
            m = process_subject(sub)
            print(f"    785nm: {m['n_channels_785']}ch, 830nm: {m['n_channels_830']}ch, "
                  f"{m['duration_sec']:.0f}s")
            print(f"    Left: {m['n_left_785']}, Right: {m['n_right_785']}")
        except Exception as e:
            print(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Find common channels across all subjects
    print(f"\n{'=' * 60}")
    print("Channel consistency check:")
    all_785 = []
    for sub in SUBJECTS:
        m = json.load(open(OUT_DIR / sub / "metadata.json"))
        all_785.append(set(m["pair_names_785"]))
        print(f"  {sub}: {m['n_channels_785']} pairs (785nm)")

    common = set.intersection(*all_785)
    print(f"\n  Common pairs across all 12 subjects: {len(common)}")
    print(f"  {sorted(common)}")


if __name__ == "__main__":
    main()
