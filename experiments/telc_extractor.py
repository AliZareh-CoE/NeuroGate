#!/usr/bin/env python3
"""
TeLC Dataset Extractor
======================
Extracts continuous LFP from TeLC-OB and TeLC-PCX experiments.
Same pipeline as pcx1_extractor.py but for perturbation conditions.

TeLC-OB: OB recordings, ipsilateral (PCx silenced) vs contralateral (control)
TeLC-PCX: PCx recordings, TeLC-infected vs contralateral control

Usage:
    python telc_extractor.py --all
    python telc_extractor.py --dataset telc-ob
    python telc_extractor.py --dataset telc-pcx
"""
import gzip
import json
import argparse
import numpy as np
import scipy.io as sio
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

SAMPLING_RATE = 30000
N_CHANNELS = 32
OUTPUT_PATH = Path("/data/PCx1/extracted")

# ============================================================================
# TeLC-OB: OB recordings ipsi/contra to TeLC-infected PCx
# From ExperimentCatalog: bank1=T (TeLC side), bank2=C (control side)
# ============================================================================
TELC_OB_CONFIG = {
    "150313": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150317": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150328": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150407": {"loading": "D", "telc_bank": "bank1", "ctrl_bank": "bank2"},
}

# ============================================================================
# TeLC-PCX: PCx recordings, TeLC-infected vs contralateral control
# From ExperimentCatalog: bank1=T (TeLC PCx), bank2=C (control PCx)
# ============================================================================
TELC_PCX_CONFIG = {
    "150220": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": None},  # bank1 only
    "150221": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150223": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": None},
    "150312": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150327": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150403": {"loading": "D", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150406": {"loading": "D", "telc_bank": "bank1", "ctrl_bank": "bank2"},
    "150812": {"loading": "A", "telc_bank": "bank1", "ctrl_bank": "bank2"},
}

# Odor info reused from pcx1_extractor
ODOR_INFO_A = {
    1: "mineral_oil", 2: "ethyl_butyrate_0.03", 3: "ethyl_butyrate_0.1",
    4: "ethyl_butyrate_0.3", 5: "ethyl_butyrate_1.0", 7: "2_hexanone_0.3",
    8: "isoamyl_acetate_0.3", 10: "hexanal_0.03", 11: "hexanal_0.1",
    12: "hexanal_0.3", 13: "hexanal_1.0", 15: "ethyl_tiglate_0.3",
    16: "ethyl_acetate_0.3",
}

ODOR_INFO_D = {
    # Loading D has different odor mapping — we'll extract all trials
    # and label them by index
}


def load_dat_gz(path: Path) -> np.ndarray:
    """Load gzipped raw data -> (32, N_timepoints) int16."""
    print(f"    Loading {path.name}...")
    with gzip.open(path, "rb") as f:
        chunks = []
        pbar = tqdm(desc="      Decompress", unit="MB", leave=False)
        while True:
            chunk = f.read(100 * 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
            pbar.update(len(chunk) / 1024 / 1024)
        pbar.close()
        data = b"".join(chunks)

    arr = np.frombuffer(data, dtype=np.int16)
    n_tp = len(arr) // N_CHANNELS
    arr = arr[: n_tp * N_CHANNELS].reshape(n_tp, N_CHANNELS).T
    print(f"      Shape: {arr.shape}, Duration: {n_tp / SAMPLING_RATE:.1f}s")
    return arr


def preprocess_lfp(arr: np.ndarray) -> np.ndarray:
    """Lowpass 500Hz + resample_poly to 1kHz. NO z-score.
    Matches Simul pipeline (pcx1_preprocess_final.py) exactly."""
    from scipy.signal import butter, sosfiltfilt, resample_poly
    data = arr.astype(np.float64)
    nyq = SAMPLING_RATE / 2
    sos = butter(4, 500 / nyq, btype="low", output="sos")
    data = sosfiltfilt(sos, data, axis=-1)
    data = resample_poly(data, up=1, down=30, axis=1)
    return data.astype(np.float32)


def load_resp(resp_path: Path):
    """Load respiration from .resp file."""
    d = sio.loadmat(str(resp_path))
    return d["RRR"].flatten().astype(np.float32), d["InhTimes"].flatten()


def load_trial_times(efd_path: Path):
    """Load odor onset/offset times from .efd file."""
    try:
        d = sio.loadmat(str(efd_path), squeeze_me=True, struct_as_record=False)
    except NotImplementedError:
        # v7.3 matlab file
        import h5py
        with h5py.File(str(efd_path), "r") as f:
            efd = f["efd"]
            vt = efd["ValveTimes"]
            onsets = np.array(vt["FVSwitchTimesOn"]).flatten()
            offsets = np.array(vt["FVSwitchTimesOff"]).flatten()
        return {"onsets": onsets, "offsets": offsets}

    efd = d["efd"]
    vt = efd.ValveTimes
    fv_on = vt.FVSwitchTimesOn
    fv_off = vt.FVSwitchTimesOff

    all_onsets, all_offsets, all_odors = [], [], []
    n_odors = len(fv_on) if hasattr(fv_on, "__len__") else 1
    for i in range(n_odors):
        onsets = np.atleast_1d(fv_on[i] if n_odors > 1 else fv_on).flatten()
        offsets = np.atleast_1d(fv_off[i] if n_odors > 1 else fv_off).flatten()
        for on, off in zip(onsets, offsets):
            all_onsets.append(float(on))
            all_offsets.append(float(off))
            all_odors.append(i + 1)

    return {
        "onsets": np.array(all_onsets),
        "offsets": np.array(all_offsets),
        "odor_idx": np.array(all_odors),
    }


def extract_telc_session(
    session: str,
    dataset: str,
    config: dict,
    raw_path: Path,
    processed_path: Path,
    output_path: Path,
    force: bool = False,
):
    """Extract one TeLC session to continuous 1kHz LFP."""
    out_dir = output_path / dataset / session
    if (out_dir / "metadata.json").exists() and not force:
        print(f"  {session}: already extracted (use --force)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    loading = config["loading"]

    print(f"\n{'=' * 60}")
    print(f"  {dataset} / {session} (loading={loading})")
    print(f"{'=' * 60}")

    # Load TeLC bank
    telc_bank = config["telc_bank"]
    telc_raw_path = raw_path / session / f"{session}_{telc_bank}.dat.gz"
    if telc_raw_path.exists():
        telc_raw = load_dat_gz(telc_raw_path)
        print("    Preprocessing TeLC (lowpass 500Hz + resample_poly to 1kHz)...")
        telc_1k = preprocess_lfp(telc_raw)
        np.save(out_dir / "telc.npy", telc_1k)
        print(f"      Saved telc.npy: {telc_1k.shape}")
        del telc_raw
    else:
        print(f"    WARNING: {telc_raw_path} not found")
        telc_1k = None

    # Load control bank (if exists)
    ctrl_bank = config.get("ctrl_bank")
    ctrl_1k = None
    if ctrl_bank:
        ctrl_raw_path = raw_path / session / f"{session}_{ctrl_bank}.dat.gz"
        if ctrl_raw_path.exists():
            ctrl_raw = load_dat_gz(ctrl_raw_path)
            print("    Preprocessing control (lowpass 500Hz + resample_poly to 1kHz)...")
            ctrl_1k = preprocess_lfp(ctrl_raw)
            np.save(out_dir / "control.npy", ctrl_1k)
            print(f"      Saved control.npy: {ctrl_1k.shape}")
            del ctrl_raw

    # Load respiration
    resp_path = processed_path / session / f"{session}.resp"
    if resp_path.exists():
        resp, breath_times = load_resp(resp_path)
        np.save(out_dir / "resp.npy", resp)
        np.save(out_dir / "breath_times.npy", breath_times)
        print(f"    Resp: {len(resp)} samples, {len(breath_times)} breaths")
    else:
        resp, breath_times = None, None
        print(f"    WARNING: No resp file")

    # Load trial info from TeLC bank's efd
    efd_path = processed_path / session / f"{session}_{telc_bank}.efd"
    trials = None
    if efd_path.exists():
        trials = load_trial_times(efd_path)
        np.savez(out_dir / "trials.npz", **trials)
        print(f"    Trials: {len(trials['onsets'])} odor presentations")

    # Metadata
    duration_samples = telc_1k.shape[1] if telc_1k is not None else 0
    metadata = {
        "session": session,
        "dataset": dataset,
        "loading": loading,
        "telc_bank": telc_bank,
        "ctrl_bank": ctrl_bank,
        "original_sr": SAMPLING_RATE,
        "output_sr": 1000,
        "n_channels": N_CHANNELS,
        "n_samples_1khz": int(duration_samples),
        "duration_sec": float(duration_samples / 1000),
        "telc_shape": list(telc_1k.shape) if telc_1k is not None else None,
        "ctrl_shape": list(ctrl_1k.shape) if ctrl_1k is not None else None,
        "n_breaths": int(len(breath_times)) if breath_times is not None else 0,
        "n_trials": int(len(trials["onsets"])) if trials is not None else 0,
        "extracted_at": datetime.now().isoformat(),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Done: {out_dir}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="TeLC Dataset Extractor")
    parser.add_argument(
        "--dataset",
        choices=["telc-ob", "telc-pcx", "all"],
        default="all",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--session", type=str, default=None)
    args = parser.parse_args()

    datasets = []
    if args.dataset in ("telc-ob", "all"):
        datasets.append(
            ("telc_ob", TELC_OB_CONFIG, Path("/data/PCx1/TeLC-OB/raw"), Path("/data/PCx1/TeLC-OB/processed"))
        )
    if args.dataset in ("telc-pcx", "all"):
        datasets.append(
            ("telc_pcx", TELC_PCX_CONFIG, Path("/data/PCx1/TeLC-PCX/raw"), Path("/data/PCx1/TeLC-PCX/processed"))
        )

    for ds_name, config_map, raw_path, proc_path in datasets:
        print(f"\n{'#' * 60}")
        print(f"# {ds_name.upper()}: {len(config_map)} sessions")
        print(f"{'#' * 60}")

        sessions = [args.session] if args.session else list(config_map.keys())
        for session in sessions:
            if session not in config_map:
                print(f"  Unknown session: {session}")
                continue
            extract_telc_session(
                session, ds_name, config_map[session],
                raw_path, proc_path, OUTPUT_PATH, args.force,
            )

    print("\nDone!")


if __name__ == "__main__":
    main()
