"""Full TeLC analysis across ALL TeLC datasets.

Extracts THY1-TeLC, runs NeuroGate inference on all TeLC/control sessions,
computes R² where ground truth exists, saves everything.

Usage:
    python -m production.experiments.telc_full_analysis
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.signal import decimate

from ..model import NeuroGate, SpectroTemporalEncoder
from ..train import per_channel_normalize

# ============================================================================
# Paths
# ============================================================================
CKPT_BASE = Path("/data/checkpoints/phase_five")
OUTPUT = Path("/data/synthetic/TeLC_experiment")
THY1_RAW = Path("/data/PCx1/THY1-TeLC/raw")
THY1_PROC = Path("/data/PCx1/THY1-TeLC/processed")

WINDOW = 4000
STRIDE = 2000
SR_RAW = 30000
SR_OUT = 1000
N_CH = 32

# ============================================================================
# THY1-TeLC Catalog (parsed from ExperimentCatalog)
# ============================================================================
# Format: (date, recording, bank) -> (region, condition)
# region: B=OB, P=PCx. condition: C=control, T=TeLC

THY1_CATALOG = {
    # Control sessions (8 recordings) — both OB and PCx
    ("151117", "151117-1", "bank2"): ("OB", "C"),
    ("151117", "151117-1", "bank1"): ("PCx", "C"),
    ("151117", "151117-4", "bank2"): ("OB", "C"),
    ("151117", "151117-4", "bank1"): ("PCx", "C"),
    ("151119", "151119-2", "bank1"): ("OB", "C"),
    ("151119", "151119-2", "bank2"): ("PCx", "C"),
    ("151119", "151119-3", "bank1"): ("OB", "C"),
    ("151119", "151119-3", "bank2"): ("PCx", "C"),
    ("151122", "151122-1", "bank1"): ("OB", "C"),
    ("151122", "151122-1", "bank2"): ("PCx", "C"),
    ("151122", "151122-2", "bank1"): ("OB", "C"),
    ("151122", "151122-2", "bank2"): ("PCx", "C"),
    ("151214", "151214-1", "bank1"): ("OB", "C"),
    ("151214", "151214-1", "bank2"): ("PCx", "C"),
    ("151216", "151216-1", "bank1"): ("OB", "C"),
    ("151216", "151216-1", "bank2"): ("PCx", "C"),
    # TeLC sessions (15 recordings) — both OB and PCx
    ("150627", "150627-1", "bank2"): ("OB", "T"),
    ("150627", "150627-1", "bank1"): ("PCx", "T"),
    ("151116", "151116-3", "bank2"): ("OB", "T"),
    ("151116", "151116-3", "bank1"): ("PCx", "T"),
    ("151116", "151116-4", "bank2"): ("OB", "T"),
    ("151116", "151116-4", "bank1"): ("PCx", "T"),
    ("151118", "151118-1", "bank2"): ("OB", "T"),
    ("151118", "151118-1", "bank1"): ("PCx", "T"),
    ("151118", "151118-3", "bank2"): ("OB", "T"),
    ("151118", "151118-3", "bank1"): ("PCx", "T"),
    ("151120", "151120-2", "bank2"): ("OB", "T"),
    ("151120", "151120-2", "bank1"): ("PCx", "T"),
    ("151120", "151120-3", "bank2"): ("OB", "T"),
    ("151120", "151120-3", "bank1"): ("PCx", "T"),
    ("151121", "151121-1", "bank2"): ("OB", "T"),
    ("151121", "151121-1", "bank1"): ("PCx", "T"),
    ("151213", "151213-1", "bank2"): ("OB", "T"),
    ("151213", "151213-1", "bank1"): ("PCx", "T"),
    ("151213", "151213-2", "bank2"): ("OB", "T"),
    ("151213", "151213-2", "bank1"): ("PCx", "T"),
    ("151215", "151215-1", "bank2"): ("OB", "T"),
    ("151215", "151215-1", "bank1"): ("PCx", "T"),
    ("151220", "151220-2", "bank2"): ("OB", "T"),
    ("151220", "151220-2", "bank1"): ("PCx", "T"),
    ("151220", "151220-3", "bank2"): ("OB", "T"),
    ("151220", "151220-3", "bank1"): ("PCx", "T"),
    ("151222", "151222-1", "bank2"): ("OB", "T"),
    ("151222", "151222-1", "bank1"): ("PCx", "T"),
    ("151222", "151222-2", "bank2"): ("OB", "T"),
    ("151222", "151222-2", "bank1"): ("PCx", "T"),
}


def get_thy1_recordings():
    """Parse catalog into per-recording configs with OB and PCx bank info."""
    recordings = {}
    for (date, rec, bank), (region, condition) in THY1_CATALOG.items():
        key = f"{rec}_{condition}"
        if key not in recordings:
            recordings[key] = {
                "date": date, "recording": rec, "condition": condition,
            }
        recordings[key][f"{region.lower()}_bank"] = bank
    # Only keep recordings that have BOTH OB and PCx
    return {k: v for k, v in recordings.items()
            if "ob_bank" in v and "pcx_bank" in v}


# ============================================================================
# Extraction
# ============================================================================


def load_raw_dat(path: Path) -> np.ndarray:
    """Load raw (32, T) int16 from .dat or .dat.gz."""
    print(f"      Loading {path.name}...", end=" ", flush=True)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            data = f.read()
    else:
        data = path.read_bytes()
    arr = np.frombuffer(data, dtype=np.int16)
    n = len(arr) // N_CH
    arr = arr[:n * N_CH].reshape(n, N_CH).T
    print(f"{arr.shape[1]/SR_RAW:.0f}s")
    return arr


def find_raw_file(raw_dir: Path, rec: str, bank: str) -> Optional[Path]:
    """Find .dat or .dat.gz file with various path patterns."""
    candidates = [
        raw_dir / rec / f"{rec}_{bank}.dat.gz",
        raw_dir / rec / f"{rec}_{bank}.dat",
        raw_dir / f"{rec}_{bank}.dat.gz",
        raw_dir / f"{rec}_{bank}.dat",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def extract_and_downsample(raw_path: Path) -> Optional[np.ndarray]:
    """Load raw .dat/.dat.gz, lowpass 500Hz, resample_poly to 1kHz. NO z-score.

    Matches Simul pipeline exactly (pcx1_preprocess_final.py).
    """
    from scipy.signal import butter, sosfiltfilt, resample_poly

    if raw_path is None or not raw_path.exists():
        return None
    raw = load_raw_dat(raw_path)
    data = raw.astype(np.float64)

    # 1. Lowpass filter at 500Hz (anti-aliasing) — same as Simul
    nyq = SR_RAW / 2
    sos = butter(4, 500 / nyq, btype="low", output="sos")
    data = sosfiltfilt(sos, data, axis=-1)

    # 2. Polyphase resample 30kHz → 1kHz — same as Simul
    data = resample_poly(data, up=1, down=30, axis=1)

    # NO z-score — done at training time by NeuroGate's per_channel_normalize
    return data.astype(np.float32)


def extract_thy1_telc():
    """Extract all THY1-TeLC recordings to 1kHz."""
    print("=" * 70)
    print("EXTRACTING THY1-TeLC recordings")
    print("=" * 70)

    recordings = get_thy1_recordings()
    print(f"  {len(recordings)} recordings with both OB+PCx")

    out_base = OUTPUT / "thy1_telc_continuous"

    for key, cfg in sorted(recordings.items()):
        date = cfg["date"]
        rec = cfg["recording"]
        cond = cfg["condition"]
        out_dir = out_base / key

        if (out_dir / "metadata.json").exists():
            print(f"  {key}: already extracted")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  {key} (date={date}, cond={'TeLC' if cond=='T' else 'Control'}):")

        # Find raw files — THY1-TeLC has nested structure
        # Try: raw/date/recording/recording_bank.dat.gz
        # Or: raw/date.tar.gz (need to check)
        ob_bank = cfg["ob_bank"]
        pcx_bank = cfg["pcx_bank"]

        # Check various path patterns
        raw_dir = THY1_RAW / date / rec
        if not raw_dir.exists():
            raw_dir = THY1_RAW / date
        if not raw_dir.exists():
            # Might be in a tar.gz — check if extracted
            print(f"    WARNING: raw dir not found for {key}, checking tar...")
            tar_path = THY1_RAW / f"{date}.tar.gz"
            if tar_path.exists():
                import tarfile
                print(f"    Extracting {tar_path.name}...")
                with tarfile.open(tar_path, "r:gz") as tf:
                    tf.extractall(THY1_RAW)
                raw_dir = THY1_RAW / date / rec
                if not raw_dir.exists():
                    raw_dir = THY1_RAW / date

        ob_path = find_raw_file(raw_dir, rec, ob_bank)
        pcx_path = find_raw_file(raw_dir, rec, pcx_bank)

        if ob_path is None:
            print(f"    WARNING: OB file not found in {raw_dir}")
            continue

        ob_1k = extract_and_downsample(ob_path)
        pcx_1k = extract_and_downsample(pcx_path)

        if ob_1k is None or pcx_1k is None:
            print(f"    WARNING: extraction failed")
            continue

        # Truncate to same length
        min_len = min(ob_1k.shape[1], pcx_1k.shape[1])
        ob_1k = ob_1k[:, :min_len]
        pcx_1k = pcx_1k[:, :min_len]

        np.save(out_dir / "OB.npy", ob_1k)
        np.save(out_dir / "PCx.npy", pcx_1k)

        metadata = {
            "recording": rec, "date": date, "condition": cond,
            "condition_label": "TeLC" if cond == "T" else "Control",
            "ob_bank": ob_bank, "pcx_bank": pcx_bank,
            "sampling_rate": SR_OUT, "n_channels": N_CH,
            "n_samples": int(min_len),
            "duration_sec": float(min_len / SR_OUT),
            "ob_shape": list(ob_1k.shape), "pcx_shape": list(pcx_1k.shape),
        }
        with open(out_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"    OB: {ob_1k.shape}, PCx: {pcx_1k.shape}, {min_len/SR_OUT:.0f}s")
        del ob_1k, pcx_1k


# ============================================================================
# Model loading and inference
# ============================================================================


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    model = NeuroGate(
        in_channels=32, out_channels=32, base=config.get("base_channels", 256),
        n_odors=1, emb_dim=config.get("emb_dim", 128),
        cond_mode=config.get("cond_mode", "cross_attn_gated"),
        n_downsample=config.get("n_downsample", 2), conv_type="modern", use_se=True,
        use_adaptive_scaling=config.get("use_adaptive_scaling", True),
        activation=config.get("activation", "gelu"),
        skip_type=config.get("skip_type", "add"), sampling_rate=1000,
    )
    cond_enc = SpectroTemporalEncoder(in_channels=32, emb_dim=config.get("emb_dim", 128))
    model.load_state_dict(ckpt["model"], strict=False)
    if "cond_encoder" in ckpt:
        cond_enc.load_state_dict(ckpt["cond_encoder"], strict=False)
    model.eval().to(device)
    cond_enc.eval().to(device)
    return model, cond_enc


def window_signal(signal, window=WINDOW, stride=STRIDE):
    C, T = signal.shape
    starts = list(range(0, T - window + 1, stride))
    out = np.zeros((len(starts), C, window), dtype=np.float32)
    for i, s in enumerate(starts):
        out[i] = signal[:, s:s + window]
    return out


@torch.no_grad()
def predict_batch(model, cond_enc, windows, device, batch_size=64):
    N = windows.shape[0]
    preds = []
    for i in range(0, N, batch_size):
        x = torch.from_numpy(windows[i:i+batch_size]).float().to(device)
        x = per_channel_normalize(x)
        cond = cond_enc(x)
        pred = model(x, cond_emb=cond)
        preds.append(pred.cpu().numpy())
    return np.concatenate(preds, axis=0)


def pooled_metrics(pred, target):
    pf = pred.flatten().astype(np.float64)
    tf = target.flatten().astype(np.float64)
    pc, tc = pf - pf.mean(), tf - tf.mean()
    r = float(np.dot(pc, tc) / max(np.sqrt(np.dot(pc, pc)) * np.sqrt(np.dot(tc, tc)), 1e-12))
    ss_res = np.sum((pf - tf) ** 2)
    ss_tot = np.sum(tc ** 2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    mse = float(np.mean((pf - tf) ** 2))
    mae = float(np.mean(np.abs(pf - tf)))
    return {"pearson_r": r, "r2": r2, "mse": mse, "mae": mae}


# ============================================================================
# Run inference on THY1-TeLC (has both OB and PCx = can compute R²!)
# ============================================================================


def run_thy1_inference(device):
    """Run both OB→PCx and PCx→OB on THY1-TeLC and compute R²."""
    print("\n" + "=" * 70)
    print("THY1-TeLC INFERENCE (both directions, R² computable!)")
    print("=" * 70)

    cont_dir = OUTPUT / "thy1_telc_continuous"
    if not cont_dir.exists():
        print("  No extracted data. Run extraction first.")
        return {}

    recordings = sorted([d.name for d in cont_dir.iterdir() if d.is_dir()])
    print(f"  {len(recordings)} recordings available")

    all_results = {}

    for direction, ckpt_pattern, src_key, tgt_key in [
        ("ob_to_pcx", "pcx1_fwd", "OB", "PCx"),
        ("pcx_to_ob", "pcx1_rev", "PCx", "OB"),
    ]:
        ckpts = sorted(CKPT_BASE.glob(f"{ckpt_pattern}/*/best_model.pt"))
        if not ckpts:
            print(f"\n  No checkpoints for {direction}")
            continue

        # Use first seed
        ckpt_path = str(ckpts[0])
        fold_name = ckpts[0].parent.name
        print(f"\n  Direction: {direction} (model: {fold_name})")
        model, cond_enc = load_model(ckpt_path, device)

        print(f"  {'Recording':<22} {'Cond':<8} {'N_win':>6} {'r':>8} {'R²':>8} {'MSE':>8}")
        print(f"  {'-' * 65}")

        for rec_name in recordings:
            rec_dir = cont_dir / rec_name
            meta = json.load(open(rec_dir / "metadata.json"))
            cond = meta["condition_label"]

            src = np.load(rec_dir / f"{src_key}.npy")
            tgt = np.load(rec_dir / f"{tgt_key}.npy")

            src_win = window_signal(src)
            tgt_win = window_signal(tgt)

            pred_win = predict_batch(model, cond_enc, src_win, device)

            metrics = pooled_metrics(pred_win, tgt_win)

            # Save predictions
            save_dir = OUTPUT / f"thy1_{direction}" / f"{fold_name}_{rec_name}"
            save_dir.mkdir(parents=True, exist_ok=True)
            np.save(save_dir / "source.npy", src_win)
            np.save(save_dir / "predicted.npy", pred_win)
            np.save(save_dir / "target.npy", tgt_win)
            np.save(save_dir / "labels.npy", np.zeros(len(src_win), dtype=np.int64))
            with open(save_dir / "metadata.json", "w") as f:
                json.dump({**meta, "direction": direction, "model_fold": fold_name,
                           "metrics": metrics, "n_windows": int(len(src_win)),
                           "source_shape": list(src_win.shape),
                           "predicted_shape": list(pred_win.shape),
                           "target_shape": list(tgt_win.shape)}, f, indent=2)

            print(f"  {rec_name:<22} {cond:<8} {len(src_win):>6} "
                  f"{metrics['pearson_r']:>8.4f} {metrics['r2']:>8.4f} {metrics['mse']:>8.4f}")

            all_results.setdefault(direction, {})[rec_name] = {
                "condition": cond, "metrics": metrics,
            }

        del model, cond_enc
        torch.cuda.empty_cache()

    # Summary
    for direction, results in all_results.items():
        ctrl = [v["metrics"] for v in results.values() if v["condition"] == "Control"]
        telc = [v["metrics"] for v in results.values() if v["condition"] == "TeLC"]

        if ctrl and telc:
            ctrl_r = np.mean([m["pearson_r"] for m in ctrl])
            ctrl_r2 = np.mean([m["r2"] for m in ctrl])
            telc_r = np.mean([m["pearson_r"] for m in telc])
            telc_r2 = np.mean([m["r2"] for m in telc])
            print(f"\n  {direction} SUMMARY:")
            print(f"    Control ({len(ctrl)} rec): mean r={ctrl_r:.4f}, mean R²={ctrl_r2:.4f}")
            print(f"    TeLC    ({len(telc)} rec): mean r={telc_r:.4f}, mean R²={telc_r2:.4f}")
            print(f"    Diff: r={telc_r - ctrl_r:+.4f}, R²={telc_r2 - ctrl_r2:+.4f}")

    return all_results


# ============================================================================
# Main
# ============================================================================


def main():
    print("#" * 70)
    print("# FULL TeLC ANALYSIS — ALL DATASETS")
    print("#" * 70)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Extract THY1-TeLC
    extract_thy1_telc()

    # 2. Run inference on THY1-TeLC (R² computable)
    thy1_results = run_thy1_inference(device)

    # 3. Save combined results
    out_path = OUTPUT / "telc_full_results.json"
    with open(out_path, "w") as f:
        json.dump({"thy1_telc": thy1_results}, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    # Final size
    total_npy = sum(1 for _ in OUTPUT.rglob("*.npy"))
    total_gb = sum(f.stat().st_size for f in OUTPUT.rglob("*.npy") if not f.is_symlink()) / 1e9
    print(f"Total TeLC_experiment: {total_npy} .npy files, {total_gb:.1f} GB")


if __name__ == "__main__":
    main()
