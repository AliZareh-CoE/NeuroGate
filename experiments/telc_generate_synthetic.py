"""Generate synthetic predictions for TeLC experiment.

Runs trained NeuroGate models on TeLC-OB and TeLC-PCX data,
saves in the same format as /data/synthetic for later analysis.

Output: /data/synthetic/TeLC_experiment/
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from ..model import NeuroGate, SpectroTemporalEncoder
from ..train import per_channel_normalize

OUTPUT_ROOT = Path("/data/synthetic/TeLC_experiment")
TELC_OB_PATH = Path("/data/PCx1/extracted/telc_ob")
TELC_PCX_PATH = Path("/data/PCx1/extracted/telc_pcx")
CKPT_BASE = Path("/data/checkpoints/phase_five")

WINDOW = 4000  # samples at 1kHz
STRIDE = 2000  # 50% overlap

TELC_OB_SESSIONS = ["150313", "150317", "150328", "150407"]
TELC_PCX_SESSIONS = ["150220", "150221", "150223", "150312", "150327", "150403", "150406", "150812"]


def load_model(ckpt_path: str, device: torch.device):
    """Load NeuroGate + cond_encoder from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]

    model = NeuroGate(
        in_channels=32, out_channels=32,
        base=config.get("base_channels", 256),
        n_odors=1, emb_dim=config.get("emb_dim", 128),
        cond_mode=config.get("cond_mode", "cross_attn_gated"),
        n_downsample=config.get("n_downsample", 2),
        conv_type="modern", use_se=True,
        use_adaptive_scaling=config.get("use_adaptive_scaling", True),
        activation=config.get("activation", "gelu"),
        skip_type=config.get("skip_type", "add"),
        sampling_rate=1000,
    )
    cond_encoder = SpectroTemporalEncoder(
        in_channels=32, emb_dim=config.get("emb_dim", 128),
    )

    model.load_state_dict(ckpt["model"], strict=False)
    if "cond_encoder" in ckpt:
        cond_encoder.load_state_dict(ckpt["cond_encoder"], strict=False)

    model.eval().to(device)
    cond_encoder.eval().to(device)
    return model, cond_encoder


def window_signal(signal: np.ndarray, window: int = WINDOW, stride: int = STRIDE):
    """Window continuous (C, T) signal into (N, C, window) array."""
    C, T = signal.shape
    starts = list(range(0, T - window + 1, stride))
    windows = np.zeros((len(starts), C, window), dtype=np.float32)
    for i, s in enumerate(starts):
        windows[i] = signal[:, s:s + window]
    return windows


@torch.no_grad()
def predict_batch(model, cond_encoder, source_windows, device, batch_size=64):
    """Run model on windowed data. source_windows: (N, C, T)."""
    N = source_windows.shape[0]
    all_preds = []
    for i in range(0, N, batch_size):
        batch = torch.from_numpy(source_windows[i:i + batch_size]).float().to(device)
        batch = per_channel_normalize(batch)
        cond = cond_encoder(batch)
        pred = model(batch, cond_emb=cond)
        all_preds.append(pred.cpu().numpy())
    return np.concatenate(all_preds, axis=0)


def save_fold(
    out_dir: Path, source: np.ndarray, predicted: np.ndarray,
    metadata: dict, target: np.ndarray = None,
):
    """Save in synthetic-compatible format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "source.npy", source)
    np.save(out_dir / "predicted.npy", predicted)
    labels = np.zeros(len(source), dtype=np.int64)
    np.save(out_dir / "labels.npy", labels)
    if target is not None:
        np.save(out_dir / "target.npy", target)
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def run_telc_ob(device: torch.device):
    """Generate OB→PCx predictions for all TeLC-OB sessions."""
    print("\n" + "=" * 60)
    print("TeLC-OB: Running OB→PCx model on telc + control OB")
    print("=" * 60)

    # Load all available OB→PCx models
    fwd_ckpts = sorted(CKPT_BASE.glob("pcx1_fwd/*/best_model.pt"))
    print(f"  Found {len(fwd_ckpts)} OB→PCx checkpoints")

    for ckpt_path in fwd_ckpts:
        fold_name = ckpt_path.parent.name  # e.g. fold_0_160819_seed0
        print(f"\n  Model: {fold_name}")
        model, cond_enc = load_model(str(ckpt_path), device)

        for session in TELC_OB_SESSIONS:
            telc_data = np.load(TELC_OB_PATH / session / "telc.npy")
            ctrl_data = np.load(TELC_OB_PATH / session / "control.npy")
            meta_src = json.load(open(TELC_OB_PATH / session / "metadata.json"))

            # Window both
            telc_win = window_signal(telc_data)
            ctrl_win = window_signal(ctrl_data)

            print(f"    {session}: telc={telc_win.shape}, ctrl={ctrl_win.shape}")

            # Predict PCx from both OB hemispheres
            pred_telc = predict_batch(model, cond_enc, telc_win, device)
            pred_ctrl = predict_batch(model, cond_enc, ctrl_win, device)

            # Save TeLC side
            base_meta = {
                "session": session,
                "model_fold": fold_name,
                "direction": "ob_to_pcx",
                "condition": "telc",
                "hemisphere": "ipsilateral_to_telc",
                "description": "OB signal from hemisphere where PCx is silenced by TeLC",
                "sampling_rate": 1000,
                "window_size": WINDOW,
                "stride": STRIDE,
                "n_windows": int(telc_win.shape[0]),
                "source_shape": list(telc_win.shape),
                "predicted_shape": list(pred_telc.shape),
                "loading": meta_src.get("loading", "A"),
            }

            save_fold(
                OUTPUT_ROOT / "ob_to_pcx_telc" / f"{fold_name}_{session}",
                source=telc_win, predicted=pred_telc, metadata=base_meta,
            )

            # Save control side
            ctrl_meta = {**base_meta,
                "condition": "control",
                "hemisphere": "contralateral_control",
                "description": "OB signal from hemisphere with intact PCx feedback",
                "n_windows": int(ctrl_win.shape[0]),
                "source_shape": list(ctrl_win.shape),
                "predicted_shape": list(pred_ctrl.shape),
            }
            save_fold(
                OUTPUT_ROOT / "ob_to_pcx_ctrl" / f"{fold_name}_{session}",
                source=ctrl_win, predicted=pred_ctrl, metadata=ctrl_meta,
            )

        del model, cond_enc
        torch.cuda.empty_cache()


def run_telc_ob_reverse(device: torch.device):
    """Generate PCx→OB predictions (reverse direction) if models available.
    Here input=OB, but we treat it as if running PCx→OB in reverse for comparison."""
    print("\n" + "=" * 60)
    print("TeLC-OB: Running PCx→OB model (reverse) on telc + control OB")
    print("=" * 60)

    rev_ckpts = sorted(CKPT_BASE.glob("pcx1_rev/*/best_model.pt"))
    print(f"  Found {len(rev_ckpts)} PCx→OB checkpoints")

    for ckpt_path in rev_ckpts:
        fold_name = ckpt_path.parent.name
        print(f"\n  Model: {fold_name}")
        model, cond_enc = load_model(str(ckpt_path), device)

        for session in TELC_OB_SESSIONS:
            telc_data = np.load(TELC_OB_PATH / session / "telc.npy")
            ctrl_data = np.load(TELC_OB_PATH / session / "control.npy")

            telc_win = window_signal(telc_data)
            ctrl_win = window_signal(ctrl_data)

            print(f"    {session}: telc={telc_win.shape}, ctrl={ctrl_win.shape}")

            # PCx→OB model takes PCx as input, but we feed it OB
            # This tests: does the model respond differently to telc vs ctrl OB?
            pred_telc = predict_batch(model, cond_enc, telc_win, device)
            pred_ctrl = predict_batch(model, cond_enc, ctrl_win, device)

            meta = {
                "session": session, "model_fold": fold_name,
                "direction": "pcx_to_ob", "condition": "telc",
                "hemisphere": "ipsilateral_to_telc",
                "description": "PCx→OB model applied to TeLC OB (cross-direction test)",
                "sampling_rate": 1000, "window_size": WINDOW, "stride": STRIDE,
                "n_windows": int(telc_win.shape[0]),
                "source_shape": list(telc_win.shape),
                "predicted_shape": list(pred_telc.shape),
            }
            save_fold(
                OUTPUT_ROOT / "pcx_to_ob_on_telc_ob" / f"{fold_name}_{session}",
                source=telc_win, predicted=pred_telc, metadata=meta,
            )
            save_fold(
                OUTPUT_ROOT / "pcx_to_ob_on_ctrl_ob" / f"{fold_name}_{session}",
                source=ctrl_win, predicted=pred_ctrl,
                metadata={**meta, "condition": "control",
                          "hemisphere": "contralateral_control",
                          "n_windows": int(ctrl_win.shape[0]),
                          "source_shape": list(ctrl_win.shape),
                          "predicted_shape": list(pred_ctrl.shape)},
            )

        del model, cond_enc
        torch.cuda.empty_cache()


def run_telc_pcx(device: torch.device):
    """Generate PCx→OB predictions for TeLC-PCX sessions."""
    print("\n" + "=" * 60)
    print("TeLC-PCX: Running PCx→OB model on telc + control PCx")
    print("=" * 60)

    rev_ckpts = sorted(CKPT_BASE.glob("pcx1_rev/*/best_model.pt"))
    if not rev_ckpts:
        print("  No PCx→OB checkpoints found, skipping")
        return

    for ckpt_path in rev_ckpts:
        fold_name = ckpt_path.parent.name
        print(f"\n  Model: {fold_name}")
        model, cond_enc = load_model(str(ckpt_path), device)

        for session in TELC_PCX_SESSIONS:
            sess_dir = TELC_PCX_PATH / session
            if not sess_dir.exists():
                continue

            telc_path = sess_dir / "telc.npy"
            ctrl_path = sess_dir / "control.npy"

            if telc_path.exists():
                telc_data = np.load(telc_path)
                telc_win = window_signal(telc_data)
                pred_telc = predict_batch(model, cond_enc, telc_win, device)

                save_fold(
                    OUTPUT_ROOT / "pcx_to_ob_telc_pcx" / f"{fold_name}_{session}",
                    source=telc_win, predicted=pred_telc,
                    metadata={
                        "session": session, "model_fold": fold_name,
                        "direction": "pcx_to_ob", "condition": "telc_pcx",
                        "description": "PCx→OB model on TeLC-silenced PCx",
                        "sampling_rate": 1000, "window_size": WINDOW, "stride": STRIDE,
                        "n_windows": int(telc_win.shape[0]),
                        "source_shape": list(telc_win.shape),
                        "predicted_shape": list(pred_telc.shape),
                    },
                )
                print(f"    {session} telc: {telc_win.shape} -> {pred_telc.shape}")

            if ctrl_path.exists():
                ctrl_data = np.load(ctrl_path)
                ctrl_win = window_signal(ctrl_data)
                pred_ctrl = predict_batch(model, cond_enc, ctrl_win, device)

                save_fold(
                    OUTPUT_ROOT / "pcx_to_ob_ctrl_pcx" / f"{fold_name}_{session}",
                    source=ctrl_win, predicted=pred_ctrl,
                    metadata={
                        "session": session, "model_fold": fold_name,
                        "direction": "pcx_to_ob", "condition": "control_pcx",
                        "description": "PCx→OB model on contralateral control PCx",
                        "sampling_rate": 1000, "window_size": WINDOW, "stride": STRIDE,
                        "n_windows": int(ctrl_win.shape[0]),
                        "source_shape": list(ctrl_win.shape),
                        "predicted_shape": list(pred_ctrl.shape),
                    },
                )
                print(f"    {session} ctrl: {ctrl_win.shape} -> {pred_ctrl.shape}")

        del model, cond_enc
        torch.cuda.empty_cache()


def save_continuous_copies():
    """Also save the raw continuous TeLC signals for reference."""
    print("\n" + "=" * 60)
    print("Saving continuous TeLC signals for reference")
    print("=" * 60)

    cont_dir = OUTPUT_ROOT / "continuous_1khz"

    for session in TELC_OB_SESSIONS:
        src = TELC_OB_PATH / session
        dst = cont_dir / "telc_ob" / session
        dst.mkdir(parents=True, exist_ok=True)
        for f in ["telc.npy", "control.npy", "resp.npy", "breath_times.npy",
                   "trials.npz", "metadata.json"]:
            src_file = src / f
            dst_file = dst / f
            if src_file.exists() and not dst_file.exists():
                os.symlink(str(src_file), str(dst_file))
        print(f"  telc_ob/{session}: linked")

    for session in TELC_PCX_SESSIONS:
        src = TELC_PCX_PATH / session
        if not src.exists():
            continue
        dst = cont_dir / "telc_pcx" / session
        dst.mkdir(parents=True, exist_ok=True)
        for f in ["telc.npy", "control.npy", "resp.npy", "breath_times.npy",
                   "trials.npz", "metadata.json"]:
            src_file = src / f
            dst_file = dst / f
            if src_file.exists() and not dst_file.exists():
                os.symlink(str(src_file), str(dst_file))
        print(f"  telc_pcx/{session}: linked")


def main():
    print("#" * 60)
    print("# TeLC Experiment: Generate Synthetic Predictions")
    print("#" * 60)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. OB→PCx on TeLC-OB (forward direction)
    run_telc_ob(device)

    # 2. PCx→OB on TeLC-OB (reverse direction, cross-test)
    run_telc_ob_reverse(device)

    # 3. PCx→OB on TeLC-PCX
    run_telc_pcx(device)

    # 4. Save continuous signals as symlinks
    save_continuous_copies()

    # Summary
    print("\n" + "=" * 60)
    total_files = sum(1 for _ in OUTPUT_ROOT.rglob("*.npy"))
    total_size_gb = sum(f.stat().st_size for f in OUTPUT_ROOT.rglob("*.npy")) / 1e9
    print(f"Total: {total_files} .npy files, {total_size_gb:.1f} GB")
    print(f"Saved to: {OUTPUT_ROOT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
