"""Fine-tune Simul-pretrained NeuroGate on THY1-TeLC control recordings.

LOSO within the 8 control recordings, then evaluate on all 15 TeLC recordings.
This separates domain adaptation (Simul→THY1) from the TeLC silencing effect.

Usage:
    python -m production.experiments.telc_finetune
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import torch

OUTPUT = Path("/data/synthetic/TeLC_experiment")
THY1_CONT = OUTPUT / "thy1_telc_continuous"
CKPT_BASE = Path("/data/checkpoints/phase_five")

WINDOW = 4000
STRIDE = 2000


def get_recordings():
    """Get all THY1-TeLC recordings split by condition."""
    ctrl, telc = [], []
    for d in sorted(THY1_CONT.iterdir()):
        if not d.is_dir() or not (d / "metadata.json").exists():
            continue
        meta = json.load(open(d / "metadata.json"))
        if meta["condition"] == "C":
            ctrl.append(d.name)
        else:
            telc.append(d.name)
    return ctrl, telc


def main():
    ctrl_recs, telc_recs = get_recordings()
    print(f"Control: {len(ctrl_recs)} recordings")
    print(f"TeLC:    {len(telc_recs)} recordings")
    print(f"Control: {ctrl_recs}")

    n_gpus = min(8, len(ctrl_recs))

    # For each direction, fine-tune with LOSO on control, eval on TeLC
    for direction, ckpt_pattern, src_key, tgt_key in [
        ("ob_to_pcx", "pcx1_fwd", "OB", "PCx"),
        ("pcx_to_ob", "pcx1_rev", "PCx", "OB"),
    ]:
        ckpts = sorted(CKPT_BASE.glob(f"{ckpt_pattern}/*/best_model.pt"))
        if not ckpts:
            print(f"\n  No checkpoints for {direction}, skipping")
            continue

        base_ckpt = str(ckpts[0])
        print(f"\n{'=' * 70}")
        print(f"Direction: {direction} (base model: {ckpts[0].parent.name})")
        print(f"{'=' * 70}")

        # Launch LOSO fine-tuning: each control recording is held out once
        procs = []
        result_files = []

        for i, test_rec in enumerate(ctrl_recs):
            gpu_id = i % n_gpus
            train_recs = [r for r in ctrl_recs if r != test_rec]

            result_file = tempfile.mktemp(suffix=".json", prefix=f"ft_{test_rec}_")
            result_files.append((test_rec, result_file))

            # Build the fine-tuning script
            train_recs_str = json.dumps(train_recs)
            telc_recs_str = json.dumps(telc_recs)

            script = f"""
import json, os, sys, numpy as np, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
sys.path.insert(0, os.getcwd())

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from production.model import NeuroGate, SpectroTemporalEncoder
from production.train import per_channel_normalize

WINDOW = {WINDOW}
STRIDE = {STRIDE}
THY1 = Path("{THY1_CONT}")

def window_signal(signal, window=WINDOW, stride=STRIDE):
    C, T = signal.shape
    starts = list(range(0, T - window + 1, stride))
    out = np.zeros((len(starts), C, window), dtype=np.float32)
    for i, s in enumerate(starts):
        out[i] = signal[:, s:s + window]
    return out

def load_rec(name, src_key="{src_key}", tgt_key="{tgt_key}"):
    src = np.load(THY1 / name / f"{{src_key}}.npy")
    tgt = np.load(THY1 / name / f"{{tgt_key}}.npy")
    return window_signal(src), window_signal(tgt)

# Load base model
ckpt = torch.load("{base_ckpt}", map_location="cpu", weights_only=False)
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

device = torch.device("cuda:0")
model.to(device)
cond_enc.to(device)

# Load training data (other control recordings)
train_recs = {train_recs_str}
all_src, all_tgt = [], []
for rec in train_recs:
    s, t = load_rec(rec)
    all_src.append(s)
    all_tgt.append(t)
X_train = np.concatenate(all_src)
Y_train = np.concatenate(all_tgt)
print(f"Train: {{X_train.shape}}")

# Fine-tune with small LR, few epochs
model.train()
cond_enc.train()
optimizer = torch.optim.AdamW(
    list(model.parameters()) + list(cond_enc.parameters()),
    lr=1e-4, weight_decay=0.0
)

batch_size = 32
n_epochs = 10
best_loss = float("inf")
best_state = None

# Simple training loop
for epoch in range(n_epochs):
    indices = np.random.permutation(len(X_train))
    total_loss = 0
    n_batches = 0
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start+batch_size]
        x = torch.from_numpy(X_train[idx]).float().to(device)
        y = torch.from_numpy(Y_train[idx]).float().to(device)
        x = per_channel_normalize(x)
        y = per_channel_normalize(y)
        cond = cond_enc(x)
        pred = model(x, cond_emb=cond)
        loss = torch.nn.functional.l1_loss(pred, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    avg_loss = total_loss / n_batches
    if avg_loss < best_loss:
        best_loss = avg_loss
        best_state = {{
            "model": {{k: v.cpu().clone() for k, v in model.state_dict().items()}},
            "cond": {{k: v.cpu().clone() for k, v in cond_enc.state_dict().items()}},
        }}
    print(f"  Epoch {{epoch+1}}/{{n_epochs}}: loss={{avg_loss:.4f}}")

# Restore best
model.load_state_dict(best_state["model"])
cond_enc.load_state_dict(best_state["cond"])
model.eval()
cond_enc.eval()

# Evaluate and save predictions
SAVE_DIR = Path("/data/synthetic/TeLC_experiment/thy1_finetuned_{direction}")

def evaluate_and_save(recs, fold_name):
    results = {{}}
    for rec in recs:
        s, t = load_rec(rec)
        preds = []
        with torch.no_grad():
            for i in range(0, len(s), batch_size):
                x = torch.from_numpy(s[i:i+batch_size]).float().to(device)
                x = per_channel_normalize(x)
                cond = cond_enc(x)
                pred = model(x, cond_emb=cond)
                preds.append(pred.cpu().numpy())
        pred_all = np.concatenate(preds)
        t_norm = per_channel_normalize(torch.from_numpy(t).float()).numpy()
        pf = pred_all.flatten().astype(np.float64)
        tf = t_norm.flatten().astype(np.float64)
        pc, tc = pf - pf.mean(), tf - tf.mean()
        r = float(np.dot(pc, tc) / max(np.sqrt(np.dot(pc,pc))*np.sqrt(np.dot(tc,tc)), 1e-12))
        ss_res = np.sum((pf - tf)**2)
        ss_tot = np.sum(tc**2)
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
        meta = json.load(open(THY1 / rec / "metadata.json"))
        results[rec] = {{"r": r, "r2": r2, "condition": meta["condition_label"]}}
        print(f"    {{rec}} ({{meta['condition_label']}}): r={{r:.4f}}, R2={{r2:.4f}}")

        # Save predictions
        out = SAVE_DIR / fold_name / rec
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "source.npy", s)
        np.save(out / "predicted.npy", pred_all)
        np.save(out / "target.npy", t)
        np.save(out / "labels.npy", np.zeros(len(s), dtype=np.int64))
        with open(out / "metadata.json", "w") as f:
            json.dump({{
                "recording": rec, "condition": meta["condition_label"],
                "direction": "{direction}", "fold": fold_name,
                "test_ctrl": "{test_rec}",
                "pearson_r": r, "r2": r2,
                "n_windows": len(s),
                "source_shape": list(s.shape),
                "predicted_shape": list(pred_all.shape),
                "target_shape": list(t.shape),
            }}, f, indent=2)
    return results

fold_name = "fold_{test_rec}"

print(f"\\nEval on held-out control: {test_rec}")
ctrl_results = evaluate_and_save(["{test_rec}"], fold_name)

print(f"\\nEval on ALL TeLC recordings:")
telc_recs = {telc_recs_str}
telc_results = evaluate_and_save(telc_recs, fold_name)

# Save summary
with open("{result_file}", "w") as f:
    json.dump({{"test_ctrl": ctrl_results, "telc": telc_results, "best_loss": best_loss}}, f, indent=2)
print(f"\\nSaved to {result_file}")
"""

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            proc = subprocess.Popen(
                ["python", "-c", script],
                cwd=str(Path(__file__).resolve().parents[2]),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            procs.append((test_rec, gpu_id, proc))
            print(f"  {test_rec} -> GPU {gpu_id} (pid {proc.pid})")

        # Wait for all
        for test_rec, gpu_id, proc in procs:
            stdout, _ = proc.communicate()
            if stdout:
                for line in stdout.decode().strip().split("\n"):
                    print(f"    {line}")

        # Collect results
        all_ctrl_r, all_telc_r = [], []
        all_ctrl_r2, all_telc_r2 = [], []

        print(f"\n  RESULTS ({direction}):")
        print(f"  {'Held-out Ctrl':<25} {'Ctrl r':>8} {'Ctrl R²':>8} "
              f"{'TeLC r (mean)':>14} {'TeLC R² (mean)':>14}")
        print(f"  {'-' * 75}")

        for test_rec, result_file in result_files:
            if not os.path.exists(result_file):
                print(f"  {test_rec}: FAILED")
                continue
            with open(result_file) as f:
                res = json.load(f)

            ctrl_r = res["test_ctrl"][test_rec]["r"]
            ctrl_r2 = res["test_ctrl"][test_rec]["r2"]
            telc_rs = [v["r"] for v in res["telc"].values()]
            telc_r2s = [v["r2"] for v in res["telc"].values()]

            all_ctrl_r.append(ctrl_r)
            all_ctrl_r2.append(ctrl_r2)
            all_telc_r.extend(telc_rs)
            all_telc_r2.extend(telc_r2s)

            print(f"  {test_rec:<25} {ctrl_r:>8.4f} {ctrl_r2:>8.4f} "
                  f"{np.mean(telc_rs):>14.4f} {np.mean(telc_r2s):>14.4f}")

            os.unlink(result_file)

        if all_ctrl_r:
            print(f"\n  SUMMARY ({direction}):")
            print(f"    Control (LOSO): mean r={np.mean(all_ctrl_r):.4f}, mean R²={np.mean(all_ctrl_r2):.4f}")
            print(f"    TeLC (zero-shot): mean r={np.mean(all_telc_r):.4f}, mean R²={np.mean(all_telc_r2):.4f}")
            print(f"    Diff: r={np.mean(all_telc_r)-np.mean(all_ctrl_r):+.4f}, "
                  f"R²={np.mean(all_telc_r2)-np.mean(all_ctrl_r2):+.4f}")


if __name__ == "__main__":
    main()
