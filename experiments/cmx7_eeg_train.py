"""Train NeuroGate on CMx7-MM EEG dataset.

LOSO across 30 subjects, multiple pathways.
Runs each fold as a separate subprocess on a different GPU.

Dataset: Ajra et al. (2026), CMx7-MM, OpenNeuro ds007554
32-channel EEG, 250 Hz, 7 tasks, 3 sessions per subject.

Usage:
    python cmx7_eeg_train.py --pathway frontal_to_parietal
    python cmx7_eeg_train.py --pathway all
    python cmx7_eeg_train.py --pathway all --n_gpus 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DATA_DIR = Path("/run/media/code/TOSHIBA EXT/archive/ds007554_extracted")
OUTPUT_DIR = Path("/run/media/code/TOSHIBA EXT/synthetic/CMx7_EEG")
SUBJECTS = [f"sub-{i:03d}" for i in range(1, 31)]

WINDOW = 1000   # 4s at 250Hz
STRIDE = 500    # 50% overlap

PATHWAYS = {
    # Hemisphere
    "left_to_right": ("left_hemisphere", "right_hemisphere"),
    "right_to_left": ("right_hemisphere", "left_hemisphere"),
    # All 20 region permutations
    "frontal_to_central": ("frontal", "central"),
    "frontal_to_parietal": ("frontal", "parietal"),
    "frontal_to_occipital": ("frontal", "occipital"),
    "frontal_to_temporal": ("frontal", "temporal"),
    "central_to_frontal": ("central", "frontal"),
    "central_to_parietal": ("central", "parietal"),
    "central_to_occipital": ("central", "occipital"),
    "central_to_temporal": ("central", "temporal"),
    "parietal_to_frontal": ("parietal", "frontal"),
    "parietal_to_central": ("parietal", "central"),
    "parietal_to_occipital": ("parietal", "occipital"),
    "parietal_to_temporal": ("parietal", "temporal"),
    "occipital_to_frontal": ("occipital", "frontal"),
    "occipital_to_central": ("occipital", "central"),
    "occipital_to_parietal": ("occipital", "parietal"),
    "occipital_to_temporal": ("occipital", "temporal"),
    "temporal_to_frontal": ("temporal", "frontal"),
    "temporal_to_central": ("temporal", "central"),
    "temporal_to_parietal": ("temporal", "parietal"),
    "temporal_to_occipital": ("temporal", "occipital"),
}

# Channel counts for CMx7 32-channel montage
CH = {"frontal": 7, "central": 9, "parietal": 7, "occipital": 5, "temporal": 4}


def window_signal(signal, window=WINDOW, stride=STRIDE):
    C, T = signal.shape
    starts = list(range(0, T - window + 1, stride))
    out = np.zeros((len(starts), C, window), dtype=np.float32)
    for i, s in enumerate(starts):
        out[i] = signal[:, s:s + window]
    return out


def run_pathway(pathway_name: str, n_gpus: int = 8):
    src_name, tgt_name = PATHWAYS[pathway_name]
    print(f"\n{'=' * 70}")
    print(f"Pathway: {pathway_name} ({src_name} -> {tgt_name})")
    print(f"{'=' * 70}")

    # Check first available subject for channel counts
    for sub in SUBJECTS:
        src_f = DATA_DIR / sub / f"{src_name}.npy"
        if src_f.exists():
            src = np.load(src_f)
            tgt = np.load(DATA_DIR / sub / f"{tgt_name}.npy")
            in_ch, out_ch = src.shape[0], tgt.shape[0]
            break
    else:
        print(f"  ERROR: No data found for {pathway_name}")
        return

    print(f"  Channels: {in_ch} -> {out_ch}")
    print(f"  Window: {WINDOW} samples ({WINDOW/250:.1f}s), stride: {STRIDE}")

    # Filter to subjects that have both source and target files
    valid_subjects = []
    for sub in SUBJECTS:
        if (DATA_DIR / sub / f"{src_name}.npy").exists() and \
           (DATA_DIR / sub / f"{tgt_name}.npy").exists():
            valid_subjects.append(sub)

    print(f"  Valid subjects: {len(valid_subjects)}/{len(SUBJECTS)}")

    procs = []
    result_files = []

    for i, test_sub in enumerate(valid_subjects):
        gpu_id = i % n_gpus
        train_subs = [s for s in valid_subjects if s != test_sub]

        result_file = tempfile.mktemp(suffix=".json", prefix=f"cmx7_{test_sub}_")
        result_files.append((test_sub, result_file))

        train_subs_str = json.dumps(train_subs)

        script = f"""
import json, os, sys, numpy as np, torch, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
sys.path.insert(0, "/run/media/code/TOSHIBA EXT")

from pathlib import Path
from production.model import NeuroGate, SpectroTemporalEncoder
from production.train import per_channel_normalize

WINDOW = {WINDOW}
STRIDE = {STRIDE}
DATA_DIR = Path("{DATA_DIR}")

def window_signal(signal):
    C, T = signal.shape
    starts = list(range(0, T - WINDOW + 1, STRIDE))
    out = np.zeros((len(starts), C, WINDOW), dtype=np.float32)
    for i, s in enumerate(starts):
        out[i] = signal[:, s:s + WINDOW]
    return out

def load_sub(sub):
    src = np.load(DATA_DIR / sub / "{src_name}.npy")
    tgt = np.load(DATA_DIR / sub / "{tgt_name}.npy")
    T = min(src.shape[1], tgt.shape[1])
    return window_signal(src[:, :T]), window_signal(tgt[:, :T])

# Load training data
train_subs = {train_subs_str}
all_src, all_tgt = [], []
for s in train_subs:
    try:
        src_w, tgt_w = load_sub(s)
        all_src.append(src_w)
        all_tgt.append(tgt_w)
    except Exception as e:
        print(f"  Skip {{s}}: {{e}}")

X_train = np.concatenate(all_src)
Y_train = np.concatenate(all_tgt)

X_test, Y_test = load_sub("{test_sub}")

# Val split
n_val = max(1, int(len(X_train) * 0.15))
X_val = X_train[-n_val:]
Y_val = Y_train[-n_val:]
X_train = X_train[:-n_val]
Y_train = Y_train[:-n_val]

print(f"[GPU {gpu_id}] {test_sub}: train={{X_train.shape}}, val={{X_val.shape}}, test={{X_test.shape}}")

# Model
in_ch, out_ch = {in_ch}, {out_ch}
device = torch.device("cuda:0")

model = NeuroGate(
    in_channels=in_ch, out_channels=out_ch, base=256,
    n_odors=1, emb_dim=128, cond_mode="cross_attn_gated",
    n_downsample=2, conv_type="modern", use_se=True,
    use_adaptive_scaling=True, activation="gelu",
    skip_type="add", sampling_rate=250,
).to(device)

cond_enc = SpectroTemporalEncoder(
    in_channels=in_ch, emb_dim=128,
).to(device)

optimizer = torch.optim.AdamW(
    list(model.parameters()) + list(cond_enc.parameters()),
    lr=1e-3, weight_decay=0.0
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)

batch_size = 64
best_val_loss = float("inf")
patience = 10
patience_counter = 0
ckpt_dir = tempfile.mkdtemp()

for epoch in range(60):
    model.train(); cond_enc.train()
    idx = np.random.permutation(len(X_train))
    total_loss, nb = 0, 0
    for start in range(0, len(idx), batch_size):
        bi = idx[start:start+batch_size]
        x = per_channel_normalize(torch.from_numpy(X_train[bi]).float().to(device))
        y = per_channel_normalize(torch.from_numpy(Y_train[bi]).float().to(device))
        pred = model(x, cond_emb=cond_enc(x))
        loss = torch.nn.functional.l1_loss(pred, y)
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item(); nb += 1
    scheduler.step()
    train_loss = total_loss / nb

    # Validation (batched to avoid OOM)
    model.eval(); cond_enc.eval()
    val_losses = []
    with torch.no_grad():
        for vs in range(0, len(X_val), batch_size):
            vb = slice(vs, vs + batch_size)
            vx = per_channel_normalize(torch.from_numpy(X_val[vb]).float().to(device))
            vy = per_channel_normalize(torch.from_numpy(Y_val[vb]).float().to(device))
            vp = model(vx, cond_emb=cond_enc(vx))
            val_losses.append(torch.nn.functional.l1_loss(vp, vy).item())
    val_loss = np.mean(val_losses)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({{"model": model.state_dict(), "cond_enc": cond_enc.state_dict()}},
                    os.path.join(ckpt_dir, "best.pt"))
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            break

# Load best and evaluate
ckpt = torch.load(os.path.join(ckpt_dir, "best.pt"), weights_only=True)
model.load_state_dict(ckpt["model"])
cond_enc.load_state_dict(ckpt["cond_enc"])
model.eval(); cond_enc.eval()

# Batched evaluation to avoid OOM
all_pred, all_tgt, all_src = [], [], []
with torch.no_grad():
    for ts in range(0, len(X_test), batch_size):
        tb = slice(ts, ts + batch_size)
        tx = per_channel_normalize(torch.from_numpy(X_test[tb]).float().to(device))
        ty = per_channel_normalize(torch.from_numpy(Y_test[tb]).float().to(device))
        tp = model(tx, cond_emb=cond_enc(tx))
        all_pred.append(tp.cpu().numpy())
        all_tgt.append(ty.cpu().numpy())
        all_src.append(tx.cpu().numpy())

pred_np = np.concatenate(all_pred)
tgt_np = np.concatenate(all_tgt)
src_np = np.concatenate(all_src)

# Pearson r (flattened)
from scipy.stats import pearsonr
r, _ = pearsonr(pred_np.flatten(), tgt_np.flatten())
r2 = r ** 2

# Save predictions
out_dir = Path("{OUTPUT_DIR}") / "{pathway_name}" / "{test_sub}"
out_dir.mkdir(parents=True, exist_ok=True)
np.save(out_dir / "predicted.npy", pred_np.astype(np.float32))
np.save(out_dir / "target.npy", tgt_np.astype(np.float32))
np.save(out_dir / "source.npy", src_np.astype(np.float32))
np.save(out_dir / "labels.npy", np.zeros(len(pred_np), dtype=np.int64))

metadata = {{
    "subject": "{test_sub}",
    "pathway": "{pathway_name}",
    "source_region": "{src_name}",
    "target_region": "{tgt_name}",
    "in_channels": in_ch,
    "out_channels": out_ch,
    "sampling_rate": 250,
    "window": WINDOW,
    "stride": STRIDE,
    "val_metrics": {{"pearson_r": float(r), "r2": float(r2)}},
    "test_metrics": {{"pearson_r": float(r), "r2": float(r2)}},
    "n_train": len(X_train),
    "n_val": len(X_val),
    "n_test": len(X_test),
    "best_epoch": epoch - patience_counter,
    "best_val_loss": best_val_loss,
}}
with open(out_dir / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Save result
with open("{result_file}", "w") as f:
    json.dump({{"subject": "{test_sub}", "pearson_r": float(r), "r2": float(r2)}}, f)

print(f"  {test_sub}: r={{r:.4f}}, R2={{r2:.4f}}")
"""

        # Launch subprocess
        proc = subprocess.Popen(
            ["python3", "-c", script],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        procs.append((test_sub, proc, result_file))
        print(f"  {test_sub} -> GPU {gpu_id} (pid {proc.pid})")

        # If we've filled all GPUs, wait for the batch
        if len(procs) >= n_gpus:
            for sub, p, rf in procs:
                out, _ = p.communicate()
                print(out.decode() if out else "")
            procs = []

    # Wait for remaining
    for sub, p, rf in procs:
        out, _ = p.communicate()
        print(out.decode() if out else "")

    # Collect results
    print(f"\n  RESULTS ({pathway_name}):")
    results = []
    for sub, rf in result_files:
        try:
            with open(rf) as f:
                r = json.load(f)
            results.append(r)
            print(f"    {sub}: r={r['pearson_r']:.4f}, R2={r['r2']:.4f}")
        except Exception:
            print(f"    {sub}: FAILED")

    if results:
        mean_r = np.mean([r["pearson_r"] for r in results])
        mean_r2 = np.mean([r["r2"] for r in results])
        print(f"\n  Mean: r={mean_r:.4f}, R2={mean_r2:.4f}")


def main():
    parser = argparse.ArgumentParser(description="CMx7 EEG NeuroGate Training")
    parser.add_argument("--pathway", type=str, default="central_to_frontal",
                        help="Pathway name or 'all'")
    parser.add_argument("--n_gpus", type=int, default=8,
                        help="Number of GPUs to use")
    args = parser.parse_args()

    print("=" * 70)
    print("CMx7-MM EEG Training (NeuroGate)")
    print(f"  Data: {DATA_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  GPUs: {args.n_gpus}")
    print(f"  Window: {WINDOW} samples ({WINDOW/250:.1f}s)")
    print("=" * 70)

    if args.pathway == "all":
        for pw in PATHWAYS:
            run_pathway(pw, n_gpus=args.n_gpus)
    else:
        if args.pathway not in PATHWAYS:
            print(f"Unknown pathway: {args.pathway}")
            print(f"Available: {list(PATHWAYS.keys())}")
            return
        run_pathway(args.pathway, n_gpus=args.n_gpus)


if __name__ == "__main__":
    main()
