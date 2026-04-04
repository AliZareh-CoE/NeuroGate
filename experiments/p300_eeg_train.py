"""Train NeuroGate on P300 EEG dataset.

LOSO across 13 subjects, multiple pathways.
Runs each fold as a separate subprocess on a different GPU.

Usage:
    python p300_eeg_train.py --pathway frontal_to_parietal
    python p300_eeg_train.py --pathway left_to_right
    python p300_eeg_train.py --pathway all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DATA_DIR = Path("/data/P300_EEG/extracted/continuous")
OUTPUT_DIR = Path("/data/synthetic/P300_EEG")
SUBJECTS = [f"sub-{i:03d}" for i in range(1, 14)]

WINDOW = 1024   # 4s at 256Hz
STRIDE = 512    # 50% overlap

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

    # Check channel counts
    src = np.load(DATA_DIR / SUBJECTS[0] / f"{src_name}.npy")
    tgt = np.load(DATA_DIR / SUBJECTS[0] / f"{tgt_name}.npy")
    in_ch, out_ch = src.shape[0], tgt.shape[0]
    print(f"  Channels: {in_ch} -> {out_ch}")
    print(f"  Window: {WINDOW} samples ({WINDOW/256:.1f}s), stride: {STRIDE}")

    procs = []
    result_files = []

    for i, test_sub in enumerate(SUBJECTS):
        gpu_id = i % n_gpus
        train_subs = [s for s in SUBJECTS if s != test_sub]

        result_file = tempfile.mktemp(suffix=".json", prefix=f"p300_{test_sub}_")
        result_files.append((test_sub, result_file))

        train_subs_str = json.dumps(train_subs)

        script = f"""
import json, os, sys, numpy as np, torch, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
sys.path.insert(0, "/root/verb-workspace/Nature")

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
    return window_signal(src), window_signal(tgt)

# Load training data
train_subs = {train_subs_str}
all_src, all_tgt = [], []
for s in train_subs:
    src_w, tgt_w = load_sub(s)
    all_src.append(src_w)
    all_tgt.append(tgt_w)
X_train = np.concatenate(all_src)
Y_train = np.concatenate(all_tgt)

# Load test + val
X_test, Y_test = load_sub("{test_sub}")
# Use last 30% of training as val
n_val = max(1, int(len(X_train) * 0.15))
X_val = X_train[-n_val:]
Y_val = Y_train[-n_val:]
X_train = X_train[:-n_val]
Y_train = Y_train[:-n_val]

print(f"[GPU {gpu_id}] {test_sub}: train={{X_train.shape}}, val={{X_val.shape}}, test={{X_test.shape}}")

# Create model
in_ch, out_ch = {in_ch}, {out_ch}
device = torch.device("cuda:0")

model = NeuroGate(
    in_channels=in_ch, out_channels=out_ch, base=256,
    n_odors=1, emb_dim=128, cond_mode="cross_attn_gated",
    n_downsample=2, conv_type="modern", use_se=True,
    use_adaptive_scaling=True, activation="gelu",
    skip_type="add", sampling_rate=256,
).to(device)

cond_enc = SpectroTemporalEncoder(
    in_channels=in_ch, emb_dim=128,
).to(device)

optimizer = torch.optim.AdamW(
    list(model.parameters()) + list(cond_enc.parameters()),
    lr=1e-3, weight_decay=0.0
)

# Cosine schedule
from torch.optim.lr_scheduler import CosineAnnealingLR
scheduler = CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)

batch_size = 64
n_epochs = 60
best_val_loss = float("inf")
patience = 10
patience_counter = 0
ckpt_dir = tempfile.mkdtemp(prefix="p300_ckpt_")

for epoch in range(n_epochs):
    model.train()
    cond_enc.train()
    indices = np.random.permutation(len(X_train))
    total_loss, n_batches = 0, 0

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

    scheduler.step()
    train_loss = total_loss / n_batches

    # Validate
    model.eval()
    cond_enc.eval()
    val_preds = []
    with torch.no_grad():
        for start in range(0, len(X_val), batch_size):
            x = torch.from_numpy(X_val[start:start+batch_size]).float().to(device)
            y = torch.from_numpy(Y_val[start:start+batch_size]).float().to(device)
            x = per_channel_normalize(x)
            cond = cond_enc(x)
            pred = model(x, cond_emb=cond)
            y_norm = per_channel_normalize(y)
            val_loss = torch.nn.functional.l1_loss(pred, y_norm).item()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save({{
            "model": model.state_dict(),
            "cond": cond_enc.state_dict(),
        }}, os.path.join(ckpt_dir, "best.pt"))
    else:
        patience_counter += 1

    if epoch % 10 == 0:
        print(f"  Epoch {{epoch}}: train={{train_loss:.4f}}, val={{val_loss:.4f}}, best={{best_val_loss:.4f}}")

    if patience_counter >= patience:
        print(f"  Early stop at epoch {{epoch}}")
        break

# Restore best
ckpt = torch.load(os.path.join(ckpt_dir, "best.pt"), weights_only=False)
model.load_state_dict(ckpt["model"])
cond_enc.load_state_dict(ckpt["cond"])
model.eval()
cond_enc.eval()

# Evaluate on val and test
def evaluate(X, Y):
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            x = torch.from_numpy(X[start:start+batch_size]).float().to(device)
            x = per_channel_normalize(x)
            cond = cond_enc(x)
            pred = model(x, cond_emb=cond)
            preds.append(pred.cpu().numpy())
    pred_all = np.concatenate(preds)
    Y_norm = per_channel_normalize(torch.from_numpy(Y).float()).numpy()
    pf = pred_all.flatten().astype(np.float64)
    tf = Y_norm.flatten().astype(np.float64)
    pc, tc = pf - pf.mean(), tf - tf.mean()
    r = float(np.dot(pc, tc) / max(np.sqrt(np.dot(pc,pc))*np.sqrt(np.dot(tc,tc)), 1e-12))
    ss_res = np.sum((pf - tf)**2)
    ss_tot = np.sum(tc**2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {{"pearson_r": r, "r2": r2}}

val_metrics = evaluate(X_val, Y_val)
test_metrics = evaluate(X_test, Y_test)

print(f"[GPU {gpu_id}] {test_sub} DONE: val r={{val_metrics['pearson_r']:.4f}}, test r={{test_metrics['pearson_r']:.4f}}, test R2={{test_metrics['r2']:.4f}}")

# Save predictions — both val and test
def save_split(X, Y, preds_list, split_name):
    split_dir = Path("{OUTPUT_DIR}") / "{pathway_name}" / f"{test_sub}_{{split_name}}"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "source.npy", X)
    np.save(split_dir / "predicted.npy", np.concatenate(preds_list))
    np.save(split_dir / "target.npy", Y)
    np.save(split_dir / "labels.npy", np.zeros(len(X), dtype=np.int64))
    return split_dir

def gen_preds(X):
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            x = torch.from_numpy(X[start:start+batch_size]).float().to(device)
            x = per_channel_normalize(x)
            cond = cond_enc(x)
            pred = model(x, cond_emb=cond)
            preds.append(pred.cpu().numpy())
    return preds

test_dir = save_split(X_test, Y_test, gen_preds(X_test), "test")
val_dir = save_split(X_val, Y_val, gen_preds(X_val), "val")

meta = {{
    "subject": "{test_sub}", "pathway": "{pathway_name}",
    "source_region": "{src_name}", "target_region": "{tgt_name}",
    "in_channels": in_ch, "out_channels": out_ch,
    "sampling_rate": 256, "window": WINDOW, "stride": STRIDE,
    "val_metrics": val_metrics, "test_metrics": test_metrics,
    "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
}}
with open(test_dir / "metadata.json", "w") as f:
    json.dump({{**meta, "split": "test"}}, f, indent=2)
with open(val_dir / "metadata.json", "w") as f:
    json.dump({{**meta, "split": "val"}}, f, indent=2)

with open("{result_file}", "w") as f:
    json.dump({{"val": val_metrics, "test": test_metrics}}, f)
"""

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        proc = subprocess.Popen(
            ["python3", "-c", script],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        procs.append((test_sub, gpu_id, proc))
        print(f"  {test_sub} -> GPU {gpu_id} (pid {proc.pid})")

    # Wait for all
    for test_sub, gpu_id, proc in procs:
        stdout, _ = proc.communicate()
        if stdout:
            for line in stdout.decode().strip().split("\n"):
                print(f"    {line}")

    # Collect results
    print(f"\n  RESULTS ({pathway_name}):")
    print(f"  {'Subject':<12} {'Val r':>8} {'Val R²':>8} {'Test r':>8} {'Test R²':>8}")
    print(f"  {'-' * 50}")

    all_val_r, all_test_r, all_val_r2, all_test_r2 = [], [], [], []
    for test_sub, result_file in result_files:
        if not os.path.exists(result_file):
            print(f"  {test_sub}: FAILED")
            continue
        with open(result_file) as f:
            res = json.load(f)
        vr = res["val"]["pearson_r"]
        vr2 = res["val"]["r2"]
        tr = res["test"]["pearson_r"]
        tr2 = res["test"]["r2"]
        all_val_r.append(vr)
        all_test_r.append(tr)
        all_val_r2.append(vr2)
        all_test_r2.append(tr2)
        print(f"  {test_sub:<12} {vr:>8.4f} {vr2:>8.4f} {tr:>8.4f} {tr2:>8.4f}")
        os.unlink(result_file)

    if all_test_r:
        print(f"\n  SUMMARY:")
        print(f"    Val:  r={np.mean(all_val_r):.4f}±{np.std(all_val_r):.4f}, R²={np.mean(all_val_r2):.4f}±{np.std(all_val_r2):.4f}")
        print(f"    Test: r={np.mean(all_test_r):.4f}±{np.std(all_test_r):.4f}, R²={np.mean(all_test_r2):.4f}±{np.std(all_test_r2):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pathway", default="all", choices=list(PATHWAYS.keys()) + ["all"])
    parser.add_argument("--n-gpus", type=int, default=8)
    args = parser.parse_args()

    pathways = list(PATHWAYS.keys()) if args.pathway == "all" else [args.pathway]

    for pw in pathways:
        run_pathway(pw, args.n_gpus)


if __name__ == "__main__":
    main()
