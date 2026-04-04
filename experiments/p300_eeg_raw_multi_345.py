"""P300 EEG: NeuroGate 3→1 and 4→1 raw multi-source.

Usage:
    python p300_eeg_raw_multi_345.py
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np

DATA_DIR = Path("/data/P300_EEG/extracted/continuous")
OUTPUT = Path("/data/synthetic/P300_EEG_raw_multi")
SUBJECTS = [f"sub-{i:03d}" for i in range(1, 14)]
REGIONS = ["frontal", "central", "parietal", "occipital", "temporal"]
CH = {"frontal": 17, "central": 16, "parietal": 19, "occipital": 8, "temporal": 4}
WINDOW = 1024
STRIDE = 512


def run_combo(combo_name: str, src_regions: list, target: str, n_gpus: int = 8):
    in_ch = sum(CH[r] for r in src_regions)
    out_ch = CH[target]

    # Skip if already done
    combo_dir = OUTPUT / combo_name
    if combo_dir.exists():
        nsubs = len([d for d in combo_dir.iterdir() if d.name.startswith("sub-")])
        if nsubs >= 13:
            print(f"  {combo_name}: already done (13/13)")
            return

    print(f"\n  {combo_name} ({in_ch}→{out_ch}ch):")

    src_list_str = json.dumps(src_regions)
    procs = []
    result_files = []

    for i, test_sub in enumerate(SUBJECTS):
        gpu_id = i % n_gpus
        train_subs = [s for s in SUBJECTS if s != test_sub]
        result_file = tempfile.mktemp(suffix=".json", prefix=f"raw_{combo_name}_{test_sub}_")
        result_files.append((test_sub, result_file))

        train_subs_str = json.dumps(train_subs)

        script = f"""
import json, os, sys, numpy as np, torch, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
sys.path.insert(0, "/root/verb-workspace/Nature")
from pathlib import Path
from production.model import NeuroGate, SpectroTemporalEncoder
from production.train import per_channel_normalize

DATA = Path("{DATA_DIR}")
WINDOW, STRIDE = {WINDOW}, {STRIDE}
src_regions = {src_list_str}

def load_sub(sub):
    parts = [np.load(DATA / sub / f"{{r}}.npy") for r in src_regions]
    src = np.concatenate(parts, axis=0)
    tgt = np.load(DATA / sub / "{target}.npy")
    T = min(src.shape[1], tgt.shape[1])
    starts = list(range(0, T - WINDOW + 1, STRIDE))
    X = np.zeros((len(starts), src.shape[0], WINDOW), dtype=np.float32)
    Y = np.zeros((len(starts), tgt.shape[0], WINDOW), dtype=np.float32)
    for i, s in enumerate(starts):
        X[i] = src[:, s:s+WINDOW]
        Y[i] = tgt[:, s:s+WINDOW]
    return X, Y

train_subs = {train_subs_str}
all_X, all_Y = [], []
for s in train_subs:
    x, y = load_sub(s)
    all_X.append(x); all_Y.append(y)
X_all = np.concatenate(all_X)
Y_all = np.concatenate(all_Y)

n_hp = max(1, int(len(X_all) * 0.15))
X_hp, Y_hp = X_all[-n_hp:], Y_all[-n_hp:]
X_train, Y_train = X_all[:-n_hp], Y_all[:-n_hp]
X_test, Y_test = load_sub("{test_sub}")

in_ch, out_ch = {in_ch}, {out_ch}
device = torch.device("cuda:0")

model = NeuroGate(
    in_channels=in_ch, out_channels=out_ch, base=256,
    n_odors=1, emb_dim=128, cond_mode="cross_attn_gated",
    n_downsample=2, conv_type="modern", use_se=True,
    use_adaptive_scaling=True, activation="gelu",
    skip_type="add", sampling_rate=256,
).to(device)
cond_enc = SpectroTemporalEncoder(in_channels=in_ch, emb_dim=128).to(device)

optimizer = torch.optim.AdamW(list(model.parameters()) + list(cond_enc.parameters()), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)

batch_size = 64
best_loss = float("inf")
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

    model.eval(); cond_enc.eval()
    with torch.no_grad():
        xv = per_channel_normalize(torch.from_numpy(X_hp[:batch_size]).float().to(device))
        yv = per_channel_normalize(torch.from_numpy(Y_hp[:batch_size]).float().to(device))
        val_loss = torch.nn.functional.l1_loss(model(xv, cond_emb=cond_enc(xv)), yv).item()

    if val_loss < best_loss:
        best_loss = val_loss; patience_counter = 0
        torch.save({{"model": model.state_dict(), "cond": cond_enc.state_dict()}}, ckpt_dir + "/best.pt")
    else:
        patience_counter += 1
    if patience_counter >= 10: break

ckpt = torch.load(ckpt_dir + "/best.pt", weights_only=False)
model.load_state_dict(ckpt["model"]); cond_enc.load_state_dict(ckpt["cond"])
model.eval(); cond_enc.eval()

def evaluate(X, Y):
    preds = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            x = per_channel_normalize(torch.from_numpy(X[s:s+batch_size]).float().to(device))
            preds.append(model(x, cond_emb=cond_enc(x)).cpu().numpy())
    pred_all = np.concatenate(preds)
    Y_n = per_channel_normalize(torch.from_numpy(Y).float()).numpy()
    pf, tf = pred_all.flatten().astype(np.float64), Y_n.flatten().astype(np.float64)
    pc, tc = pf - pf.mean(), tf - tf.mean()
    r = float(np.dot(pc, tc) / max(np.sqrt(np.dot(pc,pc))*np.sqrt(np.dot(tc,tc)), 1e-12))
    r2 = float(1.0 - np.sum((pf-tf)**2) / max(np.sum(tc**2), 1e-12))
    return {{"pearson_r": r, "r2": r2}}

val_m = evaluate(X_hp, Y_hp)
test_m = evaluate(X_test, Y_test)
print(f"[GPU {gpu_id}] {test_sub}: test r={{test_m['pearson_r']:.4f}}, R2={{test_m['r2']:.4f}}")

def gen_preds(X):
    preds = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            x = per_channel_normalize(torch.from_numpy(X[s:s+batch_size]).float().to(device))
            preds.append(model(x, cond_emb=cond_enc(x)).cpu().numpy())
    return preds

def save_split(X, Y, preds_list, split_name):
    split_dir = Path("{OUTPUT}") / "{combo_name}" / f"{test_sub}_{{split_name}}"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "source.npy", X)
    np.save(split_dir / "predicted.npy", np.concatenate(preds_list))
    np.save(split_dir / "target.npy", Y)
    np.save(split_dir / "labels.npy", np.zeros(len(X), dtype=np.int64))
    return split_dir

test_dir = save_split(X_test, Y_test, gen_preds(X_test), "test")
val_dir = save_split(X_hp, Y_hp, gen_preds(X_hp), "val")

meta = {{"subject": "{test_sub}", "combo": "{combo_name}",
         "source_regions": src_regions, "target_region": "{target}",
         "in_channels": in_ch, "out_channels": out_ch,
         "n_sources": len(src_regions),
         "val": val_m, "test": test_m}}
with open(test_dir / "metadata.json", "w") as f:
    json.dump({{**meta, "split": "test"}}, f, indent=2)
with open(val_dir / "metadata.json", "w") as f:
    json.dump({{**meta, "split": "val"}}, f, indent=2)

with open("{result_file}", "w") as f:
    json.dump({{"val": val_m, "test": test_m}}, f)
"""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        proc = subprocess.Popen(["python3", "-c", script], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        procs.append((test_sub, gpu_id, proc))

    for test_sub, gpu_id, proc in procs:
        stdout, _ = proc.communicate()
        if stdout:
            for line in stdout.decode().strip().split("\n"):
                if "GPU" in line:
                    print(f"    {line}")

    all_r, all_r2 = [], []
    for test_sub, rf in result_files:
        if os.path.exists(rf):
            with open(rf) as f:
                res = json.load(f)
            all_r.append(res["test"]["pearson_r"])
            all_r2.append(res["test"]["r2"])
            os.unlink(rf)

    if all_r:
        print(f"    SUMMARY: test r={np.mean(all_r):.4f}±{np.std(all_r):.4f}, "
              f"R²={np.mean(all_r2):.4f}±{np.std(all_r2):.4f}")


def main():
    n_gpus = 8

    for target in REGIONS:
        sources = [r for r in REGIONS if r != target]
        print(f"\n{'=' * 70}")
        print(f"Target: {target} ({CH[target]}ch)")
        print(f"{'=' * 70}")

        # 3→1
        for combo in combinations(sources, 3):
            name = "+".join(combo) + f"_to_{target}"
            run_combo(name, list(combo), target, n_gpus)

        # 4→1
        name = "+".join(sources) + f"_to_{target}"
        run_combo(name, sources, target, n_gpus)


if __name__ == "__main__":
    main()
