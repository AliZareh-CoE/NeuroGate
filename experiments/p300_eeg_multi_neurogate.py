"""P300 EEG: NeuroGate multi-source (2→1) training.

Concatenates single-source predictions from 2 pathways, trains NeuroGate
to combine them. LOSO across 13 subjects, parallel on 8 GPUs.

Usage:
    python p300_eeg_multi_neurogate.py --target central
    python p300_eeg_multi_neurogate.py --target all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np

SYNTH = Path("/data/synthetic/P300_EEG")
OUTPUT = Path("/data/synthetic/P300_EEG_multi")
SUBJECTS = [f"sub-{i:03d}" for i in range(1, 14)]
REGIONS = ["frontal", "central", "parietal", "occipital", "temporal"]
CH = {"frontal": 17, "central": 16, "parietal": 19, "occipital": 8, "temporal": 4}


def run_combo(target: str, src1: str, src2: str, n_gpus: int = 8):
    """Train NeuroGate 2→1 for one combination."""
    pw1 = f"{src1}_to_{target}"
    pw2 = f"{src2}_to_{target}"
    combo = f"{src1}+{src2}_to_{target}"

    if not (SYNTH / pw1).exists() or not (SYNTH / pw2).exists():
        print(f"    Skipping {combo}: missing pathways")
        return

    out_ch = CH[target]
    in_ch = out_ch * 2  # both predictions have target channel count

    print(f"\n  {combo} ({in_ch}→{out_ch}ch):")

    procs = []
    result_files = []

    for i, test_sub in enumerate(SUBJECTS):
        gpu_id = i % n_gpus
        train_subs = [s for s in SUBJECTS if s != test_sub]
        result_file = tempfile.mktemp(suffix=".json", prefix=f"ng_{combo}_{test_sub}_")
        result_files.append((test_sub, result_file))

        train_subs_str = json.dumps(train_subs)

        script = f"""
import json, os, sys, numpy as np, torch, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_id}"
sys.path.insert(0, "/root/verb-workspace/Nature")
from pathlib import Path
from production.model import NeuroGate, SpectroTemporalEncoder
from production.train import per_channel_normalize

SYNTH = Path("{SYNTH}")

def load_multi(subs, pw1, pw2):
    X, Y = [], []
    for s in subs:
        d1, d2 = SYNTH / pw1 / s, SYNTH / pw2 / s
        if not d1.exists() or not d2.exists(): continue
        p1 = np.load(d1 / "predicted.npy")
        p2 = np.load(d2 / "predicted.npy")
        t = np.load(d1 / "target.npy")
        n = min(len(p1), len(p2))
        X.append(np.concatenate([p1[:n], p2[:n]], axis=1))
        Y.append(t[:n])
    return np.concatenate(X), np.concatenate(Y)

train_subs = {train_subs_str}
n_hp = max(1, round(len(train_subs) * 0.15))
hp_subs = train_subs[-n_hp:]
tr_subs = train_subs[:-n_hp]

X_train, Y_train = load_multi(tr_subs, "{pw1}", "{pw2}")
X_hp, Y_hp = load_multi(hp_subs, "{pw1}", "{pw2}")
X_test, Y_test = load_multi(["{test_sub}"], "{pw1}", "{pw2}")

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
print(f"[GPU {gpu_id}] {test_sub}: val r={{val_m['pearson_r']:.4f}}, test r={{test_m['pearson_r']:.4f}}, R2={{test_m['r2']:.4f}}")

# Save predictions
out_dir = Path("{OUTPUT}") / "{combo}" / "{test_sub}"
out_dir.mkdir(parents=True, exist_ok=True)
test_preds = []
with torch.no_grad():
    for s in range(0, len(X_test), batch_size):
        x = per_channel_normalize(torch.from_numpy(X_test[s:s+batch_size]).float().to(device))
        test_preds.append(model(x, cond_emb=cond_enc(x)).cpu().numpy())
np.save(out_dir / "source.npy", X_test)
np.save(out_dir / "predicted.npy", np.concatenate(test_preds))
np.save(out_dir / "target.npy", Y_test)
np.save(out_dir / "labels.npy", np.zeros(len(X_test), dtype=np.int64))
with open(out_dir / "metadata.json", "w") as f:
    json.dump({{"subject": "{test_sub}", "combo": "{combo}", "val": val_m, "test": test_m}}, f, indent=2)

with open("{result_file}", "w") as f:
    json.dump({{"val": val_m, "test": test_m}}, f)
"""
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        proc = subprocess.Popen(["python3", "-c", script], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        procs.append((test_sub, gpu_id, proc))

    # Wait
    for test_sub, gpu_id, proc in procs:
        stdout, _ = proc.communicate()
        if stdout:
            for line in stdout.decode().strip().split("\n"):
                if "DONE" in line or "test r=" in line or "GPU" in line:
                    print(f"    {line}")

    # Collect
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="all", choices=REGIONS + ["all"])
    parser.add_argument("--n-gpus", type=int, default=8)
    args = parser.parse_args()

    targets = REGIONS if args.target == "all" else [args.target]

    for target in targets:
        sources = [r for r in REGIONS if r != target]
        print(f"\n{'=' * 70}")
        print(f"Target: {target} ({CH[target]}ch)")
        print(f"{'=' * 70}")

        for s1, s2 in combinations(sources, 2):
            run_combo(target, s1, s2, args.n_gpus)


if __name__ == "__main__":
    main()
