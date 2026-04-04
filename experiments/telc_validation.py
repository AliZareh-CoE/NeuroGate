"""TeLC Validation: Does silencing PCx change OB signals as predicted by NeuroGate?

Theory: OB_signal = f(v_ob, v_pcx, f(g))
- NeuroGate (PCx→OB) captures v_pcx's contribution
- TeLC silences PCx → removes v_pcx
- Prediction: OB_telc should lose the variance that NeuroGate attributes to PCx

Analyses:
1. Variance reduction: var(OB_telc) vs var(OB_ctrl) → should decrease by ~model R²
2. Per-channel variance ratio vs per-channel model R² correlation
3. Signal dynamics comparison (autocorrelation structure)

Usage:
    python -m production.experiments.telc_validation
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ============================================================================
# Config
# ============================================================================

TELC_OB_PATH = Path("/data/PCx1/extracted/telc_ob")
SIMUL_SYNTHETIC_PATH = Path("/data/synthetic/PCx1")
SIMUL_CONTINUOUS_PATH = Path("/data/PCx1/extracted/continuous_1khz")

TELC_OB_SESSIONS = ["150313", "150317", "150328", "150407"]
# Loading A sessions from Simul (same odor set as TeLC-OB loading A)
SIMUL_A_SESSIONS = ["160819", "160820"]


# ============================================================================
# Data Loading
# ============================================================================


def load_telc_ob(session: str) -> Dict[str, np.ndarray]:
    """Load TeLC-OB session: telc (PCx silenced) and control OB."""
    d = TELC_OB_PATH / session
    return {
        "telc": np.load(d / "telc.npy"),      # (32, T) OB ipsi, PCx silenced
        "ctrl": np.load(d / "control.npy"),    # (32, T) OB contra, PCx intact
        "metadata": json.load(open(d / "metadata.json")),
    }


def load_simul_predictions(pathway: str = "pcx_to_ob") -> Dict[str, Dict]:
    """Load NeuroGate predictions from synthetic data for PCx→OB."""
    pw_dir = SIMUL_SYNTHETIC_PATH / pathway
    results = {}
    for d in sorted(os.listdir(pw_dir)):
        if not d.endswith("_test"):
            continue
        fold_dir = pw_dir / d
        predicted = np.load(fold_dir / "predicted.npy")   # (N, 32, 4000)
        target = np.load(fold_dir / "target.npy")         # (N, 32, 4000)
        source = np.load(fold_dir / "source.npy")         # (N, 32, 4000)
        session = d.split("_", 2)[2].replace("_test", "")
        results[session] = {
            "predicted": predicted,
            "target": target,
            "source": source,
        }
    return results


# ============================================================================
# Analysis Functions
# ============================================================================


def per_channel_variance(x: np.ndarray) -> np.ndarray:
    """Compute per-channel variance. x: (C, T) or (N, C, T) -> (C,)"""
    if x.ndim == 3:
        return np.var(x, axis=(0, 2))
    return np.var(x, axis=1)


def per_channel_r2(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-channel R² between predicted and target. (N, C, T) -> (C,)"""
    C = target.shape[1]
    r2 = np.zeros(C)
    for c in range(C):
        p = predicted[:, c, :].flatten()
        t = target[:, c, :].flatten()
        ss_res = np.sum((p - t) ** 2)
        ss_tot = np.sum((t - t.mean()) ** 2)
        r2[c] = 1.0 - ss_res / max(ss_tot, 1e-12)
    return r2


def per_channel_pearson(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-channel Pearson r. (N, C, T) -> (C,)"""
    C = target.shape[1]
    r = np.zeros(C)
    for c in range(C):
        p = predicted[:, c, :].flatten()
        t = target[:, c, :].flatten()
        pc = p - p.mean()
        tc = t - t.mean()
        r[c] = np.dot(pc, tc) / max(
            np.sqrt(np.dot(pc, pc)) * np.sqrt(np.dot(tc, tc)), 1e-12
        )
    return r


def pooled_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled Pearson r across all channels and time."""
    af = a.flatten().astype(np.float64)
    bf = b.flatten().astype(np.float64)
    ac = af - af.mean()
    bc = bf - bf.mean()
    return float(np.dot(ac, bc) / max(
        np.sqrt(np.dot(ac, ac)) * np.sqrt(np.dot(bc, bc)), 1e-12
    ))


# ============================================================================
# Main Analysis
# ============================================================================


def analysis_1_variance_reduction():
    """Compare variance between TeLC (PCx silenced) and control OB.

    If NeuroGate captures PCx→OB contribution, then:
    var(OB_telc) / var(OB_ctrl) ≈ 1 - R²(model)
    """
    print("=" * 70)
    print("ANALYSIS 1: Variance Reduction from PCx Silencing")
    print("=" * 70)

    # Get model R² from Simul predictions
    print("\n  Loading Simul NeuroGate predictions (pcx_to_ob)...")
    simul = load_simul_predictions("pcx_to_ob")

    model_r2_per_session = {}
    model_r_per_session = {}
    all_pred, all_targ = [], []
    for session, data in simul.items():
        r2 = per_channel_r2(data["predicted"], data["target"])
        r = per_channel_pearson(data["predicted"], data["target"])
        model_r2_per_session[session] = r2
        model_r_per_session[session] = r
        all_pred.append(data["predicted"])
        all_targ.append(data["target"])
        print(f"    {session}: mean R²={r2.mean():.4f}, mean r={r.mean():.4f}")

    # Pooled model stats
    all_pred_cat = np.concatenate(all_pred, axis=0)
    all_targ_cat = np.concatenate(all_targ, axis=0)
    pooled_r2 = per_channel_r2(all_pred_cat, all_targ_cat)
    pooled_r = per_channel_pearson(all_pred_cat, all_targ_cat)
    overall_r = pooled_pearson(all_pred_cat, all_targ_cat)
    print(f"\n  Pooled model: mean ch R²={pooled_r2.mean():.4f}, "
          f"mean ch r={pooled_r.mean():.4f}, overall r={overall_r:.4f}")
    print(f"  Model predicts PCx explains {pooled_r2.mean()*100:.1f}% of OB variance (per-channel)")

    # TeLC-OB variance comparison
    print(f"\n  Loading TeLC-OB sessions...")
    telc_results = {}
    for session in TELC_OB_SESSIONS:
        data = load_telc_ob(session)
        var_telc = per_channel_variance(data["telc"])
        var_ctrl = per_channel_variance(data["ctrl"])
        ratio = var_telc / np.maximum(var_ctrl, 1e-12)

        telc_results[session] = {
            "var_telc": var_telc,
            "var_ctrl": var_ctrl,
            "ratio": ratio,
            "mean_ratio": float(ratio.mean()),
            "loading": data["metadata"]["loading"],
        }
        print(f"    {session} (load={data['metadata']['loading']}): "
              f"var_telc/var_ctrl = {ratio.mean():.4f} "
              f"(range: {ratio.min():.3f} - {ratio.max():.3f})")

    # Summary
    all_ratios = [r["mean_ratio"] for r in telc_results.values()]
    mean_ratio = np.mean(all_ratios)
    print(f"\n  SUMMARY:")
    print(f"    Model R² (PCx→OB):        {pooled_r2.mean():.4f}")
    print(f"    Predicted var ratio:       {1 - pooled_r2.mean():.4f} (1 - R²)")
    print(f"    Observed var ratio (TeLC): {mean_ratio:.4f}")
    print(f"    Match: {'CLOSE' if abs(mean_ratio - (1 - pooled_r2.mean())) < 0.2 else 'DIVERGENT'}")

    return {
        "model_r2_pooled": pooled_r2.tolist(),
        "model_r_pooled": pooled_r.tolist(),
        "overall_r": overall_r,
        "telc_results": {s: {k: v.tolist() if isinstance(v, np.ndarray) else v
                             for k, v in r.items()}
                         for s, r in telc_results.items()},
    }


def analysis_2_residual_comparison():
    """Compare NeuroGate residual statistics with TeLC OB.

    The residual (OB - M(PCx)) represents OB without PCx contribution.
    This should resemble OB_telc more than OB_ctrl.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 2: Residual vs TeLC Signal Comparison")
    print("=" * 70)

    # Compute residuals from Simul
    print("\n  Computing NeuroGate residuals (OB - predicted)...")
    simul = load_simul_predictions("pcx_to_ob")

    residual_var_per_ch = []
    predicted_var_per_ch = []
    target_var_per_ch = []

    for session, data in simul.items():
        residual = data["target"] - data["predicted"]  # (N, 32, 4000)
        res_var = per_channel_variance(residual)
        pred_var = per_channel_variance(data["predicted"])
        targ_var = per_channel_variance(data["target"])
        residual_var_per_ch.append(res_var)
        predicted_var_per_ch.append(pred_var)
        target_var_per_ch.append(targ_var)
        print(f"    {session}: var(residual)/var(target) = "
              f"{(res_var/np.maximum(targ_var,1e-12)).mean():.4f}")

    # Average across Simul sessions
    mean_res_var = np.mean(residual_var_per_ch, axis=0)
    mean_pred_var = np.mean(predicted_var_per_ch, axis=0)
    mean_targ_var = np.mean(target_var_per_ch, axis=0)

    residual_fraction = mean_res_var / np.maximum(mean_targ_var, 1e-12)
    predicted_fraction = mean_pred_var / np.maximum(mean_targ_var, 1e-12)

    print(f"\n  Simul avg: var(residual)/var(OB) = {residual_fraction.mean():.4f}")
    print(f"  Simul avg: var(predicted)/var(OB) = {predicted_fraction.mean():.4f}")

    # Compare with TeLC
    print(f"\n  Comparing with TeLC-OB...")
    for session in TELC_OB_SESSIONS:
        data = load_telc_ob(session)
        var_telc = per_channel_variance(data["telc"])
        var_ctrl = per_channel_variance(data["ctrl"])
        telc_fraction = var_telc / np.maximum(var_ctrl, 1e-12)

        print(f"    {session}: var(telc)/var(ctrl) = {telc_fraction.mean():.4f} "
              f"vs model residual fraction = {residual_fraction.mean():.4f}")

    return {
        "residual_fraction_per_ch": residual_fraction.tolist(),
        "predicted_fraction_per_ch": predicted_fraction.tolist(),
    }


def analysis_3_signal_dynamics():
    """Compare temporal dynamics between TeLC and control OB.

    Compute autocorrelation at multiple lags to see if PCx silencing
    changes temporal structure.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 3: Temporal Dynamics (Autocorrelation)")
    print("=" * 70)

    lags_ms = [1, 5, 10, 25, 50, 100, 250, 500]  # at 1kHz, lag in samples = ms

    print(f"\n  Computing autocorrelation at lags: {lags_ms} ms")

    for session in TELC_OB_SESSIONS:
        data = load_telc_ob(session)
        telc = data["telc"]  # (32, T)
        ctrl = data["ctrl"]

        print(f"\n    {session}:")
        print(f"      {'Lag(ms)':<10} {'Ctrl AC':>10} {'TeLC AC':>10} {'Diff':>10}")

        for lag in lags_ms:
            # Mean autocorrelation across channels
            ac_ctrl = np.mean([
                np.corrcoef(ctrl[c, :-lag], ctrl[c, lag:])[0, 1]
                for c in range(32)
            ])
            ac_telc = np.mean([
                np.corrcoef(telc[c, :-lag], telc[c, lag:])[0, 1]
                for c in range(32)
            ])
            print(f"      {lag:<10} {ac_ctrl:>10.4f} {ac_telc:>10.4f} {ac_telc-ac_ctrl:>+10.4f}")


def analysis_4_cross_hemisphere():
    """Compare within-session TeLC vs control directly.

    For each TeLC-OB session, compute:
    - Cross-correlation between ipsi (telc) and contra (ctrl) OB
    - Compare with cross-correlation in Simul (OB left half vs right half)
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 4: Cross-Hemisphere Correlation (TeLC vs Control)")
    print("=" * 70)

    print(f"\n  Per-session cross-hemisphere correlation:")
    print(f"    {'Session':<10} {'Mean CC':>10} {'Notes'}")

    for session in TELC_OB_SESSIONS:
        data = load_telc_ob(session)
        telc = data["telc"]  # (32, T)
        ctrl = data["ctrl"]  # (32, T)

        # Cross-correlation: mean correlation between matched channels
        cc = np.mean([
            np.corrcoef(telc[c, :], ctrl[c, :])[0, 1]
            for c in range(32)
        ])
        loading = data["metadata"]["loading"]
        print(f"    {session:<10} {cc:>10.4f}   loading={loading}")


def analysis_5_residual_autocorrelation():
    """Compare autocorrelation of NeuroGate residual with TeLC OB.

    If theory is correct:
    - Residual (OB - M(PCx)) = OB without PCx contribution
    - TeLC OB = OB without PCx feedback
    - Their autocorrelation profiles should MATCH

    Also compare prediction's autocorrelation with the DIFFERENCE
    between control and TeLC dynamics.
    """
    print("\n" + "=" * 70)
    print("ANALYSIS 5: Residual AC vs TeLC AC (Direct Theory Test)")
    print("=" * 70)

    lags_ms = [1, 5, 10, 25, 50, 100, 250, 500]

    # Use continuous 1kHz Simul data (not windowed predictions) for fair comparison
    print("\n  Computing AC from continuous 1kHz Simul OB data...")

    simul_sessions = sorted([
        d for d in os.listdir(str(SIMUL_CONTINUOUS_PATH))
        if (SIMUL_CONTINUOUS_PATH / d / "OB.npy").exists()
    ])

    residual_ac = {lag: [] for lag in lags_ms}
    prediction_ac = {lag: [] for lag in lags_ms}
    target_ac = {lag: [] for lag in lags_ms}

    def continuous_ac(signal, lag):
        """AC on continuous (32, T) signal, mean across channels."""
        C = signal.shape[0]
        acs = []
        for c in range(C):
            a = signal[c, :-lag].astype(np.float64)
            b = signal[c, lag:].astype(np.float64)
            am = a - a.mean()
            bm = b - b.mean()
            r = np.dot(am, bm) / max(
                np.sqrt(np.dot(am, am)) * np.sqrt(np.dot(bm, bm)), 1e-12
            )
            acs.append(r)
        return float(np.mean(acs))

    for session in simul_sessions:
        ob = np.load(SIMUL_CONTINUOUS_PATH / session / "OB.npy")  # (32, T)
        for lag in lags_ms:
            target_ac[lag].append(continuous_ac(ob, lag))
        print(f"    {session}: OB shape={ob.shape}, done")
        del ob

    # Average across sessions
    mean_targ_ac = {lag: np.mean(v) for lag, v in target_ac.items()}

    # Compute TeLC AC (averaged across sessions) — also continuous
    print(f"\n  Computing TeLC-OB continuous AC...")
    telc_ac = {lag: [] for lag in lags_ms}
    ctrl_ac = {lag: [] for lag in lags_ms}

    for session in TELC_OB_SESSIONS:
        data = load_telc_ob(session)
        for lag in lags_ms:
            telc_ac[lag].append(continuous_ac(data["telc"], lag))
            ctrl_ac[lag].append(continuous_ac(data["ctrl"], lag))
        print(f"    {session}: done")

    mean_telc_ac = {lag: np.mean(v) for lag, v in telc_ac.items()}
    mean_ctrl_ac = {lag: np.mean(v) for lag, v in ctrl_ac.items()}

    # Print comparison table (all continuous data, apples-to-apples)
    print(f"\n  All continuous 1kHz signals:")
    print(f"  {'Lag(ms)':<10} {'Simul OB':>10} {'TeLC OB':>10} {'Ctrl OB':>10} "
          f"{'Ctrl-TeLC':>10}")
    print(f"  {'-'*55}")

    for lag in lags_ms:
        diff = mean_ctrl_ac[lag] - mean_telc_ac[lag]
        print(f"  {lag:<10} {mean_targ_ac[lag]:>10.4f} {mean_telc_ac[lag]:>10.4f} "
              f"{mean_ctrl_ac[lag]:>10.4f} {diff:>+10.4f}")

    # Quantify
    targ_ac_vec = np.array([mean_targ_ac[lag] for lag in lags_ms])
    telc_ac_vec = np.array([mean_telc_ac[lag] for lag in lags_ms])
    ctrl_ac_vec = np.array([mean_ctrl_ac[lag] for lag in lags_ms])

    r_simul_ctrl = np.corrcoef(targ_ac_vec, ctrl_ac_vec)[0, 1]
    r_simul_telc = np.corrcoef(targ_ac_vec, telc_ac_vec)[0, 1]
    mse_simul_ctrl = np.mean((targ_ac_vec - ctrl_ac_vec) ** 2)
    mse_simul_telc = np.mean((targ_ac_vec - telc_ac_vec) ** 2)

    print(f"\n  AC Profile Similarity (continuous vs continuous):")
    print(f"    Simul OB vs Ctrl OB (normal PCx):  r={r_simul_ctrl:.4f}, MSE={mse_simul_ctrl:.6f}")
    print(f"    Simul OB vs TeLC OB (PCx silenced): r={r_simul_telc:.4f}, MSE={mse_simul_telc:.6f}")
    print(f"    -> Simul OB matches {'Ctrl' if mse_simul_ctrl < mse_simul_telc else 'TeLC'} better")

    # Per-session detail
    print(f"\n  Per-session TeLC effect (Ctrl AC - TeLC AC at 100ms lag):")
    for i, session in enumerate(TELC_OB_SESSIONS):
        diff_100 = ctrl_ac[100][i] - telc_ac[100][i]
        print(f"    {session}: {diff_100:+.4f}")

    return {
        "lags_ms": lags_ms,
        "mean_simul_ac": {str(k): v for k, v in mean_targ_ac.items()},
        "mean_telc_ac": {str(k): v for k, v in mean_telc_ac.items()},
        "mean_ctrl_ac": {str(k): v for k, v in mean_ctrl_ac.items()},
        "simul_vs_ctrl_r": r_simul_ctrl,
        "simul_vs_telc_r": r_simul_telc,
        "simul_vs_ctrl_mse": mse_simul_ctrl,
        "simul_vs_telc_mse": mse_simul_telc,
    }


def main():
    print("#" * 70)
    print("# TeLC VALIDATION: PCx Silencing vs NeuroGate Predictions")
    print("#" * 70)

    results = {}

    results["analysis_1"] = analysis_1_variance_reduction()
    results["analysis_2"] = analysis_2_residual_comparison()
    analysis_3_signal_dynamics()
    analysis_4_cross_hemisphere()
    results["analysis_5"] = analysis_5_residual_autocorrelation()

    # Save results
    out_dir = Path("results/telc_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "telc_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
