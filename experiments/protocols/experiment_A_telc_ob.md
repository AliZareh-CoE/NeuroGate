# Protocol: Experiment A — TeLC-OB Prediction Dynamics

## Abstract
This protocol tests whether a NeuroGate model trained on normal OB↔PCx recordings produces different predictions when applied to OB signals from mice with unilateral PCx silencing (TeLC) versus contralateral control OB. No new model training is performed; inference only.

## Materials

### Biological Samples
- CRCNS pcx-1 dataset, TeLC-OB condition (Bolding & Franks 2018)
- 4 recording sessions (150313, 150317, 150328, 150407)
- Each session: ipsilateral OB (bank1, PCx silenced) and contralateral OB (bank2, control)
- Odor loading: A (sessions 150313, 150317, 150328), D (session 150407)

### Software
- NeuroGate pretrained checkpoint: `pcx1_fwd/fold_0_160819_seed0`
- Code: `telc_extractor.py`, `telc_generate_synthetic.py`, `telc_validation.py`

## Procedure

### Step 1: Data Extraction
1.1. For each of the 4 sessions, load both bank1 (.dat.gz) and bank2 (.dat.gz).
1.2. Decompress and interpret as int16, reshape to (32, N) at 30kHz.
1.3. Apply anti-aliasing lowpass filter: 4th-order Butterworth at 500 Hz, `sosfiltfilt`.
1.4. Downsample: `resample_poly(data, up=1, down=30)` → 1kHz.
1.5. Do NOT z-score. Save as `telc.npy` and `control.npy` (float32).
1.6. Load respiration and trial timing from `.resp` and `.efd` files.
1.7. Run: `python telc_extractor.py --dataset telc-ob --force`

### Step 2: Windowed Inference
2.1. Window each continuous signal into 4,000-sample segments (4s at 1kHz), stride 2,000 (50% overlap).
2.2. Load pretrained OB→PCx model (3 seeds available).
2.3. For each window: apply `per_channel_normalize` (z-score per channel), run through SpectroTemporalEncoder and NeuroGate, obtain predicted PCx signal.
2.4. Run on BOTH telc.npy and control.npy for each session.
2.5. Save per session: source.npy, predicted.npy, labels.npy, metadata.json.
2.6. Also run the reverse model (PCx→OB) on the same OB inputs for comparison.
2.7. Run: `python -m production.experiments.telc_generate_synthetic`

### Step 3: Compute Statistics
3.1. For each session and condition (telc vs ctrl), compute:
   - Variance of predictions: `np.var(predicted)`
   - Autocorrelation at lags [1, 5, 10, 25, 50, 100, 250, 500] ms
   - Per-channel AC: `corrcoef(signal[c, :-lag], signal[c, lag:])`, averaged across channels
3.2. Compute same statistics on source signals (OB input).
3.3. Run: `python -m production.experiments.telc_validation`

### Step 4: Compare Conditions
4.1. For each lag, compute TeLC AC - Ctrl AC (the autocorrelation difference).
4.2. Positive values mean TeLC OB has HIGHER autocorrelation = smoother/slower dynamics (PCx feedback absent → fewer fast fluctuations).
4.3. Report per-session and mean across sessions.

## Expected Results
- Predictions from TeLC OB have higher autocorrelation (smoother) than from control OB.
- Mean AC difference at 100ms: +0.16 (range: +0.01 to +0.31 across sessions).
- Session 150328 shows strongest effect (+0.31), session 150407 (loading D) shows weakest (+0.02).
- Source signal AC difference is also positive (+0.05 to +0.25), confirming the input itself differs.

## Troubleshooting
- If predictions have unit variance (std≈1.0): preprocessing was incorrect (z-scored before downsampling). Re-extract with correct pipeline.
- If AC differences are near zero: verify the bank assignment (bank1=TeLC, bank2=control from ExperimentCatalog).
- Session 150407 uses odor loading D (different odors) which may show weaker effects.
