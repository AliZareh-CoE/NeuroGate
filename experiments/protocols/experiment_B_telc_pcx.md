# Protocol: Experiment B — TeLC-PCX Prediction Dynamics

## Abstract
This protocol tests whether a NeuroGate PCx→OB model produces different predictions when applied to TeLC-silenced PCx versus contralateral control PCx. Complements Experiment A by examining the source region directly.

## Materials

### Biological Samples
- CRCNS pcx-1 dataset, TeLC-PCX condition
- 8 recording sessions (150220, 150221, 150223, 150312, 150327, 150403, 150406, 150812)
- bank1 = TeLC-infected PCx, bank2 = contralateral control PCx
- 6 sessions have both banks; 2 sessions (150220, 150223) have TeLC bank only

### Software
- Pretrained PCx→OB checkpoint: `pcx1_rev/fold_0_160819_seed0`
- Code: `telc_extractor.py`, `telc_generate_synthetic.py`

## Procedure

### Step 1: Data Extraction
1.1. Same preprocessing as Experiment A (lowpass 500Hz + resample_poly to 1kHz, no z-score).
1.2. Run: `python telc_extractor.py --dataset telc-pcx --force`

### Step 2: Windowed Inference
2.1. Window into 4,000-sample segments, stride 2,000.
2.2. Load pretrained PCx→OB model.
2.3. Run inference on both TeLC PCx and control PCx.
2.4. Save predictions.
2.5. Run: `python -m production.experiments.telc_generate_synthetic`

### Step 3: Compute and Compare Statistics
3.1. Same AC and variance metrics as Experiment A.
3.2. Compare TeLC PCx predictions vs control PCx predictions.

## Expected Results
- Mixed effects: AC difference at 100ms ranges from -0.09 to +0.21 across sessions.
- Less consistent than Experiment A.
- Interpretation: TeLC disrupts PCx recurrent circuits in complex ways — some aspects of PCx activity become simpler, others become more disorganized.

## Troubleshooting
- Sessions 150220 and 150223 lack control bank — report TeLC only, no within-session comparison.
- If results are inconsistent across sessions: this is expected. PCx silencing affects PCx's own dynamics differently depending on the specific circuit disruption.
