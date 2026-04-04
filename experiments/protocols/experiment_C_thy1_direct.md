# Protocol: Experiment C — THY1-TeLC Direct Cross-Strain Inference

## Abstract
This protocol applies the Simul-trained NeuroGate model (wildtype mice) directly to THY1-TeLC recordings (Thy1-Cre transgenic mice) without fine-tuning. Both OB and PCx are recorded simultaneously, enabling computation of Pearson r between predictions and ground truth. Tests cross-strain generalization.

## Materials

### Biological Samples
- CRCNS pcx-1 dataset, THY1-TeLC condition
- Mouse line: Thy1-Cre (transgenic, different from Simul wildtype)
- 23 recordings total:
  - 8 Control (C): intact OB↔PCx, both recorded
  - 15 TeLC (T): PCx output silenced, both recorded
- Each recording: ~6-12 minutes, both OB (32ch) and PCx (32ch)

### Software
- Pretrained checkpoints: `pcx1_fwd` (OB→PCx) and `pcx1_rev` (PCx→OB)
- Code: `telc_full_analysis.py`

## Procedure

### Step 1: Data Extraction
1.1. THY1-TeLC raw data is in `.dat` format (uncompressed, inside `.tar.gz` archives per date).
1.2. For each date, extract the tar.gz if not already done.
1.3. Parse ExperimentCatalog_THY1-TeLC.txt to determine bank→region mapping (B=OB, P=PCx) and condition (C/T) for each recording.
1.4. Load each bank's .dat file: interpret as int16, reshape to (32, N) at 30kHz.
1.5. Apply lowpass 500Hz + resample_poly to 1kHz. No z-score.
1.6. Truncate OB and PCx to same length (min of both).
1.7. Save OB.npy and PCx.npy per recording.
1.8. Run: `python -m production.experiments.telc_full_analysis` (extraction section)

### Step 2: Windowed Inference
2.1. Window both OB and PCx into 4,000-sample segments, stride 2,000.
2.2. For OB→PCx: source=OB windows, target=PCx windows.
2.3. For PCx→OB: source=PCx windows, target=OB windows.
2.4. Load pretrained model (seed0), run inference.
2.5. Save source.npy, predicted.npy, target.npy, labels.npy, metadata.json per recording.

### Step 3: Evaluation
3.1. Compute Pearson r between predicted and target (pooled across channels and time).
3.2. Note: R² is NOT meaningful in this experiment due to scale mismatch.
   - Model outputs z-scored predictions (trained with per_channel_normalize).
   - Targets are in raw scale (no z-scoring at preprocessing).
   - To fix: z-score targets at evaluation time. This was done in Experiment D.
3.3. Report Pearson r per recording, grouped by condition (Control vs TeLC).

### Step 4: Compare Conditions
4.1. Compute mean r for Control vs TeLC recordings.
4.2. Test: does r differ between conditions?

## Expected Results

| Direction | Control r (8 rec) | TeLC r (15 rec) |
|-----------|-------------------|-----------------|
| OB→PCx    | 0.144             | 0.186           |
| PCx→OB    | 0.171             | 0.277           |

- Low r overall (~0.14-0.28) due to domain shift (Thy1-Cre ≠ wildtype).
- TeLC slightly higher than control — counterintuitive.
- Interpretation: domain shift dominates. Without adaptation, the model cannot distinguish control from TeLC.
- Motivates Experiment D (fine-tuning).

## Troubleshooting
- If extraction fails for a date: check that the tar.gz was fully extracted. Some dates have nested subdirectories.
- If R² is in the millions: this is the scale mismatch issue. Report Pearson r only for this experiment.
- If bank mapping is wrong: verify against ExperimentCatalog (B=OB, P=PCx for TeLC; varies for Control).
