# Protocol: NeuroGate Training on PFC_HPC — Prefrontal Cortex ↔ Hippocampus CA1

## Abstract
This protocol describes the training and evaluation of NeuroGate for cross-regional translation between prefrontal cortex (PFC) and hippocampal CA1 using extracellular recordings from freely behaving rats. LOSO cross-validation is performed across recording sessions.

## Materials

### Biological Samples
- Rat extracellular recordings from prefrontal cortex and hippocampus CA1
- 3 rats (EE, FF, GG) with 4-5 sessions each (13 total sessions)
- Task: Freely behaving (spatial navigation / decision-making paradigm)

### Equipment
- Recording hardware: Multi-electrode arrays
- PFC: 64 channels
- CA1: 32 channels
- Native sampling rate: 1,250 Hz

### Software
Same as PCx1 protocol.

## Procedure

### Step 1: Data Acquisition
1.1. Data loaded via `PFCAdapter` in `loso.py`.
1.2. Channel layout: indices 0-63 = PFC (64 channels), indices 64-95 = CA1 (32 channels).
1.3. Data is trial-segmented: each trial is 6,250 samples (5s at 1250Hz).

### Step 2: Pathway Definition
2.1. Two directional pathways:
   - PFC → CA1 (64 input → 32 output channels)
   - CA1 → PFC (32 input → 64 output channels)
2.2. Asymmetric channel counts: PFC has 2x more channels than CA1.

### Step 3: Data Segmentation
3.1. Data is pre-segmented into trials (6,250 samples each).
3.2. NOT sliding window — uses trial boundaries.
3.3. Sampling rate: 1,250 Hz (different from other datasets at 1kHz).
3.4. Trial labels: trial type (Right/Left turns, etc.).

### Step 4: LOSO Cross-Validation Setup
4.1. LOSO across sessions: 13 folds.
4.2. Sessions span 3 rats:
   - Rat EE: EE.049, EE.088, EE.152, EE.165, EE.196, EE.210 (6 sessions)
   - Rat FF: FF.103, FF.130, FF.167 (3 sessions)
   - Rat GG: GG.063, GG.069, GG.097, GG.149 (4 sessions)
4.3. Note: LOSO tests both inter-session AND inter-rat generalization (when test session is from a different rat than training sessions).
4.4. 3 seeds per fold.

### Step 5: Model Configuration
5.1. Same NeuroGate architecture, with:
   - PFC→CA1: in_channels=64, out_channels=32
   - CA1→PFC: in_channels=32, out_channels=64
   - Sampling rate set to 1,250 Hz (affects multi-scale dilated convolution receptive fields)
5.2. All other hyperparameters identical to ProductionConfig.

### Step 6: Training
6.1. Run: `python -m production pfc_hpc -e 80 -b 64 --lr 1e-3`
6.2. For reverse: `python -m production pfc_hpc --pfc-reverse`

### Step 7: Prediction Generation
7.1. Output: `/data/synthetic/PFC_HPC/{pathway}/fold_{n}_{session}_{split}/`
7.2. Prediction windows: (N, 32 or 64, 4000) — note the output timepoints are 4000 despite 1250Hz native (due to windowing in the model).

### Step 8: Evaluation
8.1. Same metrics as other protocols.

## Expected Results

| Pathway | Val r  | Val R² | Test r | Test R² |
|---------|--------|--------|--------|---------|
| PFC→CA1 | 0.623  | 0.384  | 0.670  | 0.431   |
| CA1→PFC | 0.550  | 0.301  | 0.560  | 0.314   |

- PFC→CA1 is stronger than CA1→PFC (PFC has more channels = more information)
- Test r > Val r for PFC→CA1: some rats generalize very well
- High variance across sessions (some sessions r>0.8, others r<0.3)

### Baseline Comparison (single-source)
| Method | PFC→CA1 test r | CA1→PFC test r |
|--------|---------------|----------------|
| NeuroGate | 0.670     | 0.560          |
| Ridge     | 0.193     | 0.161          |
| Wiener    | 0.392     | 0.388          |

- NeuroGate dramatically outperforms linear baselines on this dataset
- Ridge collapses (r~0.16-0.19): 64-channel input with limited training data causes severe overfitting
- Wiener moderate (r~0.39): frequency-domain filtering captures some structure

## Troubleshooting
- Ridge/Wiener fail on PFC_HPC due to high dimensionality (64 PFC channels) with limited windows (~19-53 per test session)
- Different sampling rate (1250Hz vs 1000Hz): ensure model's `sampling_rate` parameter is set correctly — affects the receptive field of multi-scale dilated convolutions
- Small test sets (19-53 windows) lead to noisy per-session metrics
