# Protocol: NeuroGate Training on ECoG — Miller ECoG Library (Motor Imagery)

## Abstract
This protocol describes the training and evaluation of NeuroGate for cross-regional cortical signal translation using subdural electrocorticography (ECoG) recordings from human subjects performing motor imagery tasks. Three cortical regions (frontal, temporal, parietal) enable 6 directional pathways.

## Materials

### Biological Samples
- Human subdural ECoG recordings from the Miller ECoG Library
- Experiment: Motor Imagery
- 7 subjects (ecog_s00 through ecog_s06)
- Task: Motor imagery paradigm

### Equipment
- Recording hardware: Subdural ECoG grid electrodes
- Regions: Frontal, Temporal, Parietal cortex (classified from 3D electrode coordinates)
- Native sampling rate: 1,000 Hz
- Channels per region: 1-44 (variable; depends on grid placement and spatial coverage selection)

### Software
Same as PCx1 protocol.

## Procedure

### Step 1: Data Acquisition and Channel Selection
1.1. Data loaded via `ECoGAdapter` in `loso.py`.
1.2. Electrode positions are 3D coordinates from the Miller ECoG Library.
1.3. Regions assigned based on anatomical labels: frontal, temporal, parietal, occipital, limbic.
1.4. Channel selection strategy: `spatial_coverage` (default) — greedy farthest-point sampling using 3D coordinates to maximize spatial coverage within each region.
1.5. Alternative strategies available: evenly_spaced, variance-based, first-K.

### Step 2: Pathway Definition
2.1. Three cortical regions yield 6 directional pathways:
   - Frontal → Temporal, Frontal → Parietal
   - Temporal → Frontal, Temporal → Parietal
   - Parietal → Frontal, Parietal → Temporal
2.2. Not all subjects have electrodes in all regions.
2.3. Overlapping subjects for multi-region (3-way) analysis: 4 (ecog_s01, s02, s05, s06).

### Step 3: Sliding Window Segmentation
3.1. Window size: 5,000 samples (5 seconds at 1kHz).
3.2. Stride: 2,500 samples (50% overlap).
3.3. Channel counts vary per subject and region (1-44 channels).

### Step 4: LOSO Cross-Validation Setup
4.1. LOSO across subjects: 4-6 folds per pathway.
4.2. For fold k:
   - Training: all other subjects' data
   - Validation: within-subject split from training subjects
   - Test: held-out subject k
4.3. 3 random seeds per fold.

### Step 5: Model Configuration
5.1. Same NeuroGate architecture, with:
   - Input/output channels: variable per subject (1-44)
   - Detected at runtime
5.2. All other hyperparameters identical to ProductionConfig.

### Step 6: Training
6.1. Run: `python -m production ecog --ecog-experiment motor_imagery --ecog-source-region frontal --ecog-target-region temporal`
6.2. Repeat for all 6 pathway combinations.

### Step 7: Prediction Generation
7.1. Output: `/data/synthetic/ECoG/motor_imagery/{pathway}/fold_{n}_{subject}_{split}/`

### Step 8: Evaluation
8.1. Same metrics as other protocols.

## Expected Results

| Pathway | Test r (mean) | N subjects |
|---------|---------------|------------|
| F→T     | 0.365 ± 0.19  | 5          |
| F→P     | 0.429 ± 0.25  | 6          |
| P→F     | 0.405 ± 0.25  | 6          |
| P→T     | 0.405 ± 0.14  | 4          |
| T→F     | 0.336 ± 0.17  | 5          |
| T→P     | 0.412 ± 0.16  | 4          |

- Moderate correlations (r=0.34-0.43) reflect the challenge of cross-cortical translation
- ecog_s03 consistently best performer (r>0.77) — likely due to favorable electrode placement
- ecog_s02 consistently worst (r~0.12-0.19) — poor spatial coverage or noisy electrodes

## Troubleshooting
- Very few subjects (4-6) per pathway leads to high variance
- Some subjects have as few as 1 channel in a region: model still trains but predictions are noisier
- ecog_s00 appears only in pathways involving parietal (missing temporal electrodes)
