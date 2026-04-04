# Protocol: NeuroGate Training on Boran MTL — Medial Temporal Lobe Depth Electrodes

## Abstract
This protocol describes the training and evaluation of NeuroGate for cross-regional translation between hippocampus, amygdala, and entorhinal cortex using human intracranial EEG recordings from depth electrodes during a working memory task. LOSO cross-validation is performed across subjects.

## Materials

### Biological Samples
- Human intracranial EEG (iEEG) recordings from depth electrodes in the medial temporal lobe
- Reference: Boran E et al., Sci Data 2019;6:78
- 9 subjects (S01-S09), epilepsy patients undergoing presurgical monitoring
- Task: Sternberg working memory paradigm

### Equipment
- Recording hardware: Depth electrodes (8 contacts per probe)
- Regions: Hippocampus, Amygdala, Entorhinal Cortex
- Native sampling rate: 1,000 Hz
- Channels per region: 8-32 (variable across subjects)

### Software
Same as PCx1 protocol.

### Computational Resources
- GPU: NVIDIA A100 80GB (1 per fold)
- 8 GPUs enable parallel LOSO folds

## Procedure

### Step 1: Data Acquisition
1.1. Data is preprocessed and loaded via `BoranAdapter` in `loso.py`.
1.2. Probe-to-region mapping performed using channel maps in `/data/synthetic/meta/channel_maps/boran_mtl/`.
1.3. Seizure onset zone (SOZ) channels optionally excluded.

### Step 2: Pathway Definition
2.1. Three brain regions yield 6 directional pathways:
   - Hippocampus → Amygdala, Hippocampus → Entorhinal Cortex
   - Amygdala → Hippocampus, Amygdala → Entorhinal Cortex
   - Entorhinal Cortex → Hippocampus, Entorhinal Cortex → Amygdala
2.2. Each pathway is trained and evaluated independently.
2.3. Not all subjects have all regions: S05 is missing entorhinal cortex electrodes, yielding 8 overlapping subjects for 3-region analyses and 9 for pathways involving only hippocampus and amygdala.

### Step 3: Sliding Window Segmentation
3.1. Window size: 5,000 samples (5 seconds at 1kHz).
3.2. Stride: 2,500 samples (50% overlap).
3.3. For each window, extract source and target region channels.
3.4. Channel counts vary per subject (8-32 per region); NeuroGate handles variable input/output channels.

### Step 4: LOSO Cross-Validation Setup
4.1. LOSO across subjects: 8-9 folds per pathway (depending on electrode coverage).
4.2. For fold k (test subject = subject_k):
   - Training set: all windows from remaining subjects
   - Validation set: held-out portion from training subjects (within-subject)
   - Test set: all windows from subject_k
4.3. 3 random seeds per fold.

### Step 5: Model Configuration
5.1. Same NeuroGate architecture as PCx1 protocol, except:
   - Input/output channels: variable per subject (8-32)
   - Detected at runtime from data
5.2. All other hyperparameters identical to ProductionConfig.

### Step 6: Training
6.1. Run: `python -m production boran_mtl --boran-source-region hippocampus --boran-target-region entorhinal_cortex`
6.2. Repeat for all 6 pathway combinations.
6.3. Checkpoints and predictions saved per fold.

### Step 7: Prediction Generation
7.1. Same procedure as PCx1 Step 7.
7.2. Output: `/data/synthetic/Boran_MTL/{pathway}/fold_{n}_{subject}_{split}/`
7.3. Files: source.npy, target.npy, predicted.npy, labels.npy, metadata.json

### Step 8: Evaluation
8.1. Same metrics as PCx1: Pearson r, R², MSE, MAE (pooled).
8.2. Report per-subject and aggregate.

## Expected Results

| Pathway | Test r (mean) | Test R² (mean) | N subjects |
|---------|---------------|----------------|------------|
| amy→hpc | 0.267 ± 0.21  | 0.003 ± 0.21  | 9          |
| amy→ec  | 0.497 ± 0.17  | 0.198 ± 0.21  | 8          |
| ec→hpc  | 0.248 ± 0.18  | -0.082 ± 0.20 | 8          |
| ec→amy  | 0.513 ± 0.18  | 0.210 ± 0.25  | 8          |
| hpc→amy | 0.337 ± 0.24  | 0.045 ± 0.24  | 9          |
| hpc→ec  | 0.331 ± 0.18  | 0.006 ± 0.23  | 8          |

- Strongest pathways: ec→amy (r=0.51), amy→ec (r=0.50) — entorhinal-amygdala axis
- Weakest pathways: ec→hpc (r=0.25), amy→hpc (r=0.27) — predicting hippocampus is harder
- High variance across subjects reflects individual differences in electrode placement

## Troubleshooting
- Subject S05 missing entorhinal electrodes: excluded from pathways involving entorhinal cortex
- Variable channel counts: model adapts via in_channels/out_channels config per fold
- Low R² despite moderate r: common with per-channel z-scoring where pooled R² can be misleading; report per-channel metrics for additional insight
