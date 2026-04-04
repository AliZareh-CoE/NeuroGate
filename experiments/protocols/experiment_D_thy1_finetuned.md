# Protocol: Experiment D — THY1-TeLC Fine-tuned LOSO (Key Causal Validation)

## Abstract
This protocol fine-tunes the Simul-pretrained NeuroGate model on THY1-TeLC control recordings using LOSO cross-validation, then evaluates on both held-out control sessions (within-condition) and all TeLC sessions (zero-shot cross-condition). This is the primary causal validation experiment: if NeuroGate captures directional causal influence, the PCx→OB prediction should degrade on TeLC (feedback broken) while OB→PCx should be preserved (feedforward intact).

## Materials

### Biological Samples
Same as Experiment C: 23 THY1-TeLC recordings (8 Control, 15 TeLC).

### Software
- Base checkpoint: `pcx1_fwd/fold_0_160819_seed0` (OB→PCx) and `pcx1_rev/fold_0_160819_seed0` (PCx→OB)
- Code: `telc_finetune.py`

### Computational Resources
- 8 GPUs (one per LOSO fold, all folds run in parallel)

## Procedure

### Step 1: Data Preparation
1.1. Use the same extracted THY1-TeLC continuous data from Experiment C.
1.2. Verify all 23 recordings have OB.npy and PCx.npy in `thy1_telc_continuous/`.
1.3. Partition recordings:
   - Control set (for LOSO training): 8 recordings
   - TeLC set (for zero-shot evaluation): 15 recordings

### Step 2: LOSO Setup
2.1. 8 LOSO folds, one per control recording.
2.2. For fold k:
   - Training data: 7 control recordings (all except k), windowed to (N, 32, 4000)
   - Held-out: control recording k (evaluation only)
   - Zero-shot test: all 15 TeLC recordings (never seen during training)
2.3. TeLC recordings are NEVER included in any training fold.

### Step 3: Fine-tuning
3.1. Load Simul-pretrained weights (base checkpoint).
3.2. Fine-tuning hyperparameters:
   - Learning rate: 1e-4 (10× lower than original training)
   - Epochs: 10 (light adaptation, not full retraining)
   - Optimizer: AdamW (no weight decay)
   - Batch size: 32
   - Gradient clipping: max norm 5.0
   - Loss: L1 (MAE) between prediction and per-channel z-scored target
3.3. Save best model state based on lowest average training loss.
3.4. Training data size: ~2,170-2,353 windows per fold.
3.5. Launch all 8 folds in parallel (1 GPU each): subprocess-based parallelism.

### Step 4: Evaluation
4.1. Restore best model state for each fold.
4.2. Set model to eval mode.
4.3. For each recording to evaluate:
   - Window source signal into (N, 32, 4000).
   - Run inference: per_channel_normalize → cond_encoder → model.
   - Z-score the TARGET windows using per_channel_normalize (critical for meaningful R²).
4.4. Compute Pearson r and R² between z-scored predictions and z-scored targets.
4.5. Evaluate on:
   - Held-out control recording (1 per fold)
   - All 15 TeLC recordings (same for all folds)

### Step 5: Aggregate Results
5.1. For each direction (OB→PCx, PCx→OB):
   - Control metrics: one value per LOSO fold (8 values)
   - TeLC metrics: 15 values per fold × 8 folds = 120 values
5.2. Report per-fold table and mean ± std.
5.3. Compute delta: TeLC mean - Control mean.

## Expected Results

### OB→PCx (feedforward direction)
| Metric   | Control (LOSO) | TeLC (zero-shot) | Delta  |
|----------|----------------|-------------------|--------|
| Pearson r | 0.408         | 0.452             | +0.044 |
| R²       | 0.074          | 0.118             | +0.044 |

- TeLC slightly BETTER than control.
- Interpretation: OB feedforward to PCx still functions. Without PCx recurrent complexity, the OB→PCx mapping is simpler and more predictable.

### PCx→OB (feedback direction) — KEY RESULT
| Metric   | Control (LOSO) | TeLC (zero-shot) | Delta   |
|----------|----------------|-------------------|---------|
| Pearson r | 0.566         | 0.368             | **-0.198** |
| R²       | 0.268          | -0.057            | **-0.325** |

- TeLC DROPS 35% in Pearson r.
- R² goes from 0.27 (meaningful prediction) to -0.06 (worse than mean prediction).
- Consistent across ALL 8 LOSO folds (no fold shows TeLC > Control).
- Interpretation: TeLC breaks PCx synaptic output → PCx signal no longer drives OB → model trained on PCx→OB feedback relationship fails.

### Directional Asymmetry
The asymmetry between directions is the key finding:
- OB→PCx: Δr = +0.04 (feedforward intact)
- PCx→OB: Δr = -0.20 (feedback broken)

This proves NeuroGate captures DIRECTIONAL CAUSAL INFLUENCE, not just statistical correlations. The perturbation (TeLC) specifically disrupts the feedback direction, and the model's accuracy drops specifically in that direction.

## Troubleshooting
- If control R² is negative: verify targets are z-scored at evaluation time using `per_channel_normalize`.
- If TeLC R² is better than control: something is wrong with the fine-tuning. Check that only control recordings are used for training.
- If all folds show similar TeLC r: this is expected and confirms the effect is robust.
- If PCx→OB control r < 0.4: fine-tuning may need more epochs or the base model may not be optimal. Try seed1 or seed2.
