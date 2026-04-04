# Protocol: NeuroGate Training on PCx1 — Olfactory Bulb ↔ Piriform Cortex

## Abstract
This protocol describes the training and evaluation of NeuroGate for cross-regional neural signal translation between the olfactory bulb (OB) and piriform cortex (PCx) using simultaneous extracellular LFP recordings from mice. Leave-one-session-out (LOSO) cross-validation is used to assess inter-session generalization.

## Materials

### Biological Samples
- Mouse extracellular recordings from the Simul condition of the CRCNS pcx-1 dataset
- Reference: Bolding KA & Franks KM, Science 2018;361(6407):eaat6904
- Data DOI: http://dx.doi.org/10.6080/K00C4SZB
- Species: Mouse (C57BL/6)
- 9 recording sessions (160819, 160820, 170608, 170609, 170614, 170618, 170619, 170621, 170622)

### Equipment
- Recording hardware: 32-channel silicon probes (Neuronexus, poly3 configuration)
- Two probes per animal: one in OB, one in PCx
- Native sampling rate: 30,000 Hz

### Software
- Python 3.10
- PyTorch 2.x with CUDA
- SciPy (signal processing)
- NeuroGate codebase: `/root/verb-workspace/Nature/production/`

### Computational Resources
- GPU: NVIDIA A100 80GB (1 per LOSO fold, or 8 for parallel execution)
- RAM: 64GB minimum
- Storage: ~50GB for processed data, ~20GB for predictions

## Procedure

### Step 1: Data Acquisition
1.1. Download the CRCNS pcx-1 dataset using `PCx1_dataset/download.py` with `PROCESSED_ONLY=False`.
1.2. Verify the raw `.dat.gz` files are present in `/data/PCx1/Simul/raw/{session}/`.
1.3. Verify processed `.efd`, `.st`, `.resp` files in `/data/PCx1/Simul/processed/{session}/`.

### Step 2: Continuous LFP Extraction (30kHz → 1kHz)
2.1. For each session, identify which bank corresponds to OB vs PCx using the SESSION_CONFIG mapping in `pcx1_extractor.py`.
2.2. Load each bank's raw `.dat.gz` file: decompress, interpret as int16, reshape to (32 channels, N timepoints).
2.3. Apply anti-aliasing lowpass filter: 4th-order Butterworth at 500 Hz cutoff, using `scipy.signal.sosfiltfilt` for zero-phase filtering.
2.4. Downsample from 30kHz to 1kHz using `scipy.signal.resample_poly(data, up=1, down=30, axis=1)`.
2.5. Do NOT apply z-score normalization at this stage. The data remains in raw int16-equivalent scale.
2.6. Save as `OB.npy` and `PCx.npy` (float32, shape: 32 × T) in `/data/PCx1/extracted/continuous_1khz/{session}/`.
2.7. Run: `python pcx1_preprocess_final.py`

### Step 3: Sliding Window Segmentation
3.1. Window size: 5,000 samples (5 seconds at 1kHz).
3.2. Stride: 2,500 samples (50% overlap).
3.3. For each window, extract corresponding OB and PCx segments: shape (32, 5000).
3.4. This step is performed automatically during training by the data loader.

### Step 4: LOSO Cross-Validation Setup
4.1. Define 9 LOSO folds, one per session.
4.2. For fold k (test session = session_k):
   - Training set: all windows from the remaining 8 sessions
   - Validation set: held-out portion (~30%) from training sessions (within-subject)
   - Test set: all windows from session_k
4.3. Repeat each fold with 3 random seeds (seed 0, 1, 2) for model initialization.

### Step 5: Model Configuration
5.1. Architecture: NeuroGate U-Net
   - Input channels: 32 (source region)
   - Output channels: 32 (target region)
   - Base channels: 256
   - Downsampling blocks: 2 (4× temporal downsampling in bottleneck)
   - Convolution type: ModernConvBlock with multi-scale dilated convolutions (d=1,4,16,32)
   - Squeeze-and-Excitation attention: enabled
   - Skip connections: additive
   - Activation: GELU
   - Conditioning: SpectroTemporal encoder (cross-attention gated FiLM)
   - Adaptive output scaling: enabled (SessionAdaptiveScaling)

5.2. Training hyperparameters:
   - Optimizer: AdamW (weight_decay=0.0)
   - Learning rate: 1e-3
   - Schedule: cosine warmup (5 warmup epochs, minimum ratio 0.01)
   - Batch size: 64
   - Maximum epochs: 80
   - Early stopping patience: 15 epochs (based on validation loss)
   - Loss function: L1 (mean absolute error)
   - Gradient clipping: max norm 5.0

5.3. Noise augmentation (applied with probability 0.5):
   - Gaussian noise: std=0.1
   - Pink (1/f) noise: std=0.05
   - Channel dropout: rate=0.05
   - Temporal dropout: rate=0.02

5.4. Per-window normalization: each input window is z-scored per channel (mean=0, std=1) at training and inference time. Target windows are also z-scored per channel during loss computation.

### Step 6: Training
6.1. For each LOSO fold and each seed:
   - Initialize model with random weights.
   - Train for up to 80 epochs with early stopping.
   - Save best model checkpoint based on validation loss.
6.2. Run: `python -m production pcx1 -e 80 -b 64 --lr 1e-3`
6.3. For reverse direction: `python -m production pcx1 --pcx1-reverse`
6.4. Checkpoints saved to `/data/checkpoints/phase_five/pcx1_fwd/` and `pcx1_rev/`.

### Step 7: Prediction Generation
7.1. For each LOSO fold, load the best checkpoint.
7.2. Run inference on the held-out test session's windows.
7.3. Run inference on the validation windows.
7.4. Save per-fold:
   - `source.npy`: input windows (N, 32, 4000)
   - `target.npy`: ground truth windows (N, 32, 4000)
   - `predicted.npy`: model predictions (N, 32, 4000)
   - `labels.npy`: window labels (N,)
   - `metadata.json`: fold info, shapes, sampling rate
7.5. Output directory: `/data/synthetic/PCx1/ob_to_pcx/` and `pcx_to_ob/`

### Step 8: Evaluation
8.1. For each fold, compute the following metrics between predicted and target signals:
   - **Pearson r** (pooled): flatten all channels and timepoints, compute correlation
   - **R²** (pooled): 1 - SS_res/SS_tot
   - **MSE**: mean squared error
   - **MAE**: mean absolute error
8.2. Report per-session metrics (test = LOSO, val = within-subject).
8.3. Report aggregate metrics: mean ± std across all LOSO folds.

## Expected Results
- OB→PCx: test Pearson r = 0.72 ± 0.07, R² = 0.51 ± 0.10
- PCx→OB: test Pearson r = 0.72 ± 0.05, R² = 0.50 ± 0.07
- Val Pearson r should be ~0.75-0.81 (within-subject, higher than test)
- Best sessions: 170618, 160820 (r > 0.78)
- Worst sessions (averaged across both directions): 170622, 170619 (r ~ 0.65)

## Troubleshooting
- If R² is negative: check that target normalization matches training (per-channel z-score per window)
- If predictions have wrong scale: verify no z-scoring was applied during preprocessing (only at inference time)
- If LOSO fold fails: check that sliding window parameters match (window=5000, stride=2500 for training; window=4000, stride=2000 for saved predictions)
