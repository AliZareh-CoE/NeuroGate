# Protocol Overview: NeuroGate Cross-Regional Neural Signal Translation

## Abstract
This collection of protocols describes the complete experimental pipeline for training, evaluating, and validating NeuroGate — a deep learning model for cross-regional neural signal translation. The pipeline spans 4 datasets (3 species), 16 directional pathways, and a causal validation using tetanus toxin (TeLC) perturbation experiments.

## Theory
Brain region A's signal is a function of its intrinsic activity (v_a), input from region B (v_b), and contributions from all other regions f(g):

    A = M(v_a, v_b, f(g))

NeuroGate trained on B→A captures v_b. Adding region C reduces the unexplained f(g). TeLC silencing removes v_b causally, providing ground truth.

## Protocol Index

### Main Training Protocols (4 datasets)

| Protocol | Species | Regions | Pathways | Sessions/Subjects | LOSO Folds |
|----------|---------|---------|----------|-------------------|------------|
| [dataset_PCx1.md](dataset_PCx1.md) | Mouse | OB, PCx | 2 | 9 sessions | 9 |
| [dataset_Boran_MTL.md](dataset_Boran_MTL.md) | Human | HPC, Amy, EC | 6 | 8-9 subjects | 8-9 |
| [dataset_ECoG.md](dataset_ECoG.md) | Human | F, T, P | 6 | 4-6 subjects | 4-6 |
| [dataset_PFC_HPC.md](dataset_PFC_HPC.md) | Rat | PFC, CA1 | 2 | 13 sessions | 13 |

### TeLC Validation Protocols (4 experiments)

| Protocol | Data | Has Target? | Fine-tuned? | Key Finding |
|----------|------|-------------|-------------|-------------|
| [experiment_A_telc_ob.md](experiment_A_telc_ob.md) | TeLC-OB (4 sess) | No | No | Pred AC +0.16 |
| [experiment_B_telc_pcx.md](experiment_B_telc_pcx.md) | TeLC-PCX (8 sess) | No | No | Mixed effects |
| [experiment_C_thy1_direct.md](experiment_C_thy1_direct.md) | THY1-TeLC (23 rec) | Yes | No | Domain shift |
| [experiment_D_thy1_finetuned.md](experiment_D_thy1_finetuned.md) | THY1-TeLC (23 rec) | Yes | Yes | **PCx→OB -35%** |

## Shared Methods

### NeuroGate Architecture
- U-Net with multi-scale dilated convolutions (d=1,4,16,32) capturing all LFP bands
- SpectroTemporal conditioning encoder (unsupervised signal-adaptive)
- FiLM conditioning via cross-attention gating
- Squeeze-and-Excitation channel attention
- Session-adaptive output scaling
- Per-channel z-score normalization at input

### Training Protocol (all datasets)
- Optimizer: AdamW, lr=1e-3, cosine warmup (5 epochs)
- Loss: L1 (MAE)
- Epochs: 80, early stopping patience: 15
- Noise augmentation: Gaussian + Pink + channel/temporal dropout
- LOSO cross-validation with 3 seeds per fold

### Evaluation Metrics
- Pearson r (pooled across channels and time)
- R² (1 - SS_res/SS_tot, pooled)
- MSE, MAE
- Reported for both val (within-subject) and test (LOSO held-out)

## Data Repository
- Raw data: `/data/PCx1/`, downloaded from CRCNS
- Preprocessed: `/data/PCx1/extracted/`
- Synthetic predictions (all datasets): `/data/synthetic/`
- TeLC predictions: `/data/synthetic/TeLC_experiment/` (112 GB)
- Results JSONs: `/root/verb-workspace/Nature/results/`
- Checkpoints: `/data/checkpoints/phase_five/`

## Citation
If using this data or protocol, cite:
- Bolding KA & Franks KM, Science 2018;361(6407):eaat6904 (PCx1 dataset)
- Boran E et al., Sci Data 2019;6:78 (Boran MTL dataset)
- Miller KJ, Miller Library of Electrocorticography (ECoG dataset)
