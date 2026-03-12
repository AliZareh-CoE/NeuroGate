# NeuroGate

Conditional U-Net for cross-region neural signal translation with Leave-One-Session/Subject-Out (LOSO) cross-validation.

NeuroGate translates local field potentials (LFP) from one brain region to another using a conditional U-Net architecture validated through cascading ablation studies.

## Architecture

- **Model**: Multi-scale dilated convolutions with SE attention, FiLM cross-attention gated conditioning, and SpectroTemporal auto-conditioning encoder
- **Training**: AdamW + cosine warmup, L1 loss, noise augmentation, early stopping
- **Validation**: LOSO cross-validation (session-based or subject-based depending on dataset)
- **Distributed**: FSDP/DDP support for multi-GPU training

## Supported Datasets

| Dataset | Regions | Type | Sampling Rate |
|---|---|---|---|
| `olfactory` | OB → PCx | Session | 1000 Hz |
| `pfc_hpc` | PFC → CA1 | Session | 1250 Hz |
| `pcx1` | OB → PCx (continuous) | Session | 1000 Hz |
| `dandi_movie` | Amygdala → Hippocampus (human iEEG) | Subject | 1000 Hz |
| `ecog` | Frontal → Temporal (Miller ECoG) | Subject | 1000 Hz |
| `boran_mtl` | Hippocampus → Entorhinal Cortex | Subject | 1000 Hz |

In-region variants are also available (`pcx1_ob_inregion`, `pcx1_pcx_inregion`, `pfc_pfc_inregion`, `pfc_ca1_inregion`).

## Quick Start

```bash
# From the parent directory of production/
cd /path/to/Nature

# See all options
python -m production --help

# Run LOSO cross-validation
python -m production pfc_hpc -e 80

# Quick test with fewer epochs
python -m production olfactory -e 5 -b 32

# Run specific folds only
python -m production pfc_hpc --folds 0 1 2
```

## Single Training Run

```bash
# Single GPU
python -m production.train --dataset olfactory --epochs 80

# Distributed (4 GPUs)
torchrun --nproc_per_node=4 -m production.train --dataset olfactory --fsdp
```

## Project Structure

```
production/
├── cli.py       # CLI entry point for LOSO
├── config.py    # Dataset and training configuration
├── data.py      # Data loading and preprocessing
├── loso.py      # LOSO cross-validation runner
├── model.py     # Conditional U-Net architecture
└── train.py     # Training loop (single run)
```

## Key Options

| Flag | Description | Default |
|---|---|---|
| `-e, --epochs` | Epochs per fold | 80 |
| `-b, --batch-size` | Batch size | 64 |
| `--lr` | Learning rate | 1e-3 |
| `--seed` | Random seed | 42 |
| `-o, --output-dir` | Results output directory | `results/loso` |
| `--folds` | Specific fold indices to run | All |

Dataset-specific options (e.g., `--pfc-reverse`, `--dandi-source-region`) are available — run `python -m production --help` for the full list.
