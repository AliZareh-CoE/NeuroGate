# NeuroGate

Conditional U-Net for cross-region neural signal translation with Leave-One-Session/Subject-Out (LOSO) cross-validation.

NeuroGate translates local field potentials (LFP) from one brain region to another using a conditional U-Net architecture validated through cascading ablation studies.

## Architecture

- **Model**: Multi-scale dilated convolutions with SE attention, FiLM cross-attention gated conditioning, and SpectroTemporal auto-conditioning encoder
- **Training**: AdamW + cosine warmup, L1 loss, noise augmentation, early stopping
- **Validation**: LOSO cross-validation (session-based or subject-based depending on dataset)
- **Distributed**: FSDP/DDP support for multi-GPU training

## Installation

```bash
pip install -r requirements.txt

# For DANDI dataset support:
pip install pynwb h5py dandi
```

## Quick Start

```bash
# From the parent directory of production/

# List all available datasets
python -m production --list-datasets

# Show details for a specific dataset
python -m production --info ecog

# Run LOSO cross-validation
python -m production pfc_hpc -e 80

# Quick test with fewer epochs
python -m production olfactory -e 5 -b 32

# Run specific folds only
python -m production pfc_hpc --folds 0 1 2

# See all options
python -m production --help
```

## Supported Datasets

| Dataset | Regions | Type | Rate |
|---|---|---|---|
| `olfactory` | OB -> PCx | Session | 1000 Hz |
| `pfc_hpc` | PFC -> CA1 | Session | 1250 Hz |
| `pcx1` | OB -> PCx (continuous) | Session | 1000 Hz |
| `dandi_movie` | Amygdala -> Hippocampus (human iEEG) | Subject | 1000 Hz |
| `ecog` | Frontal -> Temporal (Miller ECoG) | Subject | 1000 Hz |
| `boran_mtl` | Hippocampus -> Entorhinal Cortex | Subject | 1000 Hz |

In-region variants: `pcx1_ob_inregion`, `pcx1_pcx_inregion`, `pfc_pfc_inregion`, `pfc_ca1_inregion`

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
├── cli.py           # CLI entry point for LOSO
├── config.py        # Dataset and training configuration
├── data/            # Data loading and preprocessing
│   ├── base.py      # Shared utilities (normalization, distributed helpers)
│   ├── olfactory.py # OB/PCx dataset
│   ├── pfc_hpc.py   # PFC/CA1 dataset
│   ├── pcx1.py      # Continuous OB/PCx recordings
│   ├── dandi.py     # DANDI 000623 human iEEG
│   ├── ecog.py      # Miller ECoG Library
│   └── boran.py     # Boran MTL depth electrodes
├── loso.py          # LOSO cross-validation runner
├── model.py         # Conditional U-Net architecture
├── train.py         # Training loop (single run)
├── experiments/     # Validation experiments and protocols
├── docs/            # Documentation
│   └── ADDING_DATASETS.md  # Guide for adding new datasets
└── tests/           # Test suite
```

## Adding New Datasets

See [docs/ADDING_DATASETS.md](docs/ADDING_DATASETS.md) for a step-by-step guide with templates and checklist.

## Running Tests

```bash
python -m pytest tests/ -v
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
| `--list-datasets` | Show all available datasets | |
| `--info DATASET` | Show details for a dataset | |

Dataset-specific options are available — run `python -m production --help` for the full list.
