"""Production-ready NeuroGate neural signal translation model.

This package contains clean, stripped-down versions of the model, training,
and data loading code, using only the components validated through cascading
ablation and LOSO cross-validation.

Weight-compatible with existing LOSO checkpoints.
"""

from .config import ProductionConfig, DatasetConfig, DATASET_CONFIGS, get_dataset_config
from .loso import LOSOConfig, run_loso, get_adapter, DatasetAdapter
from .model import (
    NeuroGate,
    SpectroTemporalEncoder,
    NoiseAugmentor,
    SessionAdaptiveScaling,
    FiLM,
    ModernConvBlock,
    ModernUpBlock,
    get_activation,
    BASE_CHANNELS,
    NUM_ODORS,
    SAMPLING_RATE_HZ,
    MAX_FREQ_HZ,
)

__all__ = [
    # Config
    "ProductionConfig",
    "DatasetConfig",
    "DATASET_CONFIGS",
    "get_dataset_config",
    # LOSO
    "LOSOConfig",
    "run_loso",
    "get_adapter",
    "DatasetAdapter",
    # Model
    "NeuroGate",
    "SpectroTemporalEncoder",
    "NoiseAugmentor",
    "SessionAdaptiveScaling",
    "FiLM",
    "ModernConvBlock",
    "ModernUpBlock",
    "get_activation",
    # Constants
    "BASE_CHANNELS",
    "NUM_ODORS",
    "SAMPLING_RATE_HZ",
    "MAX_FREQ_HZ",
]
