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
    NeuroGateOutput,
    SpectroTemporalEncoder,
    NoiseAugmentor,
    SessionAdaptiveScaling,
    FiLM,
    ModernConvBlock,
    ModernUpBlock,
    get_activation,
    MODEL_VERSION,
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
    # Output types
    "NeuroGateOutput",
    # Constants
    "MODEL_VERSION",
]
