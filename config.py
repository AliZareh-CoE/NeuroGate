"""Production configuration for NeuroGate neural signal translation.

Bakes in the optimized LOSO defaults from cascading ablation study.
Users can override any parameter when instantiating ProductionConfig.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# =============================================================================
# Dataset Configuration
# =============================================================================

@dataclass
class DatasetConfig:
    """Dataset-specific configuration.

    Encapsulates the unique characteristics of each dataset to enable
    dataset-agnostic cross-validation.
    """
    name: str
    description: str
    session_type: str  # "session" or "subject"
    in_channels: int
    out_channels: int
    sampling_rate: int
    source_region: str
    target_region: str
    uses_sliding_window: bool = False
    default_window_size: int = 5000
    default_stride_ratio: float = 0.5
    train_py_dataset_name: str = ""

    def __post_init__(self):
        if not self.train_py_dataset_name:
            self.train_py_dataset_name = self.name

    def copy(self) -> "DatasetConfig":
        return copy.deepcopy(self)


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "olfactory": DatasetConfig(
        name="olfactory",
        description="Olfactory bulb to piriform cortex translation",
        session_type="session",
        in_channels=32,
        out_channels=32,
        sampling_rate=1000,
        source_region="OB",
        target_region="PCx",
        uses_sliding_window=False,
        train_py_dataset_name="olfactory",
    ),
    "pfc_hpc": DatasetConfig(
        name="pfc_hpc",
        description="Prefrontal cortex to hippocampus (CA1) translation",
        session_type="session",
        in_channels=64,
        out_channels=32,
        sampling_rate=1250,
        source_region="PFC",
        target_region="CA1",
        uses_sliding_window=False,
        train_py_dataset_name="pfc",
    ),
    "dandi_movie": DatasetConfig(
        name="dandi_movie",
        description="Human iEEG movie watching (DANDI 000623)",
        session_type="subject",
        in_channels=0,  # Variable - detected at runtime
        out_channels=0,
        sampling_rate=1000,
        source_region="amygdala",
        target_region="hippocampus",
        uses_sliding_window=True,
        default_window_size=5000,
        default_stride_ratio=0.5,
        train_py_dataset_name="dandi",
    ),
    "pcx1": DatasetConfig(
        name="pcx1",
        description="Continuous OB to PCx translation (1kHz LFP)",
        session_type="session",
        in_channels=32,
        out_channels=32,
        sampling_rate=1000,
        source_region="OB",
        target_region="PCx",
        uses_sliding_window=True,
        default_window_size=5000,
        default_stride_ratio=0.5,
        train_py_dataset_name="pcx1",
    ),
    "ecog": DatasetConfig(
        name="ecog",
        description="Miller ECoG Library: inter-region cortical translation",
        session_type="subject",
        in_channels=0,
        out_channels=0,
        sampling_rate=1000,
        source_region="frontal",
        target_region="temporal",
        uses_sliding_window=True,
        default_window_size=5000,
        default_stride_ratio=0.5,
        train_py_dataset_name="ecog",
    ),
    "boran_mtl": DatasetConfig(
        name="boran_mtl",
        description="Boran MTL Working Memory: inter-region depth electrode translation",
        session_type="subject",
        in_channels=0,
        out_channels=0,
        sampling_rate=1000,
        source_region="hippocampus",
        target_region="entorhinal_cortex",
        uses_sliding_window=True,
        default_window_size=5000,
        default_stride_ratio=0.5,
        train_py_dataset_name="boran",
    ),
    # In-region (intra-region) datasets — Phase 5
    "pcx1_ob_inregion": DatasetConfig(
        name="pcx1_ob_inregion",
        description="In-region OB translation (first 16 ch -> last 16 ch)",
        session_type="session",
        in_channels=16,
        out_channels=16,
        sampling_rate=1000,
        source_region="OB_first_half",
        target_region="OB_second_half",
        uses_sliding_window=True,
        default_window_size=5000,
        default_stride_ratio=0.5,
        train_py_dataset_name="pcx1",
    ),
    "pcx1_pcx_inregion": DatasetConfig(
        name="pcx1_pcx_inregion",
        description="In-region PCx translation (first 16 ch -> last 16 ch)",
        session_type="session",
        in_channels=16,
        out_channels=16,
        sampling_rate=1000,
        source_region="PCx_first_half",
        target_region="PCx_second_half",
        uses_sliding_window=True,
        default_window_size=5000,
        default_stride_ratio=0.5,
        train_py_dataset_name="pcx1",
    ),
    "pfc_pfc_inregion": DatasetConfig(
        name="pfc_pfc_inregion",
        description="In-region PFC translation (first 32 ch -> last 32 ch)",
        session_type="session",
        in_channels=32,
        out_channels=32,
        sampling_rate=1250,
        source_region="PFC_first_half",
        target_region="PFC_second_half",
        uses_sliding_window=False,
        train_py_dataset_name="pfc",
    ),
    "pfc_ca1_inregion": DatasetConfig(
        name="pfc_ca1_inregion",
        description="In-region CA1 translation (first 16 ch -> last 16 ch)",
        session_type="session",
        in_channels=16,
        out_channels=16,
        sampling_rate=1250,
        source_region="CA1_first_half",
        target_region="CA1_second_half",
        uses_sliding_window=False,
        train_py_dataset_name="pfc",
    ),
}


def get_dataset_config(dataset: str) -> DatasetConfig:
    """Get the configuration for a dataset.

    Args:
        dataset: Dataset name

    Returns:
        DatasetConfig for the specified dataset

    Raises:
        ValueError: If dataset is not recognized
    """
    if dataset not in DATASET_CONFIGS:
        available = ", ".join(DATASET_CONFIGS.keys())
        raise ValueError(f"Unknown dataset: '{dataset}'. Available: {available}")
    return DATASET_CONFIGS[dataset].copy()


# =============================================================================
# Production Config (LOSO defaults baked in)
# =============================================================================

@dataclass
class ProductionConfig:
    """Production configuration with optimized LOSO defaults.

    All defaults come from the cascading ablation study results.
    Override any parameter at instantiation time.
    """

    # Dataset
    dataset: str = "olfactory"
    output_dir: Path = field(default_factory=lambda: Path("results"))
    checkpoint_dir: Optional[Path] = field(default_factory=lambda: Path("/data/checkpoints"))

    # Training
    epochs: int = 80
    batch_size: int = 64
    learning_rate: float = 1e-3
    seed: int = 42
    n_seeds: int = 3
    optimizer: str = "adamw"
    lr_schedule: str = "cosine_warmup"
    lr_warmup_epochs: int = 5
    lr_min_ratio: float = 0.01
    weight_decay: float = 0.0
    dropout: float = 0.0
    grad_clip: float = 5.0
    early_stop_patience: int = 15

    # Model architecture (cascading ablation winners)
    base_channels: int = 256
    n_downsample: int = 2
    cond_mode: str = "cross_attn_gated"
    activation: str = "gelu"
    skip_type: str = "add"
    emb_dim: int = 128
    conditioning: str = "spectro_temporal"

    # Adaptive scaling
    use_adaptive_scaling: bool = True

    # Noise augmentation
    use_noise_augmentation: bool = True
    noise_gaussian_std: float = 0.1
    noise_pink: bool = True
    noise_pink_std: float = 0.05
    noise_channel_dropout: float = 0.05
    noise_temporal_dropout: float = 0.02
    noise_prob: float = 0.5

    # Loss
    weight_l1: float = 1.0

    # FSDP / distributed
    use_fsdp: bool = False
    fsdp_strategy: str = "full"

    # Execution
    resume: bool = True
    verbose: bool = True
    save_models: bool = True

    # Dataset-specific parameters
    # DANDI
    dandi_source_region: str = "amygdala"
    dandi_target_region: str = "hippocampus"
    dandi_window_size: int = 5000
    dandi_stride_ratio: float = 0.5
    # PCx1
    pcx1_window_size: int = 5000
    pcx1_stride_ratio: float = 0.5
    pcx1_reverse: bool = False
    # PFC/HPC
    pfc_resample_to_1khz: bool = False
    pfc_sliding_window: bool = False
    pfc_window_size: int = 2500
    pfc_stride_ratio: float = 0.5
    pfc_reverse: bool = False
    # ECoG
    ecog_experiment: str = "fingerflex"
    ecog_source_region: str = "frontal"
    ecog_target_region: str = "temporal"
    ecog_window_size: int = 5000
    ecog_stride_ratio: float = 0.5
    ecog_channel_selection: str = "spatial_coverage"
    # Boran MTL
    boran_source_region: str = "hippocampus"
    boran_target_region: str = "entorhinal_cortex"
    boran_window_size: int = 5000
    boran_stride_ratio: float = 0.5
    boran_min_channels: int = 4
    boran_exclude_soz: bool = False

    def __post_init__(self):
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        if isinstance(self.checkpoint_dir, str):
            self.checkpoint_dir = Path(self.checkpoint_dir)
        if self.dataset not in DATASET_CONFIGS:
            available = ", ".join(DATASET_CONFIGS.keys())
            raise ValueError(f"Unknown dataset: '{self.dataset}'. Available: {available}")

    def get_dataset_config(self) -> DatasetConfig:
        """Get the dataset-specific configuration with overrides applied."""
        ds_config = get_dataset_config(self.dataset)

        if self.dataset == "dandi_movie":
            ds_config.source_region = self.dandi_source_region
            ds_config.target_region = self.dandi_target_region
            ds_config.default_window_size = self.dandi_window_size
            ds_config.default_stride_ratio = self.dandi_stride_ratio
        elif self.dataset == "pfc_hpc":
            if self.pfc_reverse:
                ds_config.source_region = "CA1"
                ds_config.target_region = "PFC"
                ds_config.in_channels = 32
                ds_config.out_channels = 64
        elif self.dataset == "ecog":
            ds_config.source_region = self.ecog_source_region
            ds_config.target_region = self.ecog_target_region
            ds_config.default_window_size = self.ecog_window_size
            ds_config.default_stride_ratio = self.ecog_stride_ratio
        elif self.dataset == "boran_mtl":
            ds_config.source_region = self.boran_source_region
            ds_config.target_region = self.boran_target_region
            ds_config.default_window_size = self.boran_window_size
            ds_config.default_stride_ratio = self.boran_stride_ratio

        return ds_config
