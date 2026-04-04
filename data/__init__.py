"""Data loading and preprocessing for neural signal translation.

This package provides dataset-specific loading, preprocessing, and PyTorch
Dataset classes for all supported NeuroGate datasets.

Modules:
    base        -- Shared utilities (normalization, distributed helpers, enums)
    olfactory   -- Olfactory bulb to piriform cortex (OB/PCx) dataset
    pfc_hpc     -- Prefrontal cortex to hippocampus (PFC/CA1) dataset
    pcx1        -- Continuous OB/PCx recordings with sliding windows
    dandi       -- DANDI 000623 human iEEG movie watching dataset
    ecog        -- Miller ECoG Library inter-region cortical translation
    boran       -- Boran MTL Working Memory depth electrode dataset
"""

# ── base (shared infrastructure) ──────────────────────────────────────────────
from .base import (
    _DATA_DIR,
    _is_primary_rank,
    _print_primary,
    DatasetType,
    ECOG_CHANNEL_SELECTION_STRATEGIES,
    _select_channels,
    NormalizationStats,
    compute_normalization,
    normalize,
    denormalize,
    SAMPLING_RATE_HZ,
    PFC_SAMPLING_RATE_HZ,
    CROP_START,
    CROP_END,
    crop_to_target_torch,
    crop_to_target_np,
    time_axis,
    get_odor_name,
    get_label_name,
    get_data_info,
)

# ── olfactory (OB/PCx) ───────────────────────────────────────────────────────
from .olfactory import (
    DATA_PATH,
    ODOR_CSV_PATH,
    NUM_ODORS,
    load_signals,
    load_odor_labels,
    load_session_ids,
    load_or_create_session_splits,
    extract_window,
    load_or_create_stratified_splits,
    PairedNeuralDataset,
    PairedConditionalDataset,
    prepare_data,
    create_dataloaders,
    create_single_session_dataloader,
)

# ── pfc_hpc (PFC/CA1) ────────────────────────────────────────────────────────
from .pfc_hpc import (
    PFC_DATA_PATH,
    PFC_META_PATH,
    PFC_CHANNELS,
    CA1_CHANNELS,
    PFC_TOTAL_CHANNELS,
    NUM_TRIAL_TYPES,
    load_pfc_signals,
    load_pfc_metadata,
    load_pfc_session_ids,
    load_pfc_rat_ids,
    load_or_create_pfc_stratified_splits,
    load_or_create_pfc_session_splits,
    prepare_pfc_data,
    create_pfc_dataloaders,
    create_pfc_sliding_window_dataloaders,
    SlidingWindowPFCDataset,
    MultiSessionSlidingWindowPFCDataset,
)

# ── pcx1 (continuous OB/PCx) ─────────────────────────────────────────────────
from .pcx1 import (
    list_pcx1_sessions,
    load_pcx1_session_metadata,
    load_pcx1_session,
    load_pcx1_all_sessions,
    ContinuousLFPDataset,
    MultiSessionContinuousDataset,
    create_pcx1_dataloaders,
    get_pcx1_session_splits,
)

# ── dandi (human iEEG) ───────────────────────────────────────────────────────
from .dandi import (
    DANDI_RAW_PATH,
    DANDI_SAMPLING_RATE_HZ,
    list_dandi_nwb_files,
    load_dandi_subject,
    DANDIMovieDataset,
    prepare_dandi_data,
    create_dandi_dataloaders,
)

# ── ecog (Miller ECoG Library) ───────────────────────────────────────────────
from .ecog import (
    _ECOG_DATA_DIR,
    ECOG_SAMPLING_RATE_HZ,
    ECOG_EXPERIMENTS,
    ECOG_BRAIN_LOBES,
    _enumerate_ecog_recordings,
    list_ecog_subjects,
    load_ecog_subject,
    ECoGDataset,
    prepare_ecog_data,
)

# ── boran (MTL depth electrodes) ─────────────────────────────────────────────
from .boran import (
    _BORAN_DATA_DIR,
    BORAN_SAMPLING_RATE_HZ,
    BORAN_MTL_REGIONS,
    list_boran_subjects,
    validate_boran_subject,
    load_boran_subject,
    prepare_boran_data,
)

__all__ = [
    # Base
    "_DATA_DIR", "_is_primary_rank", "_print_primary", "DatasetType",
    "ECOG_CHANNEL_SELECTION_STRATEGIES", "_select_channels",
    "NormalizationStats", "compute_normalization", "normalize", "denormalize",
    "SAMPLING_RATE_HZ", "PFC_SAMPLING_RATE_HZ",
    "CROP_START", "CROP_END", "crop_to_target_torch", "crop_to_target_np", "time_axis",
    "get_odor_name", "get_label_name", "get_data_info",
    # Olfactory
    "DATA_PATH", "ODOR_CSV_PATH", "NUM_ODORS",
    "load_signals", "load_odor_labels", "load_session_ids",
    "load_or_create_session_splits", "extract_window", "load_or_create_stratified_splits",
    "PairedNeuralDataset", "PairedConditionalDataset",
    "prepare_data", "create_dataloaders", "create_single_session_dataloader",
    # PFC/HPC
    "PFC_DATA_PATH", "PFC_META_PATH", "PFC_CHANNELS", "CA1_CHANNELS",
    "PFC_TOTAL_CHANNELS", "NUM_TRIAL_TYPES",
    "load_pfc_signals", "load_pfc_metadata", "load_pfc_session_ids", "load_pfc_rat_ids",
    "load_or_create_pfc_stratified_splits", "load_or_create_pfc_session_splits",
    "prepare_pfc_data", "create_pfc_dataloaders", "create_pfc_sliding_window_dataloaders",
    "SlidingWindowPFCDataset", "MultiSessionSlidingWindowPFCDataset",
    # PCx1
    "list_pcx1_sessions", "load_pcx1_session_metadata",
    "load_pcx1_session", "load_pcx1_all_sessions",
    "ContinuousLFPDataset", "MultiSessionContinuousDataset",
    "create_pcx1_dataloaders", "get_pcx1_session_splits",
    # DANDI
    "DANDI_RAW_PATH", "DANDI_SAMPLING_RATE_HZ",
    "list_dandi_nwb_files", "load_dandi_subject",
    "DANDIMovieDataset", "prepare_dandi_data", "create_dandi_dataloaders",
    # ECoG
    "_ECOG_DATA_DIR", "ECOG_SAMPLING_RATE_HZ", "ECOG_EXPERIMENTS", "ECOG_BRAIN_LOBES",
    "_enumerate_ecog_recordings", "list_ecog_subjects", "load_ecog_subject",
    "ECoGDataset", "prepare_ecog_data",
    # Boran
    "_BORAN_DATA_DIR", "BORAN_SAMPLING_RATE_HZ", "BORAN_MTL_REGIONS",
    "list_boran_subjects", "validate_boran_subject", "load_boran_subject",
    "prepare_boran_data",
]
