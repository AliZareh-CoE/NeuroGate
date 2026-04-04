"""Tests for dataset and production configuration."""
from __future__ import annotations

import pytest

from production.config import (
    DatasetConfig,
    ProductionConfig,
    DATASET_CONFIGS,
    get_dataset_config,
)


class TestDatasetConfig:
    """Tests for DatasetConfig and DATASET_CONFIGS registry."""

    def test_all_datasets_registered(self):
        expected = {
            "olfactory", "pfc_hpc", "dandi_movie", "pcx1", "ecog", "boran_mtl",
            "pcx1_ob_inregion", "pcx1_pcx_inregion", "pfc_pfc_inregion", "pfc_ca1_inregion",
        }
        assert set(DATASET_CONFIGS.keys()) == expected

    @pytest.mark.parametrize("name", list(DATASET_CONFIGS.keys()))
    def test_dataset_config_fields(self, name):
        cfg = DATASET_CONFIGS[name]
        assert isinstance(cfg, DatasetConfig)
        assert cfg.name == name
        assert cfg.description
        assert cfg.session_type in ("session", "subject")
        assert isinstance(cfg.in_channels, int)
        assert isinstance(cfg.out_channels, int)
        assert cfg.sampling_rate > 0
        assert cfg.source_region
        assert cfg.target_region

    @pytest.mark.parametrize("name", list(DATASET_CONFIGS.keys()))
    def test_get_dataset_config_returns_copy(self, name):
        cfg1 = get_dataset_config(name)
        cfg2 = get_dataset_config(name)
        assert cfg1.name == cfg2.name
        cfg1.description = "modified"
        assert cfg2.description != "modified"

    def test_get_dataset_config_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            get_dataset_config("nonexistent")

    def test_session_types(self):
        session_based = {"olfactory", "pfc_hpc", "pcx1", "pcx1_ob_inregion",
                         "pcx1_pcx_inregion", "pfc_pfc_inregion", "pfc_ca1_inregion"}
        subject_based = {"dandi_movie", "ecog", "boran_mtl"}
        for name, cfg in DATASET_CONFIGS.items():
            if name in session_based:
                assert cfg.session_type == "session", f"{name} should be session-based"
            elif name in subject_based:
                assert cfg.session_type == "subject", f"{name} should be subject-based"


class TestProductionConfig:
    """Tests for ProductionConfig."""

    def test_default_config(self):
        cfg = ProductionConfig()
        assert cfg.dataset == "olfactory"
        assert cfg.epochs == 80
        assert cfg.batch_size == 64
        assert cfg.learning_rate == 1e-3
        assert cfg.seed == 42

    def test_override_params(self):
        cfg = ProductionConfig(dataset="pfc_hpc", epochs=10, batch_size=32)
        assert cfg.dataset == "pfc_hpc"
        assert cfg.epochs == 10
        assert cfg.batch_size == 32

    def test_unknown_dataset_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            ProductionConfig(dataset="nonexistent")

    @pytest.mark.parametrize("name", list(DATASET_CONFIGS.keys()))
    def test_get_dataset_config_method(self, name):
        cfg = ProductionConfig(dataset=name)
        ds_cfg = cfg.get_dataset_config()
        assert isinstance(ds_cfg, DatasetConfig)
        assert ds_cfg.name == name

    def test_pfc_reverse_swaps_channels(self):
        cfg = ProductionConfig(dataset="pfc_hpc", pfc_reverse=True)
        ds_cfg = cfg.get_dataset_config()
        assert ds_cfg.source_region == "CA1"
        assert ds_cfg.target_region == "PFC"
        assert ds_cfg.in_channels == 32
        assert ds_cfg.out_channels == 64

    def test_dandi_region_override(self):
        cfg = ProductionConfig(
            dataset="dandi_movie",
            dandi_source_region="medial_frontal_cortex",
            dandi_target_region="amygdala",
        )
        ds_cfg = cfg.get_dataset_config()
        assert ds_cfg.source_region == "medial_frontal_cortex"
        assert ds_cfg.target_region == "amygdala"
