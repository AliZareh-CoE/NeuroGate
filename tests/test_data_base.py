"""Tests for data.base shared utilities."""
from __future__ import annotations

import json
import numpy as np
import pytest

from production.data.base import (
    _select_channels,
    NormalizationStats,
    compute_normalization,
    normalize,
    denormalize,
    DatasetType,
    crop_to_target_torch,
    crop_to_target_np,
    CROP_START,
    CROP_END,
)


class TestNormalizationStats:
    """Tests for NormalizationStats save/load round-trip."""

    def test_round_trip(self, tmp_path, rng):
        mean = rng.standard_normal(8).astype(np.float32)
        std = np.abs(rng.standard_normal(8)).astype(np.float32) + 0.1
        stats = NormalizationStats(mean=mean, std=std)

        path = tmp_path / "stats.json"
        stats.save(path)
        loaded = NormalizationStats.load(path)

        np.testing.assert_allclose(loaded.mean, mean, atol=1e-6)
        np.testing.assert_allclose(loaded.std, std, atol=1e-6)

    def test_save_creates_valid_json(self, tmp_path):
        stats = NormalizationStats(
            mean=np.array([1.0, 2.0], dtype=np.float32),
            std=np.array([0.5, 1.5], dtype=np.float32),
        )
        path = tmp_path / "stats.json"
        stats.save(path)
        data = json.loads(path.read_text())
        assert "mean" in data
        assert "std" in data


class TestComputeNormalization:
    """Tests for z-score normalization functions."""

    def test_3d_array(self, rng):
        # (samples, channels, time) — keepdims=True gives (1, C, 1)
        data = rng.standard_normal((100, 8, 5000)).astype(np.float32) * 3 + 2
        train_idx = np.arange(80)
        stats = compute_normalization(data, train_idx)
        assert stats.mean.shape == (1, 8, 1)
        assert stats.std.shape == (1, 8, 1)

    def test_normalize_denormalize_roundtrip(self, rng):
        data = rng.standard_normal((50, 4, 1000)).astype(np.float32) * 5 + 3
        train_idx = np.arange(40)
        stats = compute_normalization(data, train_idx)
        normed = normalize(data, stats)
        recovered = denormalize(normed, stats)
        np.testing.assert_allclose(recovered, data, atol=1e-4)


class TestSelectChannels:
    """Tests for channel selection strategies."""

    def test_no_selection_needed(self, rng):
        data = rng.standard_normal((4, 1000)).astype(np.float32)
        result = _select_channels(data, n_keep=4)
        assert result.shape == (4, 1000)

    def test_fewer_channels_than_requested(self, rng):
        data = rng.standard_normal((3, 1000)).astype(np.float32)
        result = _select_channels(data, n_keep=5)
        assert result.shape == (3, 1000)

    def test_evenly_spaced(self, rng):
        data = rng.standard_normal((16, 1000)).astype(np.float32)
        result = _select_channels(data, n_keep=4, strategy="evenly_spaced")
        assert result.shape == (4, 1000)

    def test_variance(self, rng):
        data = rng.standard_normal((16, 1000)).astype(np.float32)
        # Make some channels high-variance
        data[0] *= 10
        data[5] *= 10
        result = _select_channels(data, n_keep=2, strategy="variance")
        assert result.shape == (2, 1000)

    def test_first(self, rng):
        data = rng.standard_normal((16, 1000)).astype(np.float32)
        result = _select_channels(data, n_keep=4, strategy="first")
        assert result.shape == (4, 1000)
        np.testing.assert_array_equal(result, data[:4])

    def test_spatial_coverage_with_locs(self, rng):
        data = rng.standard_normal((16, 1000)).astype(np.float32)
        locs = rng.standard_normal((16, 3)).astype(np.float64)
        result = _select_channels(data, n_keep=4, strategy="spatial_coverage", locs=locs)
        assert result.shape == (4, 1000)

    def test_spatial_coverage_fallback_without_locs(self, rng):
        data = rng.standard_normal((16, 1000)).astype(np.float32)
        result = _select_channels(data, n_keep=4, strategy="spatial_coverage")
        assert result.shape == (4, 1000)

    def test_unknown_strategy_raises(self, rng):
        data = rng.standard_normal((16, 1000)).astype(np.float32)
        with pytest.raises(ValueError, match="Unknown channel selection"):
            _select_channels(data, n_keep=4, strategy="nonexistent")


class TestDatasetType:
    """Tests for DatasetType enum."""

    def test_values(self):
        assert DatasetType.OLFACTORY.value == "olfactory"
        assert DatasetType.PFC_HPC.value == "pfc_hpc"
        assert DatasetType.DANDI_MOVIE.value == "dandi_movie"
        assert DatasetType.ECOG.value == "ecog"
        assert DatasetType.BORAN_MTL.value == "boran_mtl"


class TestCropping:
    """Tests for crop_to_target functions."""

    def test_crop_constants_valid(self):
        assert CROP_START >= 0
        assert CROP_END > CROP_START

    def test_crop_to_target_np(self, rng):
        data = rng.standard_normal((4, 8, 5000)).astype(np.float32)
        cropped = crop_to_target_np(data)
        assert cropped.shape[-1] == CROP_END - CROP_START

    def test_crop_to_target_torch(self):
        import torch
        data = torch.randn(4, 8, 5000)
        cropped = crop_to_target_torch(data)
        assert cropped.shape[-1] == CROP_END - CROP_START
