"""Tests for NeuroGate model architecture."""
from __future__ import annotations

import pytest
import torch

from production.model import (
    NeuroGate,
    SpectroTemporalEncoder,
    NoiseAugmentor,
    get_activation,
    FiLM,
    ModernConvBlock,
)


class TestNeuroGate:
    """Tests for NeuroGate model forward pass."""

    def test_default_forward(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64, n_downsample=2)
        model.eval()
        x = torch.randn(2, 8, 5000)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 8, 5000)

    def test_asymmetric_channels(self):
        model = NeuroGate(in_channels=32, out_channels=16, base=64, n_downsample=2)
        model.eval()
        x = torch.randn(2, 32, 5000)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 16, 5000)

    def test_single_channel(self):
        model = NeuroGate(in_channels=1, out_channels=1, base=32, n_downsample=1)
        model.eval()
        x = torch.randn(2, 1, 1024)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 1, 1024)

    def test_with_conditioning(self):
        model = NeuroGate(
            in_channels=8, out_channels=8, base=64,
            cond_mode="cross_attn_gated", emb_dim=32, n_downsample=2,
        )
        model.eval()
        x = torch.randn(2, 8, 5000)
        cond = torch.randn(2, 32)
        with torch.no_grad():
            y = model(x, cond_emb=cond)
        assert y.shape == (2, 8, 5000)

    def test_no_conditioning(self):
        model = NeuroGate(
            in_channels=8, out_channels=8, base=64,
            cond_mode="none", n_downsample=2,
        )
        model.eval()
        x = torch.randn(2, 8, 2048)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 8, 2048)

    def test_output_deterministic_in_eval(self):
        model = NeuroGate(in_channels=4, out_channels=4, base=32, n_downsample=1)
        model.eval()
        x = torch.randn(2, 4, 1024)
        with torch.no_grad():
            y1 = model(x)
            y2 = model(x)
        torch.testing.assert_close(y1, y2)


class TestSpectroTemporalEncoder:
    """Tests for SpectroTemporalEncoder conditioning model."""

    def test_forward(self):
        enc = SpectroTemporalEncoder(in_channels=8, emb_dim=64)
        enc.eval()
        x = torch.randn(2, 8, 5000)
        with torch.no_grad():
            emb = enc(x)
        assert emb.shape == (2, 64)

    def test_different_channel_counts(self):
        for ch in [1, 4, 32]:
            enc = SpectroTemporalEncoder(in_channels=ch, emb_dim=32)
            enc.eval()
            x = torch.randn(2, ch, 2048)
            with torch.no_grad():
                emb = enc(x)
            assert emb.shape == (2, 32)


class TestNoiseAugmentor:
    """Tests for NoiseAugmentor."""

    def test_train_mode_modifies(self):
        aug = NoiseAugmentor(gaussian_std=0.5, prob=1.0)
        aug.train()
        x = torch.randn(4, 8, 1000)
        y = aug(x)
        assert y.shape == x.shape
        # With prob=1.0 and high noise, output should differ
        assert not torch.equal(x, y)

    def test_eval_mode_passthrough(self):
        aug = NoiseAugmentor(gaussian_std=0.5, prob=1.0)
        aug.eval()
        x = torch.randn(4, 8, 1000)
        y = aug(x)
        torch.testing.assert_close(x, y)


class TestGetActivation:
    """Tests for activation function factory."""

    @pytest.mark.parametrize("name", ["relu", "leaky_relu", "gelu", "silu", "mish"])
    def test_valid_activations(self, name):
        act = get_activation(name)
        x = torch.randn(2, 4)
        y = act(x)
        assert y.shape == x.shape

    def test_unknown_activation_raises(self):
        with pytest.raises(ValueError, match="Unknown activation"):
            get_activation("nonexistent")
