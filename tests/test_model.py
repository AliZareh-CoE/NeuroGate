"""Tests for NeuroGate model architecture."""
from __future__ import annotations

import warnings

import pytest
import torch

from production.model import (
    NeuroGate,
    NeuroGateOutput,
    SpectroTemporalEncoder,
    NoiseAugmentor,
    get_activation,
    FiLM,
    MODEL_VERSION,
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
            cond_mode="film_gated", emb_dim=32, n_downsample=2,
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

    def test_residual_mode_none(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64, residual_mode="none")
        model.eval()
        x = torch.randn(2, 8, 2048)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 8, 2048)

    def test_residual_mode_learned_asymmetric(self):
        model = NeuroGate(in_channels=16, out_channels=8, base=64, residual_mode="learned")
        model.eval()
        x = torch.randn(2, 16, 2048)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (2, 8, 2048)

    def test_forward_identity(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64)
        model.eval()
        x = torch.randn(2, 8, 2048)
        with torch.no_grad():
            y = model.forward_identity(x)
        assert y.shape == (2, 8, 2048)

    def test_forward_identity_asymmetric(self):
        model = NeuroGate(in_channels=16, out_channels=8, base=64)
        model.eval()
        x = torch.randn(2, 16, 2048)
        with torch.no_grad():
            y = model.forward_identity(x)
        assert y.shape == (2, 8, 2048)

    def test_bottleneck_output_namedtuple(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64)
        model.eval()
        x = torch.randn(2, 8, 2048)
        with torch.no_grad():
            result = model(x, return_bottleneck=True)
        assert isinstance(result, NeuroGateOutput)
        assert result.output.shape == (2, 8, 2048)
        assert result.bottleneck.shape[0] == 2

    def test_bottleneck_unpacking(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64)
        model.eval()
        x = torch.randn(2, 8, 2048)
        with torch.no_grad():
            output, bottleneck = model(x, return_bottleneck=True)
        assert output.shape == (2, 8, 2048)

    def test_plain_tensor_when_no_bottleneck(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64)
        model.eval()
        x = torch.randn(2, 8, 2048)
        with torch.no_grad():
            y = model(x)
        assert isinstance(y, torch.Tensor)
        assert not isinstance(y, tuple)

    def test_session_normalization(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64)
        model.eval()
        x = torch.randn(2, 8, 2048)
        session_mean = torch.zeros(1, 8, 1)
        session_std = torch.ones(1, 8, 1)
        with torch.no_grad():
            y = model(x, session_mean=session_mean, session_std=session_std)
        assert y.shape == (2, 8, 2048)

    def test_bottleneck_film(self):
        model = NeuroGate(
            in_channels=8, out_channels=8, base=64,
            bottleneck_use_film=True, emb_dim=32,
        )
        model.eval()
        x = torch.randn(2, 8, 2048)
        cond = torch.randn(2, 32)
        with torch.no_grad():
            y = model(x, cond_emb=cond)
        assert y.shape == (2, 8, 2048)
        assert hasattr(model, "mid_film")

    def test_repr(self):
        model = NeuroGate(in_channels=8, out_channels=4, base=64)
        r = repr(model)
        assert "in=8" in r
        assert "out=4" in r
        assert "base=64" in r

    def test_model_version(self):
        assert MODEL_VERSION == "1.0.0"

    def test_state_dict_keys_preserved(self):
        """Verify checkpoint-critical key patterns are present."""
        model = NeuroGate(in_channels=8, out_channels=8, base=64, n_conditions=3)
        keys = set(model.state_dict().keys())
        # Must have these prefixes
        assert any(k.startswith("inc.") for k in keys)
        assert any(k.startswith("encoders.") for k in keys)
        assert any(k.startswith("decoders.") for k in keys)
        assert any(k.startswith("mid.") for k in keys)
        assert any(k.startswith("outc.") for k in keys)
        assert "embed.weight" in keys  # n_conditions > 0

    def test_state_dict_no_embed_when_no_conditions(self):
        model = NeuroGate(in_channels=8, out_channels=8, base=64, n_conditions=0)
        keys = set(model.state_dict().keys())
        assert "embed.weight" not in keys

    def test_load_state_dict_migration(self):
        """Test that old checkpoint with embed.weight loads into model with n_conditions=0."""
        old_model = NeuroGate(in_channels=8, out_channels=8, base=64, n_conditions=3)
        old_state = old_model.state_dict()
        assert "embed.weight" in old_state

        new_model = NeuroGate(in_channels=8, out_channels=8, base=64, n_conditions=0)
        # Should warn but not crash
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            new_model.load_state_dict_with_migration(old_state)
            migration_warnings = [x for x in w if "embed" in str(x.message).lower()]
            assert len(migration_warnings) > 0


class TestLegacyCompat:
    """Tests for backward compatibility with old API."""

    def test_n_odors_accepted_with_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = NeuroGate(in_channels=8, out_channels=8, base=64, n_odors=7)
            future_warnings = [x for x in w if issubclass(x.category, FutureWarning)]
            assert any("n_odors" in str(x.message) for x in future_warnings)
        # Should have created embed with 7 conditions
        assert model.embed is not None

    def test_dead_params_accepted_with_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            NeuroGate(8, 8, base=64, use_attention=True, attention_type="none",
                      n_heads=4, conv_type="modern")
            future_warnings = [x for x in w if issubclass(x.category, FutureWarning)]
            assert len(future_warnings) >= 3

    def test_unknown_param_raises(self):
        with pytest.raises(TypeError, match="Unknown keyword"):
            NeuroGate(8, 8, base=64, totally_fake_param=True)

    def test_cross_attn_gated_maps_to_film_gated(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = NeuroGate(8, 8, base=64, cond_mode="cross_attn_gated")
            depr_warnings = [x for x in w if "cross_attn_gated" in str(x.message)]
            assert len(depr_warnings) >= 1
        assert model.cond_mode == "film_gated"

    def test_condition_ids_replaces_odor_ids(self):
        model = NeuroGate(8, 8, base=64, n_conditions=3)
        model.eval()
        x = torch.randn(2, 8, 1024)
        ids = torch.tensor([0, 1])
        with torch.no_grad():
            y = model(x, condition_ids=ids)
        assert y.shape == (2, 8, 1024)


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

    def test_cond_emb_replaces_odor_emb(self):
        enc = SpectroTemporalEncoder(in_channels=8, emb_dim=64)
        enc.eval()
        x = torch.randn(2, 8, 2048)
        ext = torch.randn(2, 64)
        with torch.no_grad():
            emb = enc(x, cond_emb=ext)
        assert emb.shape == (2, 64)

    def test_custom_sample_rate_and_max_freq(self):
        enc = SpectroTemporalEncoder(
            in_channels=8, emb_dim=32,
            sample_rate=250.0, max_freq=125.0,
        )
        enc.eval()
        x = torch.randn(2, 8, 1000)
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
        assert not torch.equal(x, y)

    def test_eval_mode_passthrough(self):
        aug = NoiseAugmentor(gaussian_std=0.5, prob=1.0)
        aug.eval()
        x = torch.randn(4, 8, 1000)
        y = aug(x)
        torch.testing.assert_close(x, y)

    def test_per_channel_noise_scaling(self):
        """Verify noise is scaled per-channel, not globally."""
        aug = NoiseAugmentor(gaussian_std=0.5, prob=1.0)
        aug.train()
        # Channel 0 has 10x amplitude of channel 1
        x = torch.randn(4, 2, 1000)
        x[:, 0] *= 10.0
        y = aug(x)
        # Noise on channel 0 should be ~10x larger than channel 1
        noise = (y - x).abs()
        ratio = noise[:, 0].mean() / noise[:, 1].mean()
        assert ratio > 3.0  # Should be ~10, allow margin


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

    def test_no_inplace(self):
        """Verify activations don't modify input in-place."""
        for name in ["relu", "leaky_relu", "silu", "mish"]:
            act = get_activation(name)
            x = torch.randn(2, 4)
            x_orig = x.clone()
            _ = act(x)
            torch.testing.assert_close(x, x_orig)
