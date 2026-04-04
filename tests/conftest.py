"""Shared fixtures for NeuroGate tests."""
from __future__ import annotations

import numpy as np
import pytest
import torch


@pytest.fixture
def rng():
    """Reproducible numpy random generator."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_signals(rng):
    """Sample 2-region neural signals: (channels, time)."""
    return {
        "source": rng.standard_normal((8, 5000)).astype(np.float32),
        "target": rng.standard_normal((8, 5000)).astype(np.float32),
    }


@pytest.fixture
def sample_batch():
    """Sample torch batch for model testing."""
    B, C, T = 4, 8, 5000
    return torch.randn(B, C, T)
