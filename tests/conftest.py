"""CPU-only regression tests (no GPU, no model weights). Run: .venv/bin/python -m pytest tests -q"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_num_threads(4)   # shared machine: keep the test run small


@pytest.fixture
def hs():
    """A small cache-like tensor [T, L, K, C] with channel outliers and step-to-step correlation (like DiT states)."""
    g = torch.Generator().manual_seed(0)
    T, L, K, C = 4, 7, 24, 128          # K = 24 = token count of tests/test_cache_merge.CFG
    base = torch.randn(1, L, K, C, generator=g) * (1 + 5 * (torch.rand(1, 1, 1, C, generator=g) > 0.95))
    drift = torch.randn(T, L, K, C, generator=g).cumsum(0) * 0.1
    return (base + drift).to(torch.bfloat16)


@pytest.fixture
def hs_uncond(hs):
    g = torch.Generator().manual_seed(1)
    return (hs.float() + 0.05 * torch.randn(hs.shape, generator=g)).to(torch.bfloat16)
