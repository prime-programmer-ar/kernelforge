"""Unit and numerical stability tests for fused/unfused Softmax and LayerNorm."""

from __future__ import annotations

import numpy as np
import pytest

import kernelforge as kf


@pytest.mark.parametrize("shape", [(1, 1), (1, 17), (16, 64), (137, 251), (512, 1024)])
def test_softmax_matches_numpy(shape):
    rng = np.random.default_rng(101)
    x = rng.standard_normal(shape, dtype=np.float32)

    expected = kf.softmax_numpy(x)
    out_unfused = kf.softmax_unfused(x)
    out_fused = kf.softmax_fused_omp(x)

    assert out_unfused.dtype == np.float32
    assert out_fused.dtype == np.float32
    np.testing.assert_allclose(out_unfused, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out_fused, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        out_fused.sum(axis=1), np.ones(shape[0], dtype=np.float32), atol=1e-5
    )


def test_softmax_numerical_stability_large_logits():
    x = np.array(
        [[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]],
        dtype=np.float32,
    )
    expected = kf.softmax_numpy(x)
    for fn in (kf.softmax_unfused, kf.softmax_fused_omp):
        out = fn(x)
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(1, 1), (1, 19), (32, 64), (137, 251), (512, 1024)])
def test_layernorm_matches_numpy(shape):
    rng = np.random.default_rng(202)
    x = rng.standard_normal(shape, dtype=np.float32) * 3.0 + 5.0
    gamma = rng.uniform(0.5, 2.0, size=shape[1]).astype(np.float32)
    beta = rng.uniform(-1.0, 1.0, size=shape[1]).astype(np.float32)

    expected = kf.layernorm_numpy(x, gamma, beta, eps=1e-5)
    out_unfused = kf.layernorm_unfused(x, gamma, beta, eps=1e-5)
    out_fused = kf.layernorm_fused_omp(x, gamma, beta, eps=1e-5)

    assert out_unfused.dtype == np.float32
    assert out_fused.dtype == np.float32
    np.testing.assert_allclose(out_unfused, expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(out_fused, expected, rtol=1e-4, atol=1e-5)


def test_layernorm_constant_rows():
    x = np.full((8, 64), 42.0, dtype=np.float32)
    gamma = np.ones(64, dtype=np.float32)
    beta = np.full(64, 0.25, dtype=np.float32)

    for fn in (kf.layernorm_unfused, kf.layernorm_fused_omp):
        out = fn(x, gamma, beta, eps=1e-5)
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out, np.full_like(x, 0.25), atol=1e-5)


def test_fused_ops_validation():
    x_1d = np.ones((8,), dtype=np.float32)
    x_2d = np.ones((4, 8), dtype=np.float32)
    g_ok = np.ones((8,), dtype=np.float32)
    g_bad = np.ones((7,), dtype=np.float32)

    for fn in (kf.softmax_unfused, kf.softmax_fused_omp):
        with pytest.raises(ValueError):
            fn(x_1d)

    for fn in (kf.layernorm_unfused, kf.layernorm_fused_omp):
        with pytest.raises(ValueError):
            fn(x_1d, g_ok, g_ok)
        with pytest.raises(ValueError):
            fn(x_2d, g_bad, g_ok)
        with pytest.raises(ValueError):
            fn(x_2d, g_ok, g_ok, eps=0.0)
