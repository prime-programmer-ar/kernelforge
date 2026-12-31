"""Tests for the zero-PyTorch mini_inference CNN + MLP engine."""

from __future__ import annotations

import numpy as np

from examples.mini_inference.model import (
    MiniVisionClassifier,
    generate_synthetic_batch,
    run_backend_comparison,
)


def test_mini_inference_backends_equivalent():
    model = MiniVisionClassifier(seed=42)
    batch = generate_synthetic_batch(batch_size=8, seed=99)

    res_numpy = model.forward(batch, backend="numpy")
    res_naive = model.forward(batch, backend="naive")
    res_opt = model.forward(batch, backend="optimized")

    for res in (res_numpy, res_naive, res_opt):
        assert res.probs.shape == (8, 10)
        assert res.probs.dtype == np.float32
        assert np.all(np.isfinite(res.probs))
        np.testing.assert_allclose(res.probs.sum(axis=1), np.ones(8, dtype=np.float32), atol=1e-5)
        assert res.total_ms > 0.0
        assert res.throughput_sps > 0.0

    max_diff_naive = float(np.max(np.abs(res_naive.probs - res_numpy.probs)))
    max_diff_opt = float(np.max(np.abs(res_opt.probs - res_numpy.probs)))
    assert max_diff_naive < 1e-4
    assert max_diff_opt < 1e-4


def test_run_backend_comparison_structure():
    report = run_backend_comparison(batch_size=4, warmup=1, runs=2)
    assert report["batch_size"] == 4
    for backend in ("naive", "optimized", "numpy"):
        entry = report["backends"][backend]
        assert entry["median_ms"] > 0.0
        assert entry["throughput_sps"] > 0.0
        assert entry["max_abs_diff_vs_numpy"] < 1e-4
        assert entry["top1_match_rate"] == 1.0
        assert set(entry["stage_median_ms"].keys()) == {
            "conv1_relu_pool",
            "conv2_relu_gap",
            "layernorm",
            "mlp_head",
            "softmax",
        }
