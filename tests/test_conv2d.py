"""Unit and numerical correctness tests for direct and im2col+OpenMP 2D convolution."""

from __future__ import annotations

import numpy as np
import pytest

import kernelforge as kf


@pytest.mark.parametrize(
    "n,c_in,h,w,c_out,kh,kw,stride,padding,use_bias",
    [
        (1, 1, 8, 8, 4, 3, 3, 1, 0, False),
        (2, 3, 14, 14, 8, 3, 3, 1, 1, True),
        (4, 16, 14, 14, 32, 3, 3, 1, 1, True),
        (2, 3, 15, 19, 5, 3, 5, 2, 1, True),  # Non-square input & kernel, stride 2
        (1, 4, 7, 7, 6, 1, 1, 1, 0, True),  # 1x1 pointwise convolution
        (2, 2, 11, 13, 3, 5, 5, 2, 2, False),
    ],
)
def test_conv2d_matches_numpy(n, c_in, h, w, c_out, kh, kw, stride, padding, use_bias):
    rng = np.random.default_rng(303)
    x = rng.standard_normal((n, c_in, h, w), dtype=np.float32)
    weight = rng.standard_normal((c_out, c_in, kh, kw), dtype=np.float32)
    bias = rng.standard_normal((c_out,), dtype=np.float32) if use_bias else None

    expected = kf.conv2d_numpy(x, weight, bias=bias, stride=stride, padding=padding)
    out_direct = kf.conv2d_direct(x, weight, bias=bias, stride=stride, padding=padding)
    out_im2col = kf.conv2d_im2col_omp(x, weight, bias=bias, stride=stride, padding=padding)

    assert out_direct.shape == expected.shape
    assert out_im2col.shape == expected.shape
    np.testing.assert_allclose(out_direct, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out_im2col, expected, rtol=1e-4, atol=1e-4)


def test_conv2d_validation_errors():
    x = np.zeros((2, 3, 8, 8), dtype=np.float32)
    w = np.zeros((4, 3, 3, 3), dtype=np.float32)
    w_bad_c = np.zeros((4, 2, 3, 3), dtype=np.float32)
    w_too_big = np.zeros((4, 3, 11, 11), dtype=np.float32)
    b_bad = np.zeros((5,), dtype=np.float32)

    for fn in (kf.conv2d_direct, kf.conv2d_im2col_omp):
        with pytest.raises(ValueError):
            fn(x[0], w)  # 3D input
        with pytest.raises(ValueError):
            fn(x, w_bad_c)  # Channel mismatch
        with pytest.raises(ValueError):
            fn(x, w_too_big)  # Kernel > input
        with pytest.raises(ValueError):
            fn(x, w, bias=b_bad)
        with pytest.raises(ValueError):
            fn(x, w, stride=0)
        with pytest.raises(ValueError):
            fn(x, w, padding=-1)
