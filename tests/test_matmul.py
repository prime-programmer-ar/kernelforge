"""Unit and numerical correctness tests for the matmul optimization ladder."""

from __future__ import annotations

import numpy as np
import pytest

import kernelforge as kf

CPP_MATMUL_FNS = [
    ("naive", lambda a, b: kf.matmul_naive(a, b)),
    ("ikj", lambda a, b: kf.matmul_ikj(a, b)),
    ("tiled_32", lambda a, b: kf.matmul_tiled(a, b, block_size=32)),
    ("tiled_64", lambda a, b: kf.matmul_tiled(a, b, block_size=64)),
    ("tiled_omp_32", lambda a, b: kf.matmul_tiled_omp(a, b, block_size=32)),
    ("tiled_omp_64", lambda a, b: kf.matmul_tiled_omp(a, b, block_size=64)),
]


@pytest.mark.parametrize("name,fn", CPP_MATMUL_FNS)
@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((1, 1), (1, 1)),
        ((8, 8), (8, 8)),
        ((64, 64), (64, 64)),
        ((17, 31), (31, 13)),
        ((137, 251), (251, 97)),  # Prime / non-multiple-of-block-size edge case
        ((65, 129), (129, 63)),
    ],
)
def test_matmul_matches_numpy(name, fn, shape_a, shape_b):
    rng = np.random.default_rng(42)
    a = rng.standard_normal(shape_a, dtype=np.float32)
    b = rng.standard_normal(shape_b, dtype=np.float32)

    expected = np.matmul(a, b)
    actual = fn(a, b)

    assert actual.dtype == np.float32
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)


def test_matmul_python_matches_numpy():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((19, 23), dtype=np.float32)
    b = rng.standard_normal((23, 17), dtype=np.float32)

    expected = np.matmul(a, b)
    actual = kf.matmul_python(a, b)

    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("block_size", [1, 7, 16, 32, 64, 128])
def test_matmul_tiled_various_block_sizes(block_size):
    rng = np.random.default_rng(123)
    a = rng.standard_normal((73, 89), dtype=np.float32)
    b = rng.standard_normal((89, 67), dtype=np.float32)
    expected = np.matmul(a, b)

    np.testing.assert_allclose(
        kf.matmul_tiled(a, b, block_size=block_size), expected, rtol=1e-4, atol=1e-3
    )
    np.testing.assert_allclose(
        kf.matmul_tiled_omp(a, b, block_size=block_size), expected, rtol=1e-4, atol=1e-3
    )


def test_matmul_forcecast_non_contiguous_and_float64():
    rng = np.random.default_rng(99)
    a = np.asfortranarray(rng.standard_normal((32, 24)).astype(np.float64))
    b = rng.standard_normal((24, 16)).astype(np.float64)

    expected = np.matmul(a.astype(np.float32), b.astype(np.float32))
    actual = kf.matmul_tiled_omp(a, b)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)


def test_matmul_validation_errors():
    a = np.zeros((4, 5), dtype=np.float32)
    b_bad_inner = np.zeros((6, 4), dtype=np.float32)
    b_1d = np.zeros((5,), dtype=np.float32)
    b_ok = np.zeros((5, 3), dtype=np.float32)

    for fn in (
        kf.matmul_python,
        kf.matmul_naive,
        kf.matmul_ikj,
        kf.matmul_tiled,
        kf.matmul_tiled_omp,
    ):
        with pytest.raises(ValueError):
            fn(a, b_bad_inner)
        with pytest.raises(ValueError):
            fn(a, b_1d)

    with pytest.raises(ValueError):
        kf.matmul_tiled(a, b_ok, block_size=0)
    with pytest.raises(ValueError):
        kf.matmul_tiled_omp(a, b_ok, block_size=-16)


def test_build_info():
    info = kf.build_info()
    assert isinstance(info["openmp_enabled"], bool)
    assert isinstance(info["max_threads"], int) and info["max_threads"] >= 1
    assert info["cxx_standard"] == "C++20"
    assert len(info["compiler"]) > 0
