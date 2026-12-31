"""NumPy reference implementations used for correctness verification and benchmarking."""

from __future__ import annotations

import numpy as np


def matmul_numpy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """NumPy/OpenBLAS float32 matrix multiplication reference."""
    a_arr = np.ascontiguousarray(a, dtype=np.float32)
    b_arr = np.ascontiguousarray(b, dtype=np.float32)
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError(
            f"matmul_numpy expects 2D arrays, got ndim={a_arr.ndim} and ndim={b_arr.ndim}"
        )
    if a_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(
            f"matmul_numpy inner dimensions must match: A is {a_arr.shape}, B is {b_arr.shape}"
        )
    return np.matmul(a_arr, b_arr)
