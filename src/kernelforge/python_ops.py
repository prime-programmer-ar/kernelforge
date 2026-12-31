"""Pure Python reference operators for baseline comparison."""

from __future__ import annotations

import numpy as np


def matmul_python(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pure Python triple-nested loop matrix multiplication (baseline).

    Demonstrates CPython interpreter dispatch, bytecode loop overhead, and
    boxed float object allocation compared to compiled C++ kernels.
    """
    a_arr = np.ascontiguousarray(a, dtype=np.float32)
    b_arr = np.ascontiguousarray(b, dtype=np.float32)

    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError(
            f"matmul_python expects 2D arrays, got ndim={a_arr.ndim} and ndim={b_arr.ndim}"
        )
    m, k = a_arr.shape
    k_b, n = b_arr.shape
    if k != k_b:
        raise ValueError(
            f"matmul_python inner dimensions must match: A is {(m, k)}, B is {(k_b, n)}"
        )

    a_list = a_arr.tolist()
    b_list = b_arr.tolist()
    out = [[0.0] * n for _ in range(m)]

    for i in range(m):
        a_row = a_list[i]
        out_row = out[i]
        for k_idx in range(k):
            a_ik = a_row[k_idx]
            b_row = b_list[k_idx]
            for j in range(n):
                out_row[j] += a_ik * b_row[j]

    return np.asarray(out, dtype=np.float32)
