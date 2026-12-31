"""kernelforge: CPU-level ML operator optimization in C++20 + OpenMP."""

from __future__ import annotations

from kernelforge._core import (
    build_info,
    conv2d_direct,
    conv2d_im2col_omp,
    layernorm_fused_omp,
    layernorm_unfused,
    matmul_ikj,
    matmul_naive,
    matmul_tiled,
    matmul_tiled_omp,
    softmax_fused_omp,
    softmax_unfused,
)
from kernelforge.numpy_ops import (
    conv2d_numpy,
    layernorm_numpy,
    matmul_numpy,
    softmax_numpy,
)
from kernelforge.python_ops import matmul_python

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "build_info",
    "matmul_python",
    "matmul_naive",
    "matmul_ikj",
    "matmul_tiled",
    "matmul_tiled_omp",
    "matmul_numpy",
    "softmax_unfused",
    "softmax_fused_omp",
    "softmax_numpy",
    "layernorm_unfused",
    "layernorm_fused_omp",
    "layernorm_numpy",
    "conv2d_direct",
    "conv2d_im2col_omp",
    "conv2d_numpy",
]
