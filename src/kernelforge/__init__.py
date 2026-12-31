"""kernelforge: CPU-level ML operator optimization in C++20 + OpenMP."""

from __future__ import annotations

from kernelforge._core import (
    build_info,
    matmul_ikj,
    matmul_naive,
    matmul_tiled,
    matmul_tiled_omp,
)
from kernelforge.numpy_ops import matmul_numpy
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
]
