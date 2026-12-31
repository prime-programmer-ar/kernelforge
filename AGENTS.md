# AGENTS.md — Engineering Standards for `kernelforge`

This document defines the architecture, coding standards, verification gates, and workflow rules for contributors and coding agents working on **kernelforge**.

## 1. Project Mission
`kernelforge` is a CPU performance-engineering portfolio repository demonstrating how hand-written C++20 + OpenMP ML kernels exposed to Python via zero-copy `pybind11` bindings close the gap between Pure Python and OpenBLAS/NumPy—backed by reproducible benchmarks, publication-grade figures, plain-English explanations, and a real zero-PyTorch CPU inference engine.

## 2. Repository Layout
```text
kernelforge/
├── AGENTS.md                       # Contributor & agent workflow rules
├── README.md                       # Recruiter-ready overview, scorecard & embedded figures
├── pyproject.toml                  # PEP 517 scikit-build-core + uv project config
├── CMakeLists.txt                  # C++20, -O3 -march=native, optional OpenMP, pybind11
├── .gitignore
├── .github/workflows/ci.yml        # Build, pytest, ruff, offline plot verification
├── cpp/
│   ├── include/kernelforge/        # Modular C++20 kernel headers
│   │   ├── matmul.hpp
│   │   ├── fused_ops.hpp
│   │   └── conv2d.hpp
│   └── src/
│       └── bindings.cpp            # Zero-copy pybind11 module (_core)
├── src/kernelforge/
│   ├── __init__.py                 # Public Python API re-exports
│   ├── python_ops.py               # Pure Python reference ops (e.g., matmul_python)
│   ├── numpy_ops.py                # NumPy reference ops (softmax, layernorm, conv2d)
│   ├── benchmarks.py               # Benchmark runners & hardware env capture
│   ├── plotting.py                 # 300 DPI publication-grade matplotlib figures
│   └── cli.py                      # Typer + Rich CLI (info, bench, plot, demo)
├── examples/mini_inference/
│   ├── __init__.py
│   ├── model.py                    # 2-Layer Vision CNN + MLP Classifier (3 backends)
│   └── run_demo.py                 # Standalone entrypoint (also invoked by `kernelforge demo`)
├── tests/
│   ├── test_matmul.py
│   ├── test_fused_ops.py
│   ├── test_conv2d.py
│   ├── test_mini_inference.py
│   └── test_cli_and_plots.py
├── benchmarks/
│   ├── results/                    # Committed raw JSONs + env.json
│   └── figures/                    # Generated 300 DPI PNGs (01..05)
└── docs/
    ├── SPEC.md                     # Technical specification & API contracts
    └── DEEP_DIVE.md                # Plain-English hardware optimization guide
```

## 3. Core Engineering Standards

### C++20 & `pybind11`
- **Zero-copy NumPy inputs:** Accept contiguous `float32` arrays via `pybind11::array_t<float, pybind11::array::c_style | pybind11::array::forcecast>`.
- **Validation first:** Validate rank, shape compatibility, positive `block_size`/`stride`, and non-negative `padding` before entering compute loops. Raise `pybind11::value_error` (Python `ValueError`) with clear dimension details.
- **GIL discipline:** Extract raw pointers and dimensions while holding the GIL, then acquire `pybind11::gil_scoped_release` around C++ compute loops.
- **OpenMP portability:** Guard all OpenMP pragmas and `<omp.h>` calls with `#ifdef _OPENMP` so builds succeed cleanly even without OpenMP.
- **Educational comments:** Place a concise comment immediately above every hot loop explaining the specific hardware bottleneck targeted (cache-line reuse, L1/L2 blocking, thread scheduling, RAM round-trip elimination, or lowering to GEMM).

### Python & Packaging
- Managed with `uv` (`requires-python >= 3.11`) and `scikit-build-core` (`pybind11 >= 3.0`).
- Keep `src/kernelforge/` cleanly typed and formatted to pass `ruff check .`.
- Pure Python `matmul_python` must be clearly capped in benchmarks (e.g., `N <= 128`) so runs never hang.

### Correctness & Testing
- Every C++ operator must be verified against NumPy across:
  - Standard square sizes.
  - Non-square shapes (e.g., `(17, 31) @ (31, 13)`).
  - Non-multiple-of-block-size prime/odd dimensions (e.g., `137×251`).
  - Boundary shapes (`1×1`, single-row, single-channel, odd kernel/stride/padding).
  - Numerical stability edge cases (e.g., large logits like `[1000.0, 1001.0, 999.0]` for softmax; constant rows for layernorm).
  - Invalid shape/argument error handling (`pytest.raises(ValueError)`).
- End-to-end `mini_inference` backends must match NumPy within `max_abs_diff < 1e-4`.

### Benchmark & Visual Integrity
- **Never fabricate numbers.** Every metric in `README.md`, `benchmarks/results/*.json`, and `benchmarks/figures/*.png` must come from real executions on the target machine.
- Save raw benchmark JSON + `benchmarks/results/env.json` so `kernelforge plot` can regenerate all 5 figures offline in < 2 seconds.
- Figures must be 300 DPI, readable, zero overlapping text, with explicit hardware annotations.

## 4. Mandatory Phase Verification Gate
Before completing any phase or creating a commit, run and inspect actual output from:
```bash
uv sync --reinstall-package kernelforge
uv run pytest -v
uv run ruff check .
```
Do not commit if any test, lint rule, or build check fails.

## 5. Git Workflow
- Use **Conventional Commits** (`feat(kernels): ...`, `feat(inference): ...`, `bench: ...`, `docs: ...`, `ci: ...`, `chore: ...`).
- Commit incrementally at the end of each verified phase—never squash the whole project into a single commit.
- Never push to a remote repository without explicit user confirmation.
