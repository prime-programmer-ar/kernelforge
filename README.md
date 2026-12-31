# kernelforge

[![CI](https://github.com/prime-programmer-ar/kernelforge/actions/workflows/ci.yml/badge.svg)](https://github.com/prime-programmer-ar/kernelforge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**kernelforge** is a CPU performance-engineering library of hand-written C++20 + OpenMP machine learning kernels (`matmul`, fused `softmax`/`layernorm`, and `im2col` `conv2d`) exposed to Python via zero-copy `pybind11` bindings. Every intermediate optimization stage is preserved as a callable Python operator, benchmarked against Pure Python and NumPy/OpenBLAS, and wired into a self-contained zero-PyTorch CNN+MLP CPU inference engine.

![Matrix Multiplication Optimization Ladder](benchmarks/figures/01_speed_ladder_gflops.png)

---

## Quickstart (3 Commands)

Requires Python `>= 3.11`, a C++20 compiler (`g++`/`clang++`), CMake, and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync                          # 1. Compile the C++20 + OpenMP pybind11 extension
uv run pytest                    # 2. Verify all 70 correctness, stability & plot tests
uv run kernelforge demo          # 3. Run the zero-PyTorch CNN+MLP CPU inference demo
```

Optional: re-run benchmarks or regenerate all 5 figures offline in ~2 seconds:
```bash
uv run kernelforge bench         # Captures benchmarks/results/*.json + env.json
uv run kernelforge plot          # Regenerates all 5 300-DPI PNGs from saved JSON
```

---

## Benchmark Scorecard

Measured on **Intel Xeon Platinum 8581C @ 2.10 GHz** (4 cores, 96 KiB L1d, 4 MiB L2, 260 MiB L3, 15.6 GiB RAM, `g++ 13.3.0 -O3 -march=native -fopenmp`, `float32`). Raw data: [`benchmarks/results/`](benchmarks/results/env.json).

| Workload | Baseline | Optimized `kernelforge` | Speedup | NumPy / OpenBLAS Ref |
| :--- | :--- | :--- | :--- | :--- |
| **MatMul `256×256`** | Pure Python: `602.5 ms` (`0.06 GFLOP/s`) | `matmul_tiled_omp`: **`0.50 ms`** (`67.2 GFLOP/s`) | **1,206×** | `0.11 ms` (`299.8 GFLOP/s`) |
| **MatMul `2048×2048`** | Naive C++: `68,243 ms` (`0.25 GFLOP/s`) | `matmul_tiled_omp`: **`268.1 ms`** (`64.1 GFLOP/s`) | **254.5×** | `33.9 ms` (`506.2 GFLOP/s`) |
| **Softmax `4096×4096`** | Unfused C++: `92.9 ms` (`1.44 GB/s`) | `softmax_fused_omp`: **`22.4 ms`** (`5.98 GB/s`) | **4.15×** | `85.5 ms` (`1.57 GB/s`) — *3.8× slower than kernelforge* |
| **LayerNorm `4096×4096`** | Unfused C++: `76.5 ms` (`1.75 GB/s`) | `layernorm_fused_omp`: **`11.3 ms`** (`11.91 GB/s`) | **6.81×** | `203.9 ms` (`0.66 GB/s`) — *18× slower than kernelforge* |
| **Conv2D `(8,32,28,28)→64`** | Direct 6-Loop: `143.4 ms` | `conv2d_im2col_omp`: **`10.3 ms`** | **13.95×** | `2.60 ms` |
| **End-to-End CNN+MLP (`B=64`)** | Naive C++: `100.3 ms` (`638 img/s`) | `kernelforge Opt`: **`22.3 ms`** (`2,874 img/s`) | **4.50×** | `16.4 ms` (`3,904 img/s`) |

---

## Visual Proof & Key Takeaways

### Step-by-Step Optimization Waterfall
![Optimization Speedup Waterfall](benchmarks/figures/02_optimization_speedup_bar.png)
Moving from Pure Python nested loops to compiled Naive C++ removes interpreter overhead for a **33×** gain, and fixing row-major memory access (`i-k-j`) unlocks another **14.6×** jump (**481.6×** total). Adding cache tiling, OpenMP threading, and SIMD pushes `kernelforge` to **1,206×** faster than Pure Python on `256×256` matrices.

### Cache Tile Size (`block_size`) Tuning
![Cache Tile Size Tuning](benchmarks/figures/03_block_size_tuning.png)
Sweeping `block_size` from `16` to `256` reveals a clear empirical peak at **`B = 128`** (`64 KiB` per tile) for both `1024×1024` (`59.4 GFLOP/s`) and `2048×2048` (`63.4 GFLOP/s`), balancing L2 cache residency with long SIMD inner loops. At `B = 256` on `1024×1024`, throughput drops sharply to `40.5 GFLOP/s` as tiles spill out of L1d and expose fewer parallel row blocks.

### Operator Fusion & Memory Bandwidth (Softmax & LayerNorm)
![Operator Fusion Memory Bandwidth](benchmarks/figures/04_fusion_memory_bandwidth.png)
Softmax and LayerNorm are memory-bandwidth-bound: multi-pass unfused implementations evict large tensors from cache and re-read DRAM three times. Keeping each row cache-resident in L1d and parallelizing across cores cuts DRAM traffic by ~3×—achieving **4.1×** (Softmax) and **6.8×** (LayerNorm) speedups on `64 MiB` tensors and outperforming NumPy's eager multi-array operations.

### End-to-End Zero-PyTorch Inference Throughput
![Zero-PyTorch Inference Throughput](benchmarks/figures/05_usecase_inference_throughput.png)
Combining `conv2d_im2col_omp`, `matmul_tiled_omp`, `layernorm_fused_omp`, and `softmax_fused_omp` inside a real 2-layer Vision CNN + MLP classifier boosts throughput from **638** to **2,874 images/sec** (**4.50×** speedup over Naive C++) while matching NumPy to `max |diff| = 1.79e-07` (`< 1e-4`). The latency breakdown shows `im2col + GEMM` shrinking `Conv2` from `77.8 ms` to `8.2 ms` (**9.5×** faster).

---

## Real-World Use Case: Zero-PyTorch CPU Inference Engine

Inside [`examples/mini_inference/`](examples/mini_inference/model.py), `kernelforge` runs a complete **2-Layer Vision CNN + MLP Classifier** on `(B, 1, 28, 28)` images with zero PyTorch/ONNX dependencies:

```text
Input (B, 1, 28, 28)
  → Conv2d(1→16, 3×3, pad=1) + ReLU + MaxPool2d(2×2)
  → Conv2d(16→32, 3×3, pad=1) + ReLU + GlobalAvgPool2d
  → LayerNorm(32) → Linear(32→64) + ReLU → Linear(64→10) → Softmax
```

Run `uv run kernelforge demo --batch-size 64` to compare all three backends (`naive`, `optimized`, `numpy`) side-by-side with verified numerical equivalence (`max_abs_diff < 1e-4`).

---

## Technical Deep Dive & Limitations

- Read **[`docs/DEEP_DIVE.md`](docs/DEEP_DIVE.md)** for plain-English explanations of cache lines, the `1024×1024` cache cliff, L1/L2 blocking, OpenMP false sharing, operator fusion, `im2col` lowering, and an honest analysis of why OpenBLAS is still faster on GEMM.
- Read **[`docs/SPEC.md`](docs/SPEC.md)** for full C++/Python API contracts and validation rules.

### Limitations
- **GEMM vs. OpenBLAS:** `matmul_tiled_omp` (`64.1 GFLOP/s`) is ~7.9× slower than OpenBLAS (`506.2 GFLOP/s`) because it relies on portable C++20 loops and compiler auto-vectorization rather than hand-written AVX-512 assembly micro-kernels, explicit panel packing, and multi-level `MC/KC/NC` register blocking.
- **Inference-only & `float32`:** `kernelforge` implements forward-pass `float32` CPU kernels only (no autograd/backward pass, no `bfloat16`/`int8` quantization, and no GPU/CUDA backend).
- **`im2col` Memory Footprint:** `conv2d_im2col_omp` materializes a `(C_in·KH·KW) × (H_out·W_out)` buffer per sample, trading temporary RAM for dense GEMM throughput.
