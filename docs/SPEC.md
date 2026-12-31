# Technical Specification — `kernelforge`

## 1. Overview
`kernelforge` is a CPU-level ML operator library written in C++20 + OpenMP and exposed to Python via zero-copy `pybind11` bindings. It preserves every intermediate optimization step as a callable Python function so users can benchmark, visualize, and study each hardware optimization—and then apply the optimized kernels inside a zero-PyTorch CPU inference engine.

## 2. Build System & Packaging
- **PEP 517 Backend:** `scikit-build-core >= 0.10` with `pybind11 >= 3.0`.
- **Python Version:** `>= 3.11`, managed via `uv` and `pyproject.toml`.
- **Package Layout:** `src/kernelforge/` with compiled extension module `kernelforge._core`.
- **Runtime Dependencies:** `numpy`, `matplotlib`, `psutil`, `typer`, `rich`.
- **Dev Dependencies:** `pytest`, `ruff`.
- **CMake Configuration (`CMakeLists.txt`):**
  - `CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_STANDARD_REQUIRED ON`.
  - Release optimization flags: `-O3 -march=native` (with a CMake option `-DKERNELFORGE_NATIVE_ARCH=ON` that can be toggled `OFF` for portable wheels if needed).
  - `find_package(OpenMP)` — links `OpenMP::OpenMP_CXX` when available; compiles cleanly without OpenMP when unavailable, exposing `openmp_enabled: bool` in `build_info()`.

## 3. Public Python API & Kernel Specifications

All C++ entrypoints accept contiguous `float32` NumPy arrays (`c_style | forcecast`), return newly allocated `float32` NumPy arrays, release the GIL during computation, and raise `ValueError` on invalid shapes or parameters.

### 3.1 Matrix Multiplication (`matmul`) — Compute-Bound
Computes $C = A \times B$ for $A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$, $C \in \mathbb{R}^{M \times N}$.

| Function | Implementation | Target Hardware Concept |
|---|---|---|
| `matmul_python(a, b)` | Pure Python nested loops | Interpreter & dynamic dispatch baseline (benchmark-capped at `N <= 128`) |
| `matmul_naive(a, b)` | C++ `i-j-k` loops | Compiled baseline; suffers strided column access on `B` |
| `matmul_ikj(a, b)` | C++ `i-k-j` loops | Row-major spatial locality & cache-line reuse on `B` and `C` |
| `matmul_tiled(a, b, block_size=64)` | 6-loop cache-blocked `i-k-j` | Keeps `block_size × block_size` tiles resident in L1/L2 cache |
| `matmul_tiled_omp(a, b, block_size=64)` | Cache-blocked + `#pragma omp parallel for` + SIMD-friendly inner `j` loop | Multi-core parallelism + auto-vectorization (AVX2/AVX-512 FMA) |

**Validation:** `a.ndim == 2`, `b.ndim == 2`, `a.shape[1] == b.shape[0]`, `block_size >= 1`.

### 3.2 Fused Row-Wise Softmax & LayerNorm — Memory-Bandwidth-Bound
Operates row-wise over 2D tensors $X \in \mathbb{R}^{M \times N}$.

| Function | Signature | Description |
|---|---|---|
| `softmax_unfused(x)` | `(M, N) -> (M, N)` | Multi-pass C++: Pass 1 finds row maxes into buffer, Pass 2 writes `exp(x - max)` & row sums, Pass 3 divides by row sums. |
| `softmax_fused_omp(x)` | `(M, N) -> (M, N)` | OpenMP parallel over rows; each thread keeps one row hot in L1/L2 cache, using an online max/sum pass + fused write-out to minimize DRAM round-trips. |
| `layernorm_unfused(x, gamma, beta, eps=1e-5)` | `(M, N), (N,), (N,) -> (M, N)` | Multi-pass C++: separate passes for mean buffer, variance buffer, and affine normalization. |
| `layernorm_fused_omp(x, gamma, beta, eps=1e-5)` | `(M, N), (N,), (N,) -> (M, N)` | OpenMP parallel over rows; single-row Welford/cache-resident mean+variance computation and immediate fused normalize + scale + shift. |

**Validation:** `x.ndim == 2`, `x.shape[1] > 0`; for LayerNorm, `gamma.ndim == 1`, `beta.ndim == 1`, `gamma.shape[0] == beta.shape[0] == x.shape[1]`, `eps > 0`.

### 3.3 2D Convolution (`conv2d`) — Vision Workload
NCHW layout: input $X \in \mathbb{R}^{N \times C_{\text{in}} \times H \times W}$, weight $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K_H \times K_W}$, optional bias $b \in \mathbb{R}^{C_{\text{out}}}$.
Output spatial dims:
$$H_{\text{out}} = \left\lfloor \frac{H + 2P - K_H}{S} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W + 2P - K_W}{S} \right\rfloor + 1$$

| Function | Signature | Description |
|---|---|---|
| `conv2d_direct(x, weight, bias=None, stride=1, padding=0)` | `-> (N, C_out, H_out, W_out)` | Direct 6-loop C++ reference convolution. |
| `conv2d_im2col_omp(x, weight, bias=None, stride=1, padding=0, block_size=64)` | `-> (N, C_out, H_out, W_out)` | Lowering patches via `im2col` (OpenMP-parallelized) into `(C_in*KH*KW, H_out*W_out)` and multiplying against reshaped weights `(C_out, C_in*KH*KW)` using `kernelforge`'s own `matmul_tiled_omp`. |

**Validation:** `x.ndim == 4`, `weight.ndim == 4`, `x.shape[1] == weight.shape[1]`, `stride >= 1`, `padding >= 0`, `H_out >= 1`, `W_out >= 1`; if `bias` is provided, `bias.ndim == 1` and `bias.shape[0] == C_out`.

### 3.4 Runtime Metadata
- `build_info() -> dict[str, Any]`: returns `openmp_enabled`, `max_threads`, `compiler`, `cxx_standard`, and `build_type`.

## 4. Real-World Use Case: Zero-PyTorch CPU Inference Engine
Located in `examples/mini_inference/`, implementing a **2-Layer Vision CNN + MLP Classifier** operating on 28×28 grayscale images (`(B, 1, 28, 28)` -> 10 class probabilities):

1. `Conv2d(1 → 16, kernel=3×3, stride=1, padding=1)` + ReLU → `(B, 16, 28, 28)`
2. `MaxPool2d(2×2, stride=2)` → `(B, 16, 14, 14)`
3. `Conv2d(16 → 32, kernel=3×3, stride=1, padding=1)` + ReLU → `(B, 32, 14, 14)`
4. `GlobalAvgPool2d` → `(B, 32)`
5. `LayerNorm(32)` → `(B, 32)`
6. `Linear(32 → 64)` + ReLU → `(B, 64)`
7. `Linear(64 → 10)` → `(B, 10)`
8. `Softmax` → `(B, 10)`

**Three selectable backends** sharing identical deterministic weights and inputs:
- `naive`: `conv2d_direct`, `matmul_naive`, `layernorm_unfused`, `softmax_unfused`
- `optimized`: `conv2d_im2col_omp`, `matmul_tiled_omp`, `layernorm_fused_omp`, `softmax_fused_omp`
- `numpy`: pure NumPy reference implementation

The `kernelforge demo` CLI executes a batched forward pass (e.g., `batch_size=32`), verifies `max_abs_diff < 1e-4` against NumPy for both C++ backends, and displays a Rich summary table of latency (ms), throughput (samples/sec), per-stage breakdown, and speedup multiplier.

## 5. CLI & Benchmark Suite
Console entrypoint: `kernelforge` (via `typer` + `rich`).

- `kernelforge info`: Displays CPU model, cores, L1/L2/L3 cache sizes, RAM, compiler, OpenMP status.
- `kernelforge bench [--suite all|matmul|tuning|fusion|conv2d|inference] [--output-dir benchmarks/results]`:
  - Captures machine specs to `benchmarks/results/env.json`.
  - Runs warmup iterations + timed repetitions (median, min, p95) and writes:
    - `matmul_ladder.json` (sizes `64, 128, 256, 512, 1024, 2048`; `matmul_python` capped at `64, 128`)
    - `block_tuning.json` (`block_size = [16, 32, 64, 128, 256]` for `1024×1024` and `2048×2048`)
    - `fusion_bandwidth.json` (Softmax & LayerNorm unfused vs. fused across row/feature sizes)
    - `conv2d_bench.json` (`conv2d_direct` vs. `conv2d_im2col_omp` across realistic CNN feature-map shapes)
    - `inference_bench.json` (`mini_inference` batched throughput & per-layer breakdown for Naive, Optimized, NumPy)
- `kernelforge plot [--results-dir benchmarks/results] [--output-dir benchmarks/figures]`:
  - Regenerates all 5 300-DPI PNG figures offline in < 2 seconds:
    1. `01_speed_ladder_gflops.png` — GFLOP/s vs. Matrix Size (`64`–`2048`) with annotated cache cliff.
    2. `02_optimization_speedup_bar.png` — Log-scale speedup waterfall (Pure Python → Naive → `i-k-j` → Tiled → Tiled+OpenMP → NumPy).
    3. `03_block_size_tuning.png` — GFLOP/s vs. `block_size` (`16`–`256`) for `1024×1024` & `2048×2048` highlighting optimal tile size.
    4. `04_fusion_memory_bandwidth.png` — Unfused vs. Fused Softmax & LayerNorm latency and effective memory bandwidth (GB/s).
    5. `05_usecase_inference_throughput.png` — End-to-end `mini_inference` throughput (samples/sec) & stage latency breakdown.
- `kernelforge demo [--batch-size 32]`: Runs the interactive 3-backend inference comparison.

## 6. Documentation & CI
- `docs/DEEP_DIVE.md`: Plain-English walkthrough of Python overhead, row-major memory & cache lines, L1/L2 tiling, OpenMP parallelism & false sharing, memory-bandwidth-bound fusion, `im2col` lowering, and an honest OpenBLAS gap analysis (AVX2/AVX-512 micro-kernels, register blocking, memory packing).
- `README.md`: Recruiter-ready landing page with 2-sentence pitch, Figure 1 at top, 3-command quickstart, real benchmark scorecard table, Figures 2–5 with 2-sentence takeaways, real-world use case summary, link to `DEEP_DIVE.md`, and Limitations.
- `.github/workflows/ci.yml`: Ubuntu Linux runner that installs `uv`, compiles the C++20 extension, runs `pytest`, runs `ruff check .`, and runs `kernelforge plot` against committed JSON results to verify offline figure regeneration.
