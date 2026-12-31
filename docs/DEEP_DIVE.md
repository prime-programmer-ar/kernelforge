# Deep Dive: How CPU Performance Engineering Makes ML Fast

This guide explains every optimization in **kernelforge** in plain English, anchored to the real measurements captured on this machine (**Intel Xeon Platinum 8581C @ 2.10 GHz, 4 cores, 96 KiB L1d / 4 MiB L2 / 260 MiB L3, `g++ 13.3.0 -O3 -march=native -fopenmp`**).

---

## 1. Why Pure Python Loops Are ~1,200× Slower

When you write a triple-nested loop in Python (`matmul_python`):

```python
for i in range(m):
    for k in range(k_dim):
        for j in range(n):
            out[i][j] += a[i][k] * b[k][j]
```

Every single multiply-add (`a[i][k] * b[k][j]`) pays a huge interpreter tax:
1. **Bytecode dispatch:** CPython decodes and executes multiple VM instructions per loop iteration.
2. **Dynamic typing:** Python checks the runtime types of `a_ik` and `b_row[j]` on every single multiplication because variables are not statically typed.
3. **Boxed heap objects:** Each Python `float` is a 24-byte heap-allocated `PyFloatObject` accessed through a pointer, instead of a raw 4-byte IEEE-754 `float32` sitting contiguously in memory.

On a `256×256` matrix (`33.5M` FLOPs), `matmul_python` takes **602.5 ms** (`0.06 GFLOP/s`). Moving the exact same math into a compiled C++ loop (`matmul_naive`) immediately drops latency to **18.24 ms** (**33.0× faster**) simply by eliminating interpreter overhead and operating on raw 4-byte `float` arrays via zero-copy `pybind11` buffers.

---

## 2. Row-Major Memory, Cache Lines & Why `i-j-k` Hits a Cache Cliff

C++ and NumPy store 2D arrays in **row-major order**: elements of the same row sit next to each other in RAM. For a `1024×1024` `float32` matrix `B`:
- `B[k, j]` and `B[k, j+1]` are **4 bytes apart** (adjacent in memory).
- `B[k, j]` and `B[k+1, j]` are **4,096 bytes apart** (`1024 × 4` bytes).

CPUs do not fetch individual 4-byte floats from RAM—they fetch **64-byte cache lines** (16 consecutive `float32` values at once).

### What goes wrong in `matmul_naive` (`i-j-k`)
```cpp
for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j)
        for (int64_t k = 0; k < K; ++k)
            acc += A[i * K + k] * B[k * N + j]; // Strides by N*4 bytes!
```
Because `k` is the innermost loop, every step jumps down a column of `B` by `N × 4` bytes. The CPU loads a 64-byte cache line from RAM, uses **only 4 bytes** of it, and throws away the other 60 bytes. Once `N = 1024`, a `4,096`-byte power-of-two stride also triggers **L1/L2 set-associative conflict misses**, causing throughput to fall off a cliff from **2.08 GFLOP/s** (`512×512`) down to **0.23 GFLOP/s** (`1024×1024`)—a **9× collapse**.

### How `matmul_ikj` fixes it with a 2-line loop swap
```cpp
for (int64_t i = 0; i < M; ++i)
    for (int64_t k = 0; k < K; ++k) {
        const float a_ik = A[i * K + k]; // Pinned in a scalar register
        for (int64_t j = 0; j < N; ++j)
            C[i * N + j] += a_ik * B[k * N + j]; // Sequential stride-1 access!
    }
```
Now both `B[k * N + j]` and `C[i * N + j]` stream sequentially across memory:
- Every 64-byte cache line fetched delivers **16 useful floats** (100% cache-line utilization).
- The hardware prefetcher predicts the linear stream effortlessly.
- The compiler auto-vectorizes the inner `j` loop into SIMD FMA instructions (processing 8–16 floats per cycle).

**Measured impact at `2048×2048`:** `68.24 s` (`0.25 GFLOP/s`) → **`1.17 s` (`14.70 GFLOP/s`) — a 58.4× speedup from swapping two loop lines.**

---

## 3. Cache Tiling (Blocking) for L1/L2 Temporal Locality

Even with `i-k-j`, once `N = 1024` or `2048`, an entire row of `B` (`8 KiB`) multiplied across `K = 2048` rows (`16 MiB` total) overflows the per-core L1d (48 KiB) and L2 (2 MiB) caches. By the time row `i = 1` needs `B[0, :]` again, it has already been evicted back to L3/DRAM.

**Cache tiling (`matmul_tiled`)** splits the three loops into `block_size × block_size` sub-matrices (`ii`, `kk`, `jj`). A single `B × B` tile of `float32` occupies `4 * B²` bytes:
- `B = 32` → `4 KiB` per tile (fits in L1d, but high loop overhead).
- `B = 64` → `16 KiB` per tile (`3 × 16 KiB = 48 KiB`, right at the L1d boundary).
- `B = 128` → `64 KiB` per tile (`3 × 64 KiB = 192 KiB`, fits comfortably in the 2 MiB L2 cache with long SIMD inner loops).
- `B = 256` → `256 KiB` per tile (at `1024×1024`, only `1024 / 256 = 4` row tiles exist, reducing load balance and overflowing L1d).

Our tile sweep (`03_block_size_tuning.png`) confirms **`B = 128`** as the empirical sweet spot on this Xeon (**59.4 GFLOP/s** at `1024×1024` and **63.4 GFLOP/s** at `2048×2048`). At `2048×2048`, single-threaded tiling alone lifts throughput from `14.70` to **`18.38 GFLOP/s`** (`1.25×` over `i-k-j`, and **`73×`** over Naive).

---

## 4. OpenMP Multi-Threading, Thread Overhead & False Sharing

`matmul_tiled_omp` parallelizes the outer row-tile loop (`tile_i`) across all 4 cores with `#pragma omp parallel for schedule(static)` and hints `#pragma omp simd` on the inner contiguous `j` loop:

- **Why parallelize over row tiles (`ii`), not inner `j`?** Each thread owns completely disjoint rows of `C`. Two threads never write to the same 64-byte cache line—preventing **false sharing** (where cores repeatedly invalidate each other's cache lines over the interconnect even when modifying different indices).
- **Why does `64×64` slow down slightly with OpenMP?** At `64×64`, the entire matmul takes `20 µs` single-threaded (`25.9 GFLOP/s`). Waking up and synchronizing an OpenMP thread team costs ~`10 µs`, dropping `64×64` to `17.8 GFLOP/s`. That's why `kernelforge` guards pragmas with `if (M * N >= 4096)` and why multi-threading shines at `256×256` (`67.2 GFLOP/s`) through `2048×2048` (**`64.1 GFLOP/s`**, **3.5×** single-threaded tiled and **254×** faster than Naive).

---

## 5. Memory-Bandwidth-Bound Ops & Operator Fusion (`softmax`, `layernorm`)

Unlike `matmul` (which performs $2N^3$ FLOPs on $3N^2$ elements—high arithmetic intensity), row-wise `softmax` and `layernorm` perform only a few FLOPs per element. They are **memory-bandwidth-bound**: the CPU's ALU spends most of its time waiting for bytes to arrive from RAM.

- **Unfused multi-pass execution** (how naive eager frameworks run `max`, `exp`, `sum`, `div` as separate ops) streams the entire `(M × N)` tensor from DRAM **3 separate times** and allocates intermediate buffers. On a `4096×4096` (`64 MiB`) tensor, that means ~384 MiB of memory traffic.
- **Fused cache-resident execution (`softmax_fused_omp`, `layernorm_fused_omp`)** assigns each OpenMP thread one row at a time (`4096 × 4 = 16 KiB`—fitting entirely inside private L1d cache!). All three micro-steps (max/mean, exp/variance, normalize/affine) finish while the row is still hot in L1d. The tensor is read from DRAM **once** and written back **once**.

**Measured impact on `4096×4096` (64 MiB):**
- **Softmax:** `92.9 ms` (`1.44 GB/s`) → **`22.4 ms` (`5.98 GB/s`) — 4.1× faster** (and **3.8× faster than NumPy**).
- **LayerNorm:** `76.5 ms` (`1.75 GB/s`) → **`11.3 ms` (`11.91 GB/s`) — 6.8× faster** (and **18× faster than NumPy**, which materializes multiple float64 intermediate arrays).

---

## 6. How `im2col` Turns 2D Convolution Into Matrix Multiplication

Direct 2D convolution (`conv2d_direct`) nests 6 loops (`oc → oh → ow → ic → kh → kw`). Because typical vision kernels are tiny (`3×3 = 9` elements), the innermost loops are too short for wide SIMD vectorization and repeatedly re-fetch overlapping pixels from non-contiguous memory.

Production ML frameworks (PyTorch, ONNX Runtime, TensorFlow) solve this with **`im2col` lowering**:
1. Unroll every `C_in × KH × KW` receptive field patch into a column of a 2D matrix `col` of shape `(K, P)` where `K = C_in * KH * KW` and `P = H_out * W_out`.
2. Reshape the convolution filter weights `(C_out, C_in, KH, KW)` into `(C_out, K)` (zero-copy!).
3. Run a single dense matrix multiplication `W @ col` using `kernelforge::matmul_tiled_omp`.

Even including the memory copy to build `col`, turning scattered 2D windows into a cache-tiled, SIMD, multi-threaded GEMM delivers **6.3×** (`Conv1`), **10.2×** (`Conv2`), and **13.95×** (`Conv3`) speedups over direct C++ convolution—driving a **4.50×** end-to-end speedup on our zero-PyTorch CNN+MLP inference engine.

---

## 7. Honest Gap Analysis: Why NumPy / OpenBLAS Is Still ~7.9× Faster at `matmul`

On `2048×2048`, our C++20 `matmul_tiled_omp` reaches **64.1 GFLOP/s** (**254×** faster than Naive C++), while NumPy/OpenBLAS reaches **506.2 GFLOP/s** (~7.9× faster). Why?

Closing that last 8× gap requires going below portable C++ loops into architecture-specific BLAS engineering (GotoBLAS / BLIS architecture):
1. **Hand-written AVX-512 Assembly Micro-Kernels:** OpenBLAS uses an assembly inner kernel (e.g., `16×6` or `32×6` register tile) that holds the entire output accumulator tile inside AVX-512 vector registers (`zmm0`–`zmm31`) across the entire `K` loop, eliminating repeated `C[i, j]` load/store traffic inside the inner loop.
2. **Explicit Memory Packing:** Before entering the micro-kernel, OpenBLAS repacks active `A` and `B` panels into contiguous, 64-byte-aligned scratch buffers so every vector load is unit-stride with zero TLB misses or cache-set conflicts.
3. **Multi-Level Cache Blocking (`MC`, `KC`, `NC`):** Instead of one square `block_size`, OpenBLAS tunes three rectangular blocking parameters simultaneously for L1d, L2, and L3 capacities.
4. **Software Prefetching & Dual-FMA Port Scheduling:** Assembly instructions interleave `vfmadd231ps` with `prefetcht0` to saturate both 512-bit FMA execution ports every clock cycle.

Conversely, on **memory-bandwidth-bound operators** where OpenBLAS cannot help (`softmax` and `layernorm`), our fused C++20 + OpenMP kernels **beat NumPy by 3.8×–18×** because NumPy's eager array API must allocate temporary arrays between operations.
