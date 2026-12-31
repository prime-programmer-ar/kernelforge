#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace kernelforge {

// ---------------------------------------------------------------------------
// 1. Naive Matrix Multiplication (i-j-k loop order)
// ---------------------------------------------------------------------------
// Hardware bottleneck: B is stored in row-major order, so indexing B[k * N + j]
// with `k` as the innermost loop strides across memory by `N * 4` bytes on
// every iteration. Once N exceeds a few dozen elements, each load of B misses
// L1/L2 cache and pulls in a 64-byte cache line only to use 4 bytes of it.
inline void matmul_naive(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t K,
    int64_t N
) {
    for (int64_t i = 0; i < M; ++i) {
        const float* a_row = A + i * K;
        float* c_row = C + i * N;
        for (int64_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += a_row[k] * B[k * N + j];
            }
            c_row[j] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Loop-Reordered Matrix Multiplication (i-k-j loop order)
// ---------------------------------------------------------------------------
// Hardware bottleneck addressed: Spatial locality & cache-line reuse.
// Moving `j` to the innermost loop streams sequentially across contiguous rows
// of both B (B[k * N + j]) and C (C[i * N + j]). Every 64-byte cache line
// fetched from B supplies 16 consecutive float32 elements, and the broadcast
// scalar `a_ik` stays pinned in a CPU register for the entire inner loop.
inline void matmul_ikj(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t K,
    int64_t N
) {
    std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(float));
    for (int64_t i = 0; i < M; ++i) {
        const float* a_row = A + i * K;
        float* c_row = C + i * N;
        for (int64_t k = 0; k < K; ++k) {
            const float a_ik = a_row[k];
            const float* b_row = B + k * N;
            for (int64_t j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Cache-Tiled (Blocked) Matrix Multiplication
// ---------------------------------------------------------------------------
// Hardware bottleneck addressed: Temporal locality in L1/L2 cache.
// For large N, a full row of B and C exceeds L1d cache (typically 32-48 KiB),
// causing capacity evictions before the next `i` row can reuse B. Tiling into
// `block_size x block_size` sub-matrices keeps the active A, B, and C panels
// hot inside L1/L2 cache while each tile is fully accumulated.
inline void matmul_tiled(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t block_size
) {
    std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(float));
    for (int64_t ii = 0; ii < M; ii += block_size) {
        const int64_t i_end = std::min(ii + block_size, M);
        for (int64_t kk = 0; kk < K; kk += block_size) {
            const int64_t k_end = std::min(kk + block_size, K);
            for (int64_t jj = 0; jj < N; jj += block_size) {
                const int64_t j_end = std::min(jj + block_size, N);
                for (int64_t i = ii; i < i_end; ++i) {
                    const float* a_row = A + i * K;
                    float* c_row = C + i * N;
                    for (int64_t k = kk; k < k_end; ++k) {
                        const float a_ik = a_row[k];
                        const float* b_row = B + k * N;
                        for (int64_t j = jj; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Cache-Tiled + OpenMP Multi-Threaded + SIMD-Friendly Matrix Multiplication
// ---------------------------------------------------------------------------
// Hardware bottleneck addressed: Multi-core throughput & SIMD vectorization.
// Parallelizing across disjoint row tiles (`ii`) guarantees each thread owns
// exclusive rows of C—eliminating write-write races and cache-line false
// sharing between cores. Inside each tile, the contiguous `j` loop uses
// `__restrict__` pointers and `#pragma omp simd` so the compiler emits packed
// AVX2/AVX-512 FMA vector instructions.
inline void matmul_tiled_omp(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t block_size
) {
    std::memset(C, 0, static_cast<size_t>(M * N) * sizeof(float));

    const int64_t num_i_tiles = (M + block_size - 1) / block_size;

    // Parallelize across row tiles when there is enough work to amortize
    // OpenMP fork/join overhead; for very small M, parallelize across rows.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M * N >= 4096)
#endif
    for (int64_t tile_i = 0; tile_i < num_i_tiles; ++tile_i) {
        const int64_t ii = tile_i * block_size;
        const int64_t i_end = std::min(ii + block_size, M);
        for (int64_t kk = 0; kk < K; kk += block_size) {
            const int64_t k_end = std::min(kk + block_size, K);
            for (int64_t jj = 0; jj < N; jj += block_size) {
                const int64_t j_end = std::min(jj + block_size, N);
                for (int64_t i = ii; i < i_end; ++i) {
                    const float* __restrict__ a_row = A + i * K;
                    float* __restrict__ c_row = C + i * N;
                    for (int64_t k = kk; k < k_end; ++k) {
                        const float a_ik = a_row[k];
                        const float* __restrict__ b_row = B + k * N;
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (int64_t j = jj; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

}  // namespace kernelforge
