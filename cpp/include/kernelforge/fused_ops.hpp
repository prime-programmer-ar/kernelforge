#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace kernelforge {

// ---------------------------------------------------------------------------
// 1. Unfused Row-Wise Softmax (Multi-Pass Over Full Tensor)
// ---------------------------------------------------------------------------
// Hardware bottleneck: Memory bandwidth & DRAM round-trips.
// Softmax has very low arithmetic intensity (a handful of FLOPs per byte).
// Running three separate full-tensor passes (max -> exp & sum -> normalize)
// forces the entire (M x N) tensor to be evicted from L1/L2 cache between
// passes and re-fetched from L3/DRAM multiple times.
inline void softmax_unfused(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t M,
    int64_t N
) {
    std::vector<float> row_max(static_cast<size_t>(M), -std::numeric_limits<float>::infinity());
    std::vector<float> row_sum(static_cast<size_t>(M), 0.0f);

    // Pass 1: Scan entire tensor to compute per-row maximum for numerical stability.
    for (int64_t i = 0; i < M; ++i) {
        const float* x_row = X + i * N;
        float m = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < N; ++j) {
            if (x_row[j] > m) {
                m = x_row[j];
            }
        }
        row_max[static_cast<size_t>(i)] = m;
    }

    // Pass 2: Re-read entire X from memory, compute exp(x - max), write Y, accumulate sums.
    for (int64_t i = 0; i < M; ++i) {
        const float* x_row = X + i * N;
        float* y_row = Y + i * N;
        const float m = row_max[static_cast<size_t>(i)];
        float s = 0.0f;
        for (int64_t j = 0; j < N; ++j) {
            const float e = std::exp(x_row[j] - m);
            y_row[j] = e;
            s += e;
        }
        row_sum[static_cast<size_t>(i)] = s;
    }

    // Pass 3: Re-read entire Y from memory and divide by row sum.
    for (int64_t i = 0; i < M; ++i) {
        float* y_row = Y + i * N;
        const float inv_s = 1.0f / row_sum[static_cast<size_t>(i)];
        for (int64_t j = 0; j < N; ++j) {
            y_row[j] *= inv_s;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Row-Wise Softmax + OpenMP (Cache-Resident Single-Row Fusion)
// ---------------------------------------------------------------------------
// Hardware bottleneck addressed: DRAM bandwidth saturation.
// By fusing max, exp/sum, and normalization inside a single row loop per
// OpenMP thread, each row (N * 4 bytes) stays hot inside the core's private
// L1d/L2 cache across all three micro-steps. The input X is fetched from DRAM
// once and Y is written back once—cutting memory traffic by ~3x while scaling
// memory bandwidth across all CPU cores.
inline void softmax_fused_omp(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t M,
    int64_t N
) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M * N >= 4096)
#endif
    for (int64_t i = 0; i < M; ++i) {
        const float* __restrict__ x_row = X + i * N;
        float* __restrict__ y_row = Y + i * N;

        float max_val = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < N; ++j) {
            max_val = std::max(max_val, x_row[j]);
        }

        float sum_exp = 0.0f;
        for (int64_t j = 0; j < N; ++j) {
            const float e = std::exp(x_row[j] - max_val);
            y_row[j] = e;
            sum_exp += e;
        }

        const float inv_sum = 1.0f / sum_exp;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int64_t j = 0; j < N; ++j) {
            y_row[j] *= inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Unfused Row-Wise LayerNorm (Multi-Pass Over Full Tensor)
// ---------------------------------------------------------------------------
// Hardware bottleneck: Redundant full-tensor DRAM reads.
// Computing mean, variance, and affine normalization in separate loops over
// all M rows streams X from main memory three times whenever (M * N * 4)
// exceeds CPU cache capacity.
inline void layernorm_unfused(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int64_t M,
    int64_t N,
    float eps
) {
    std::vector<double> means(static_cast<size_t>(M), 0.0);
    std::vector<float> inv_stds(static_cast<size_t>(M), 0.0f);
    const double inv_n = 1.0 / static_cast<double>(N);

    // Pass 1: Compute per-row means across entire tensor.
    for (int64_t i = 0; i < M; ++i) {
        const float* x_row = X + i * N;
        double sum = 0.0;
        for (int64_t j = 0; j < N; ++j) {
            sum += static_cast<double>(x_row[j]);
        }
        means[static_cast<size_t>(i)] = sum * inv_n;
    }

    // Pass 2: Re-read entire X to compute per-row inverse standard deviation.
    for (int64_t i = 0; i < M; ++i) {
        const float* x_row = X + i * N;
        const double mean = means[static_cast<size_t>(i)];
        double var_sum = 0.0;
        for (int64_t j = 0; j < N; ++j) {
            const double diff = static_cast<double>(x_row[j]) - mean;
            var_sum += diff * diff;
        }
        inv_stds[static_cast<size_t>(i)] =
            1.0f / std::sqrt(static_cast<float>(var_sum * inv_n) + eps);
    }

    // Pass 3: Re-read entire X again to normalize and apply affine gamma/beta.
    for (int64_t i = 0; i < M; ++i) {
        const float* x_row = X + i * N;
        float* y_row = Y + i * N;
        const float mean = static_cast<float>(means[static_cast<size_t>(i)]);
        const float inv_std = inv_stds[static_cast<size_t>(i)];
        for (int64_t j = 0; j < N; ++j) {
            y_row[j] = (x_row[j] - mean) * inv_std * gamma[j] + beta[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Row-Wise LayerNorm + OpenMP (Cache-Resident Fusion + SIMD)
// ---------------------------------------------------------------------------
// Hardware bottleneck addressed: Memory bandwidth & cache thrashing.
// Each thread processes one row completely while `x_row` remains resident in
// L1d cache: double-precision mean/variance accumulation avoids catastrophic
// cancellation, and the fused SIMD write-out computes normalize + gamma + beta
// in a single pass with zero intermediate tensor allocations.
inline void layernorm_fused_omp(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    int64_t M,
    int64_t N,
    float eps
) {
    const double inv_n = 1.0 / static_cast<double>(N);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M * N >= 4096)
#endif
    for (int64_t i = 0; i < M; ++i) {
        const float* __restrict__ x_row = X + i * N;
        float* __restrict__ y_row = Y + i * N;

        double sum = 0.0;
        for (int64_t j = 0; j < N; ++j) {
            sum += static_cast<double>(x_row[j]);
        }
        const double mean_d = sum * inv_n;

        double var_sum = 0.0;
        for (int64_t j = 0; j < N; ++j) {
            const double diff = static_cast<double>(x_row[j]) - mean_d;
            var_sum += diff * diff;
        }

        const float mean = static_cast<float>(mean_d);
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum * inv_n) + eps);

#ifdef _OPENMP
#pragma omp simd
#endif
        for (int64_t j = 0; j < N; ++j) {
            y_row[j] = (x_row[j] - mean) * inv_std * gamma[j] + beta[j];
        }
    }
}

}  // namespace kernelforge
