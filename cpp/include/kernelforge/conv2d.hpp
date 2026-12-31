#pragma once

#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernelforge/matmul.hpp"

namespace kernelforge {

// ---------------------------------------------------------------------------
// 1. Direct 2D Convolution (6-Loop NCHW Reference)
// ---------------------------------------------------------------------------
// Hardware bottleneck: Poor SIMD utilization & scattered spatial accesses.
// The innermost `kh`/`kw` loops are tiny (typically 3x3 = 9 iterations),
// preventing long contiguous vector FMA streams and repeatedly re-fetching
// overlapping input patches across output channels.
inline void conv2d_direct(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int64_t N,
    int64_t C_in,
    int64_t H,
    int64_t W_in,
    int64_t C_out,
    int64_t KH,
    int64_t KW,
    int64_t stride,
    int64_t padding
) {
    const int64_t H_out = (H + 2 * padding - KH) / stride + 1;
    const int64_t W_out = (W_in + 2 * padding - KW) / stride + 1;

    for (int64_t n = 0; n < N; ++n) {
        const float* x_n = X + n * C_in * H * W_in;
        float* y_n = Y + n * C_out * H_out * W_out;
        for (int64_t oc = 0; oc < C_out; ++oc) {
            const float b_val = (bias != nullptr) ? bias[oc] : 0.0f;
            const float* w_oc = W + oc * C_in * KH * KW;
            float* y_oc = y_n + oc * H_out * W_out;
            for (int64_t oh = 0; oh < H_out; ++oh) {
                const int64_t ih_base = oh * stride - padding;
                for (int64_t ow = 0; ow < W_out; ++ow) {
                    const int64_t iw_base = ow * stride - padding;
                    float acc = b_val;
                    for (int64_t ic = 0; ic < C_in; ++ic) {
                        const float* x_ic = x_n + ic * H * W_in;
                        const float* w_ic = w_oc + ic * KH * KW;
                        for (int64_t kh = 0; kh < KH; ++kh) {
                            const int64_t ih = ih_base + kh;
                            if (ih < 0 || ih >= H) {
                                continue;
                            }
                            const float* x_row = x_ic + ih * W_in;
                            const float* w_row = w_ic + kh * KW;
                            for (int64_t kw = 0; kw < KW; ++kw) {
                                const int64_t iw = iw_base + kw;
                                if (iw >= 0 && iw < W_in) {
                                    acc += x_row[iw] * w_row[kw];
                                }
                            }
                        }
                    }
                    y_oc[oh * W_out + ow] = acc;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. im2col Lowering + Tiled OpenMP GEMM Convolution
// ---------------------------------------------------------------------------
// Hardware bottleneck addressed: Converts irregular 2D sliding-window memory
// accesses into a single dense matrix multiplication (C_out x K) @ (K x P),
// where K = C_in * KH * KW and P = H_out * W_out. This unlocks cache-tiled,
// multi-threaded, SIMD-vectorized execution via kernelforge::matmul_tiled_omp
// —the same fundamental lowering strategy used in production ML frameworks.
inline void conv2d_im2col_omp(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int64_t N,
    int64_t C_in,
    int64_t H,
    int64_t W_in,
    int64_t C_out,
    int64_t KH,
    int64_t KW,
    int64_t stride,
    int64_t padding,
    int64_t block_size
) {
    const int64_t H_out = (H + 2 * padding - KH) / stride + 1;
    const int64_t W_out = (W_in + 2 * padding - KW) / stride + 1;
    const int64_t K = C_in * KH * KW;
    const int64_t P = H_out * W_out;

    std::vector<float> col_buf(static_cast<size_t>(K * P));

    for (int64_t n = 0; n < N; ++n) {
        const float* x_n = X + n * C_in * H * W_in;
        float* y_n = Y + n * C_out * P;

        // Step 1: Lower input image patches into contiguous (K x P) column matrix.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (K * P >= 4096)
#endif
        for (int64_t c_col = 0; c_col < K; ++c_col) {
            const int64_t kw = c_col % KW;
            const int64_t kh = (c_col / KW) % KH;
            const int64_t ic = c_col / (KH * KW);

            const float* __restrict__ x_ic = x_n + ic * H * W_in;
            float* __restrict__ col_row = col_buf.data() + c_col * P;

            for (int64_t oh = 0; oh < H_out; ++oh) {
                const int64_t ih = oh * stride - padding + kh;
                float* __restrict__ col_oh = col_row + oh * W_out;
                if (ih < 0 || ih >= H) {
                    for (int64_t ow = 0; ow < W_out; ++ow) {
                        col_oh[ow] = 0.0f;
                    }
                } else {
                    const float* __restrict__ x_row = x_ic + ih * W_in;
                    for (int64_t ow = 0; ow < W_out; ++ow) {
                        const int64_t iw = ow * stride - padding + kw;
                        col_oh[ow] = (iw >= 0 && iw < W_in) ? x_row[iw] : 0.0f;
                    }
                }
            }
        }

        // Step 2: Execute dense GEMM: W (C_out x K) @ col_buf (K x P) -> y_n (C_out x P).
        matmul_tiled_omp(W, col_buf.data(), y_n, C_out, K, P, block_size);

        // Step 3: Add per-channel bias if provided.
        if (bias != nullptr) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (C_out * P >= 4096)
#endif
            for (int64_t oc = 0; oc < C_out; ++oc) {
                const float b_val = bias[oc];
                float* __restrict__ y_oc = y_n + oc * P;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int64_t p = 0; p < P; ++p) {
                    y_oc[p] += b_val;
                }
            }
        }
    }
}

}  // namespace kernelforge
