"""NumPy reference implementations used for correctness verification and benchmarking."""

from __future__ import annotations

import numpy as np


def matmul_numpy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """NumPy/OpenBLAS float32 matrix multiplication reference."""
    a_arr = np.ascontiguousarray(a, dtype=np.float32)
    b_arr = np.ascontiguousarray(b, dtype=np.float32)
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError(
            f"matmul_numpy expects 2D arrays, got ndim={a_arr.ndim} and ndim={b_arr.ndim}"
        )
    if a_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(
            f"matmul_numpy inner dimensions must match: A is {a_arr.shape}, B is {b_arr.shape}"
        )
    return np.matmul(a_arr, b_arr)


def softmax_numpy(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise float32 softmax in NumPy."""
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError(f"softmax_numpy expects non-empty 2D input, got shape={x_arr.shape}")
    shifted = x_arr - np.max(x_arr, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return (exp_x / np.sum(exp_x, axis=1, keepdims=True)).astype(np.float32, copy=False)


def layernorm_numpy(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Row-wise float32 LayerNorm in NumPy."""
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    g_arr = np.ascontiguousarray(gamma, dtype=np.float32)
    b_arr = np.ascontiguousarray(beta, dtype=np.float32)
    if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError(f"layernorm_numpy expects non-empty 2D input, got shape={x_arr.shape}")
    if g_arr.ndim != 1 or b_arr.ndim != 1 or g_arr.shape[0] != x_arr.shape[1]:
        raise ValueError("layernorm_numpy gamma and beta must be 1D matching feature dimension")
    if b_arr.shape[0] != x_arr.shape[1] or eps <= 0:
        raise ValueError("layernorm_numpy invalid beta shape or non-positive eps")

    mean = np.mean(x_arr.astype(np.float64), axis=1, keepdims=True)
    var = np.mean((x_arr.astype(np.float64) - mean) ** 2, axis=1, keepdims=True)
    normed = (x_arr - mean.astype(np.float32)) / np.sqrt(var.astype(np.float32) + np.float32(eps))
    return (normed * g_arr + b_arr).astype(np.float32, copy=False)


def conv2d_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Vectorized NumPy im2col + matmul NCHW 2D convolution reference."""
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    w_arr = np.ascontiguousarray(weight, dtype=np.float32)
    if x_arr.ndim != 4 or w_arr.ndim != 4:
        raise ValueError("conv2d_numpy expects 4D NCHW input and weight")
    if stride <= 0 or padding < 0:
        raise ValueError("conv2d_numpy expects stride >= 1 and padding >= 0")

    n, c_in, h, w_in = x_arr.shape
    c_out, w_cin, kh, kw = w_arr.shape
    if c_in != w_cin:
        raise ValueError(f"conv2d_numpy channel mismatch: {c_in} vs {w_cin}")

    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w_in + 2 * padding - kw) // stride + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError("conv2d_numpy kernel larger than padded input")

    if padding > 0:
        x_pad = np.pad(
            x_arr,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        x_pad = x_arr

    # Build sliding windows via stride_tricks (zero-copy view) -> (N, C_in, KH, KW, H_out, W_out)
    s_n, s_c, s_h, s_w = x_pad.strides
    windows = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n, c_in, kh, kw, h_out, w_out),
        strides=(s_n, s_c, s_h, s_w, s_h * stride, s_w * stride),
    )
    cols = windows.reshape(n, c_in * kh * kw, h_out * w_out)
    w_mat = w_arr.reshape(c_out, c_in * kh * kw)
    out = np.matmul(w_mat[None, :, :], cols).reshape(n, c_out, h_out, w_out)
    if bias is not None:
        b_arr = np.ascontiguousarray(bias, dtype=np.float32)
        if b_arr.ndim != 1 or b_arr.shape[0] != c_out:
            raise ValueError(f"conv2d_numpy bias must have shape ({c_out},)")
        out = out + b_arr[None, :, None, None]
    return np.ascontiguousarray(out, dtype=np.float32)
