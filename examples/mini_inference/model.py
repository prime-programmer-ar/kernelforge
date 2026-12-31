"""Zero-PyTorch 2-Layer Vision CNN + MLP Classifier powered exclusively by kernelforge.

Architecture (input: (B, 1, 28, 28) grayscale images -> 10 class probabilities):
  1. Conv2d(1 -> 16, 3x3, stride=1, padding=1) + ReLU      -> (B, 16, 28, 28)
  2. MaxPool2d(2x2, stride=2)                              -> (B, 16, 14, 14)
  3. Conv2d(16 -> 32, 3x3, stride=1, padding=1) + ReLU     -> (B, 32, 14, 14)
  4. GlobalAvgPool2d                                       -> (B, 32)
  5. LayerNorm(32)                                         -> (B, 32)
  6. Linear(32 -> 64) + ReLU                               -> (B, 64)
  7. Linear(64 -> 10)                                      -> (B, 10)
  8. Softmax                                               -> (B, 10)

Every compute-intensive layer dispatches to one of three selectable backends:
  - "naive"     : conv2d_direct + matmul_naive + layernorm_unfused + softmax_unfused
  - "optimized" : conv2d_im2col_omp + matmul_tiled_omp + layernorm_fused_omp + softmax_fused_omp
  - "numpy"     : vectorized NumPy / OpenBLAS reference
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np

import kernelforge as kf

BackendName = Literal["naive", "optimized", "numpy"]


@dataclass
class InferenceResult:
    """Outputs and timing breakdown for a single batched forward pass."""

    backend: BackendName
    probs: np.ndarray
    total_ms: float
    throughput_sps: float
    stage_ms: dict[str, float]


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0, dtype=np.float32)


def _maxpool2d_2x2(x: np.ndarray) -> np.ndarray:
    """2x2 stride-2 max pooling on NCHW tensor with even H, W."""
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def _global_avg_pool2d(x: np.ndarray) -> np.ndarray:
    """Spatial global average pooling (N, C, H, W) -> (N, C)."""
    return np.ascontiguousarray(x.mean(axis=(2, 3)), dtype=np.float32)


def generate_synthetic_batch(batch_size: int = 32, seed: int = 1234) -> np.ndarray:
    """Generate deterministic structured 28x28 grayscale images (digits-like blobs/strokes)."""
    rng = np.random.default_rng(seed)
    images = rng.normal(0.0, 0.15, size=(batch_size, 1, 28, 28)).astype(np.float32)
    yy, xx = np.mgrid[0:28, 0:28]
    for i in range(batch_size):
        cy = 8 + (i * 5) % 12
        cx = 8 + (i * 7) % 12
        radius = 4.0 + (i % 4)
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * radius**2))
        images[i, 0] += blob.astype(np.float32)
    return np.ascontiguousarray(images, dtype=np.float32)


class MiniVisionClassifier:
    """Self-contained zero-PyTorch CNN + MLP classifier with Kaiming-initialized weights."""

    def __init__(self, seed: int = 42, block_size: int = 64) -> None:
        rng = np.random.default_rng(seed)
        self.block_size = block_size

        # Conv1: (16, 1, 3, 3)
        self.conv1_w = (rng.standard_normal((16, 1, 3, 3)) * np.sqrt(2.0 / 9.0)).astype(np.float32)
        self.conv1_b = np.zeros(16, dtype=np.float32)

        # Conv2: (32, 16, 3, 3)
        self.conv2_w = (rng.standard_normal((32, 16, 3, 3)) * np.sqrt(2.0 / (16 * 9))).astype(
            np.float32
        )
        self.conv2_b = np.zeros(32, dtype=np.float32)

        # LayerNorm(32)
        self.ln_gamma = np.ones(32, dtype=np.float32)
        self.ln_beta = np.zeros(32, dtype=np.float32)

        # FC1: (32 -> 64) stored pre-transposed as (32, 64) for contiguous matmul
        self.fc1_w = (rng.standard_normal((32, 64)) * np.sqrt(2.0 / 32.0)).astype(np.float32)
        self.fc1_b = np.zeros(64, dtype=np.float32)

        # FC2: (64 -> 10) stored pre-transposed as (64, 10)
        self.fc2_w = (rng.standard_normal((64, 10)) * np.sqrt(2.0 / 64.0)).astype(np.float32)
        self.fc2_b = np.zeros(10, dtype=np.float32)

    def _conv2d(
        self,
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        backend: BackendName,
    ) -> np.ndarray:
        if backend == "naive":
            return kf.conv2d_direct(x, w, bias=b, stride=1, padding=1)
        if backend == "optimized":
            return kf.conv2d_im2col_omp(
                x, w, bias=b, stride=1, padding=1, block_size=self.block_size
            )
        if backend == "numpy":
            return kf.conv2d_numpy(x, w, bias=b, stride=1, padding=1)
        raise ValueError(f"Unknown backend: {backend}")

    def _matmul(self, a: np.ndarray, b: np.ndarray, backend: BackendName) -> np.ndarray:
        if backend == "naive":
            return kf.matmul_naive(a, b)
        if backend == "optimized":
            return kf.matmul_tiled_omp(a, b, block_size=self.block_size)
        if backend == "numpy":
            return kf.matmul_numpy(a, b)
        raise ValueError(f"Unknown backend: {backend}")

    def _layernorm(self, x: np.ndarray, backend: BackendName) -> np.ndarray:
        if backend == "naive":
            return kf.layernorm_unfused(x, self.ln_gamma, self.ln_beta, eps=1e-5)
        if backend == "optimized":
            return kf.layernorm_fused_omp(x, self.ln_gamma, self.ln_beta, eps=1e-5)
        if backend == "numpy":
            return kf.layernorm_numpy(x, self.ln_gamma, self.ln_beta, eps=1e-5)
        raise ValueError(f"Unknown backend: {backend}")

    def _softmax(self, x: np.ndarray, backend: BackendName) -> np.ndarray:
        if backend == "naive":
            return kf.softmax_unfused(x)
        if backend == "optimized":
            return kf.softmax_fused_omp(x)
        if backend == "numpy":
            return kf.softmax_numpy(x)
        raise ValueError(f"Unknown backend: {backend}")

    def forward(self, x: np.ndarray, backend: BackendName = "optimized") -> InferenceResult:
        """Run a full forward pass and record per-stage latencies."""
        batch_size = x.shape[0]
        stage_ms: dict[str, float] = {}
        t_total_start = time.perf_counter()

        t0 = time.perf_counter()
        h = self._conv2d(x, self.conv1_w, self.conv1_b, backend)
        h = _relu(h)
        h = _maxpool2d_2x2(h)
        stage_ms["conv1_relu_pool"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        h = self._conv2d(h, self.conv2_w, self.conv2_b, backend)
        h = _relu(h)
        h = _global_avg_pool2d(h)
        stage_ms["conv2_relu_gap"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        h = self._layernorm(h, backend)
        stage_ms["layernorm"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        h = self._matmul(h, self.fc1_w, backend) + self.fc1_b
        h = _relu(h)
        logits = self._matmul(h, self.fc2_w, backend) + self.fc2_b
        stage_ms["mlp_head"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        probs = self._softmax(logits, backend)
        stage_ms["softmax"] = (time.perf_counter() - t0) * 1e3

        total_ms = (time.perf_counter() - t_total_start) * 1e3
        throughput_sps = batch_size / (total_ms / 1e3)
        return InferenceResult(
            backend=backend,
            probs=probs,
            total_ms=total_ms,
            throughput_sps=throughput_sps,
            stage_ms=stage_ms,
        )


def run_backend_comparison(
    batch_size: int = 32,
    warmup: int = 2,
    runs: int = 5,
    block_size: int = 64,
) -> dict[str, dict]:
    """Benchmark all three backends on identical weights/inputs and check numerical equivalence."""
    model = MiniVisionClassifier(seed=42, block_size=block_size)
    batch = generate_synthetic_batch(batch_size=batch_size, seed=1234)

    backends: list[BackendName] = ["naive", "optimized", "numpy"]
    raw_results: dict[str, InferenceResult] = {}
    summary: dict[str, dict] = {}

    for backend in backends:
        for _ in range(warmup):
            model.forward(batch, backend=backend)

        run_totals: list[float] = []
        stage_accum: dict[str, list[float]] = {}
        last_res: InferenceResult | None = None

        for _ in range(runs):
            res = model.forward(batch, backend=backend)
            last_res = res
            run_totals.append(res.total_ms)
            for k, v in res.stage_ms.items():
                stage_accum.setdefault(k, []).append(v)

        assert last_res is not None
        raw_results[backend] = last_res
        med_ms = float(np.median(run_totals))
        summary[backend] = {
            "median_ms": med_ms,
            "min_ms": float(np.min(run_totals)),
            "throughput_sps": float(batch_size / (med_ms / 1e3)),
            "stage_median_ms": {k: float(np.median(v)) for k, v in stage_accum.items()},
        }

    ref_probs = raw_results["numpy"].probs
    naive_ms = summary["naive"]["median_ms"]
    for backend in backends:
        max_abs_diff = float(np.max(np.abs(raw_results[backend].probs - ref_probs)))
        summary[backend]["max_abs_diff_vs_numpy"] = max_abs_diff
        summary[backend]["speedup_vs_naive"] = float(naive_ms / summary[backend]["median_ms"])
        summary[backend]["top1_match_rate"] = float(
            np.mean(np.argmax(raw_results[backend].probs, axis=1) == np.argmax(ref_probs, axis=1))
        )

    return {
        "batch_size": batch_size,
        "warmup": warmup,
        "runs": runs,
        "block_size": block_size,
        "backends": summary,
    }
