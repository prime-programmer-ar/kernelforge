"""Zero-PyTorch CPU Vision CNN + MLP inference engine powered by kernelforge."""

from examples.mini_inference.model import (
    BackendName,
    InferenceResult,
    MiniVisionClassifier,
    generate_synthetic_batch,
    run_backend_comparison,
)

__all__ = [
    "BackendName",
    "InferenceResult",
    "MiniVisionClassifier",
    "generate_synthetic_batch",
    "run_backend_comparison",
]
