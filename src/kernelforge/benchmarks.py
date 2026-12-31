"""Reproducible CPU kernel benchmark suite with hardware environment capture."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

import kernelforge as kf
from kernelforge.cli import collect_environment_info

console = Console()


def _time_fn(fn: Callable[[], Any], warmup: int, runs: int) -> dict[str, float]:
    """Run warmup + timed repetitions and return median/min/max latency in seconds."""
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return {
        "median_s": float(np.median(samples)),
        "min_s": float(np.min(samples)),
        "max_s": float(np.max(samples)),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def bench_matmul_ladder(output_dir: Path) -> dict[str, Any]:
    """Benchmark Pure Python, Naive, i-k-j, Tiled, Tiled+OpenMP, and NumPy across sizes."""
    console.print("[bold cyan]Running Suite 1/5:[/bold cyan] MatMul Optimization Ladder...")
    sizes = [64, 128, 256, 512, 1024, 2048]
    rng = np.random.default_rng(42)
    records: list[dict[str, Any]] = []

    for n in sizes:
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        flops = 2.0 * (n**3)

        impls: list[tuple[str, Callable[[], np.ndarray], int, int]] = []
        if n <= 256:
            # Cap pure Python at N <= 256 so benchmarks stay fast and reproducible
            py_runs = 1 if n == 256 else 3
            py_warm = 0 if n == 256 else 1
            impls.append(("python", lambda a=a, b=b: kf.matmul_python(a, b), py_warm, py_runs))

        naive_warm = 0 if n >= 1024 else 1
        naive_runs = 1 if n >= 1024 else 3
        fast_warm = 1 if n >= 1024 else 2
        fast_runs = 3 if n >= 1024 else 5

        impls.extend(
            [
                ("naive", lambda a=a, b=b: kf.matmul_naive(a, b), naive_warm, naive_runs),
                ("ikj", lambda a=a, b=b: kf.matmul_ikj(a, b), fast_warm, fast_runs),
                ("tiled", lambda a=a, b=b: kf.matmul_tiled(a, b, 64), fast_warm, fast_runs),
                (
                    "tiled_omp",
                    lambda a=a, b=b: kf.matmul_tiled_omp(a, b, 64),
                    fast_warm,
                    fast_runs,
                ),
                ("numpy", lambda a=a, b=b: kf.matmul_numpy(a, b), fast_warm, fast_runs),
            ]
        )

        entry: dict[str, Any] = {"size": n, "flops": flops, "results": {}}
        for name, fn, warm, runs in impls:
            stats = _time_fn(fn, warmup=warm, runs=runs)
            gflops = flops / stats["median_s"] / 1e9
            entry["results"][name] = {
                "median_ms": stats["median_s"] * 1e3,
                "min_ms": stats["min_s"] * 1e3,
                "gflops": gflops,
            }
            console.print(
                f"  N={n:4d} | {name:10s} | "
                f"{stats['median_s'] * 1e3:9.3f} ms | {gflops:7.2f} GFLOP/s"
            )
        records.append(entry)

    payload = {"sizes": sizes, "block_size": 64, "records": records}
    _write_json(output_dir / "matmul_ladder.json", payload)
    return payload


def bench_block_tuning(output_dir: Path) -> dict[str, Any]:
    """Sweep block_size = [16, 32, 64, 128, 256] for 1024x1024 and 2048x2048."""
    console.print("[bold cyan]Running Suite 2/5:[/bold cyan] Cache Tile (block_size) Tuning...")
    sizes = [1024, 2048]
    block_sizes = [16, 32, 64, 128, 256]
    rng = np.random.default_rng(77)
    records: list[dict[str, Any]] = []

    for n in sizes:
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        flops = 2.0 * (n**3)
        size_results: dict[str, Any] = {}

        for bs in block_sizes:
            runs = 3 if n == 1024 else 2
            stats_omp = _time_fn(
                lambda a=a, b=b, bs=bs: kf.matmul_tiled_omp(a, b, bs), warmup=1, runs=runs
            )
            stats_st = _time_fn(
                lambda a=a, b=b, bs=bs: kf.matmul_tiled(a, b, bs), warmup=1, runs=runs
            )
            gflops_omp = flops / stats_omp["median_s"] / 1e9
            gflops_st = flops / stats_st["median_s"] / 1e9
            size_results[str(bs)] = {
                "tiled_omp_ms": stats_omp["median_s"] * 1e3,
                "tiled_omp_gflops": gflops_omp,
                "tiled_ms": stats_st["median_s"] * 1e3,
                "tiled_gflops": gflops_st,
            }
            console.print(
                f"  N={n:4d} | block={bs:3d} | tiled_omp={gflops_omp:6.2f} GFLOP/s "
                f"| tiled_1T={gflops_st:6.2f} GFLOP/s"
            )
        records.append({"size": n, "results": size_results})

    payload = {"sizes": sizes, "block_sizes": block_sizes, "records": records}
    _write_json(output_dir / "block_tuning.json", payload)
    return payload


def bench_fusion_bandwidth(output_dir: Path) -> dict[str, Any]:
    """Benchmark Unfused vs Fused+OpenMP vs NumPy Softmax and LayerNorm."""
    console.print(
        "[bold cyan]Running Suite 3/5:[/bold cyan] Operator Fusion & Memory Bandwidth..."
    )
    shapes = [
        (256, 1024),
        (1024, 1024),
        (2048, 2048),
        (4096, 2048),
        (4096, 4096),
    ]
    rng = np.random.default_rng(101)
    records: list[dict[str, Any]] = []

    for m, n in shapes:
        x = rng.standard_normal((m, n), dtype=np.float32)
        gamma = np.ones(n, dtype=np.float32)
        beta = np.zeros(n, dtype=np.float32)

        # Minimum algorithmic DRAM traffic: 1 read of X + 1 write of Y (float32 = 4 bytes)
        tensor_bytes = m * n * 4
        min_rw_bytes = 2.0 * tensor_bytes
        runs = 5 if tensor_bytes <= 16 * 1024 * 1024 else 3

        sm_unfused = _time_fn(lambda x=x: kf.softmax_unfused(x), warmup=1, runs=runs)
        sm_fused = _time_fn(lambda x=x: kf.softmax_fused_omp(x), warmup=1, runs=runs)
        sm_numpy = _time_fn(lambda x=x: kf.softmax_numpy(x), warmup=1, runs=runs)

        ln_unfused = _time_fn(
            lambda x=x, g=gamma, b=beta: kf.layernorm_unfused(x, g, b), warmup=1, runs=runs
        )
        ln_fused = _time_fn(
            lambda x=x, g=gamma, b=beta: kf.layernorm_fused_omp(x, g, b), warmup=1, runs=runs
        )
        ln_numpy = _time_fn(
            lambda x=x, g=gamma, b=beta: kf.layernorm_numpy(x, g, b), warmup=1, runs=runs
        )

        def _pack(stats: dict[str, float], rw: float = min_rw_bytes) -> dict[str, float]:
            return {
                "median_ms": stats["median_s"] * 1e3,
                "effective_gbps": rw / stats["median_s"] / 1e9,
            }

        entry = {
            "shape": [m, n],
            "tensor_mb": tensor_bytes / (1024**2),
            "softmax": {
                "unfused": _pack(sm_unfused),
                "fused_omp": _pack(sm_fused),
                "numpy": _pack(sm_numpy),
            },
            "layernorm": {
                "unfused": _pack(ln_unfused),
                "fused_omp": _pack(ln_fused),
                "numpy": _pack(ln_numpy),
            },
        }
        records.append(entry)
        console.print(
            f"  ({m:4d}x{n:4d}, {entry['tensor_mb']:5.1f} MiB) | "
            f"SM fused {entry['softmax']['fused_omp']['effective_gbps']:5.2f} GB/s "
            f"(vs {entry['softmax']['unfused']['effective_gbps']:5.2f}) | "
            f"LN fused {entry['layernorm']['fused_omp']['effective_gbps']:5.2f} GB/s "
            f"(vs {entry['layernorm']['unfused']['effective_gbps']:5.2f})"
        )

    payload = {"records": records}
    _write_json(output_dir / "fusion_bandwidth.json", payload)
    return payload


def bench_conv2d(output_dir: Path) -> dict[str, Any]:
    """Benchmark Direct 6-Loop vs im2col+OpenMP GEMM vs NumPy 2D Convolution."""
    console.print("[bold cyan]Running Suite 4/5:[/bold cyan] Conv2D Direct vs im2col+GEMM...")
    cases = [
        {"name": "Conv1 (16x1x28x28 -> 16)", "n": 16, "cin": 1, "h": 28, "w": 28, "cout": 16},
        {"name": "Conv2 (16x16x14x14 -> 32)", "n": 16, "cin": 16, "h": 14, "w": 14, "cout": 32},
        {"name": "Conv3 (8x32x28x28 -> 64)", "n": 8, "cin": 32, "h": 28, "w": 28, "cout": 64},
    ]
    rng = np.random.default_rng(202)
    records: list[dict[str, Any]] = []

    for c in cases:
        x = rng.standard_normal((c["n"], c["cin"], c["h"], c["w"]), dtype=np.float32)
        w = rng.standard_normal((c["cout"], c["cin"], 3, 3), dtype=np.float32)
        b = rng.standard_normal((c["cout"],), dtype=np.float32)

        t_dir = _time_fn(
            lambda x=x, w=w, b=b: kf.conv2d_direct(x, w, bias=b, stride=1, padding=1),
            warmup=1,
            runs=3,
        )
        t_im2 = _time_fn(
            lambda x=x, w=w, b=b: kf.conv2d_im2col_omp(
                x, w, bias=b, stride=1, padding=1, block_size=64
            ),
            warmup=1,
            runs=5,
        )
        t_np = _time_fn(
            lambda x=x, w=w, b=b: kf.conv2d_numpy(x, w, bias=b, stride=1, padding=1),
            warmup=1,
            runs=5,
        )

        speedup = t_dir["median_s"] / t_im2["median_s"]
        records.append(
            {
                "name": c["name"],
                "direct_ms": t_dir["median_s"] * 1e3,
                "im2col_omp_ms": t_im2["median_s"] * 1e3,
                "numpy_ms": t_np["median_s"] * 1e3,
                "speedup_im2col_vs_direct": speedup,
            }
        )
        console.print(
            f"  {c['name']:28s} | direct={t_dir['median_s'] * 1e3:7.2f} ms | "
            f"im2col_omp={t_im2['median_s'] * 1e3:6.2f} ms ({speedup:.2f}x) | "
            f"numpy={t_np['median_s'] * 1e3:6.2f} ms"
        )

    payload = {"records": records}
    _write_json(output_dir / "conv2d_bench.json", payload)
    return payload


def bench_inference(output_dir: Path) -> dict[str, Any]:
    """Benchmark the end-to-end mini_inference CNN+MLP engine across 3 backends."""
    console.print("[bold cyan]Running Suite 5/5:[/bold cyan] End-to-End mini_inference...")
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from examples.mini_inference.model import run_backend_comparison

    report = run_backend_comparison(batch_size=64, warmup=2, runs=5, block_size=64)
    for backend in ("naive", "optimized", "numpy"):
        b = report["backends"][backend]
        console.print(
            f"  {backend:10s} | {b['median_ms']:7.2f} ms | {b['throughput_sps']:8.1f} samples/s "
            f"| {b['speedup_vs_naive']:5.2f}x | max_diff={b['max_abs_diff_vs_numpy']:.2e}"
        )
    _write_json(output_dir / "inference_bench.json", report)
    return report


def run_benchmarks(suite: str = "all", output_dir: Path = Path("benchmarks/results")) -> None:
    """Run selected benchmark suites and save raw JSON + machine specs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    env = collect_environment_info()
    _write_json(output_dir / "env.json", env)
    console.print(f"[green]Saved hardware environment to[/green] {output_dir / 'env.json'}")

    suites = {
        "matmul": bench_matmul_ladder,
        "tuning": bench_block_tuning,
        "fusion": bench_fusion_bandwidth,
        "conv2d": bench_conv2d,
        "inference": bench_inference,
    }
    if suite == "all":
        for fn in suites.values():
            fn(output_dir)
    elif suite in suites:
        suites[suite](output_dir)
    else:
        raise ValueError(f"Unknown suite '{suite}'. Choose from: all, {', '.join(suites)}")

    console.print(f"[bold green]Benchmarks complete.[/bold green] Results saved to {output_dir}/")
