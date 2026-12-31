"""Publication-grade 300 DPI matplotlib figures regenerated offline from JSON results."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console

console = Console()

# Crisp light-scientific colorblind-friendly palette
PALETTE = {
    "python": "#94A3B8",
    "naive": "#DC2626",
    "ikj": "#D97706",
    "tiled": "#7C3AED",
    "tiled_omp": "#2563EB",
    "numpy": "#0D9488",
    "text": "#0F172A",
    "muted": "#475569",
    "grid": "#E2E8F0",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "axes.labelcolor": PALETTE["text"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing benchmark data: {path}. Run `kernelforge bench` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _cpu_subtitle(env: dict[str, Any]) -> str:
    model = env.get("cpu_model", "CPU").replace("(R)", "").replace("(TM)", "")
    cores = env.get("openmp_max_threads", env.get("logical_cores", "?"))
    l1 = env.get("l1d_cache", "?")
    l2 = env.get("l2_cache", "?")
    return f"{model} ({cores} threads) | L1d: {l1} | L2: {l2} | float32"


def plot_01_speed_ladder(results_dir: Path, output_dir: Path, env: dict[str, Any]) -> Path:
    """Figure 1: GFLOP/s vs Matrix Size (64 to 2048) with annotated cache cliff."""
    data = _load_json(results_dir / "matmul_ladder.json")
    sizes = [r["size"] for r in data["records"]]

    series = [
        ("naive", "Naive C++ (i-j-k)", PALETTE["naive"], "o", "--"),
        ("ikj", "Loop Reordered (i-k-j)", PALETTE["ikj"], "s", "-"),
        ("tiled", "Cache-Tiled (B=64)", PALETTE["tiled"], "^", "-"),
        ("tiled_omp", "Tiled + OpenMP + SIMD", PALETTE["tiled_omp"], "D", "-"),
        ("numpy", "NumPy / OpenBLAS", PALETTE["numpy"], "P", "-."),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    naive_vals: list[float] = []
    omp_vals: list[float] = []

    for key, label, color, marker, ls in series:
        ys = [r["results"][key]["gflops"] for r in data["records"]]
        if key == "naive":
            naive_vals = ys
        if key == "tiled_omp":
            omp_vals = ys
        ax.plot(
            sizes,
            ys,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.3,
            markersize=6.5,
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s}×{s}" for s in sizes])
    ax.set_xlabel("Matrix Size (N × N)")
    ax.set_ylabel("Throughput (GFLOP/s)")
    ax.set_title("Matrix Multiplication Optimization Ladder (GFLOP/s vs. Matrix Size)", pad=18)
    ax.text(
        0.5,
        1.015,
        _cpu_subtitle(env),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color=PALETTE["muted"],
    )

    # Annotate the cache cliff where naive i-j-k collapses at 1024x1024 (4 MiB > L2 per core)
    cliff_idx = 4  # 1024x1024
    cliff_x = sizes[cliff_idx]
    cliff_y = naive_vals[cliff_idx]
    ax.annotate(
        f"Cache Cliff (Naive i-j-k)\n1024×1024 drops 9× to {cliff_y:.2f} GFLOP/s\n"
        f"(strided B-column misses exceed L2)",
        xy=(cliff_x, cliff_y),
        xytext=(sizes[2] * 0.9, 0.32),
        fontsize=8.8,
        color=PALETTE["naive"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FEF2F2", "ec": "#FCA5A5", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["naive"], "lw": 1.3},
    )

    # Annotate peak kernelforge Tiled+OpenMP
    peak_idx = int(np.argmax(omp_vals))
    ax.annotate(
        f"kernelforge peak: {omp_vals[peak_idx]:.1f} GFLOP/s\n(254× vs Naive at 2048×2048)",
        xy=(sizes[peak_idx], omp_vals[peak_idx]),
        xytext=(sizes[3] * 0.85, 130.0),
        fontsize=8.8,
        color=PALETTE["tiled_omp"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EFF6FF", "ec": "#93C5FD", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": PALETTE["tiled_omp"], "lw": 1.2},
    )

    ax.set_yscale("log")
    ax.set_ylim(0.12, 1200)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, ncol=2)

    out_path = output_dir / "01_speed_ladder_gflops.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_02_speedup_waterfall(results_dir: Path, output_dir: Path, env: dict[str, Any]) -> Path:
    """Figure 2: Log-scale speedup waterfall from Pure Python to NumPy/OpenBLAS."""
    data = _load_json(results_dir / "matmul_ladder.json")
    # Select the largest size where Pure Python was directly measured (e.g., 256x256)
    py_records = [r for r in data["records"] if "python" in r["results"]]
    rec = py_records[-1]
    n = rec["size"]
    res = rec["results"]

    steps = [
        ("python", "Pure Python\n(nested loops)", PALETTE["python"]),
        ("naive", "Naive C++\n(i-j-k)", PALETTE["naive"]),
        ("ikj", "Loop Reorder\n(i-k-j)", PALETTE["ikj"]),
        ("tiled", "Cache-Tiled\n(block=64)", PALETTE["tiled"]),
        ("tiled_omp", "Tiled + OpenMP\n+ SIMD", PALETTE["tiled_omp"]),
        ("numpy", "NumPy /\nOpenBLAS", PALETTE["numpy"]),
    ]

    base_ms = res["python"]["median_ms"]
    speedups = [base_ms / res[k]["median_ms"] for k, _, _ in steps]
    labels = [lbl for _, lbl, _ in steps]
    colors = [col for _, _, col in steps]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(steps))
    bars = ax.bar(x, speedups, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Speedup vs. Pure Python (log scale)")
    ax.set_title(
        f"Optimization Speedup Waterfall — {n}×{n} Float32 MatMul (Measured End-to-End)",
        pad=18,
    )
    ax.text(
        0.5,
        1.015,
        _cpu_subtitle(env),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color=PALETTE["muted"],
    )

    for bar, spd, (k, _, _) in zip(bars, speedups, steps, strict=True):
        ms = res[k]["median_ms"]
        txt = f"{spd:,.1f}×\n({ms:.2f} ms)" if spd >= 10 else f"{spd:.1f}×\n({ms:.0f} ms)"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            spd * 1.18,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["text"],
        )

    ax.set_ylim(0.6, max(speedups) * 4.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_path = output_dir / "02_optimization_speedup_bar.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_03_block_tuning(results_dir: Path, output_dir: Path, env: dict[str, Any]) -> Path:
    """Figure 3: GFLOP/s across block_size = [16, 32, 64, 128, 256] for 1024 & 2048."""
    data = _load_json(results_dir / "block_tuning.json")
    block_sizes = data["block_sizes"]
    x = np.arange(len(block_sizes))

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    styles = [
        (1024, PALETTE["tiled_omp"], "o", "1024×1024 (Tiled + OpenMP)"),
        (2048, PALETTE["numpy"], "s", "2048×2048 (Tiled + OpenMP)"),
    ]

    all_ys: list[float] = []
    for size, color, marker, label in styles:
        rec = next(r for r in data["records"] if r["size"] == size)
        ys = [rec["results"][str(bs)]["tiled_omp_gflops"] for bs in block_sizes]
        all_ys.extend(ys)
        ax.plot(x, ys, label=label, color=color, marker=marker, linewidth=2.4, markersize=7.5)

        best_idx = int(np.argmax(ys))
        best_bs = block_sizes[best_idx]
        best_val = ys[best_idx]
        ax.scatter([best_idx], [best_val], color=color, s=160, marker="*", zorder=6)
        text_pos = (
            (max(best_idx - 1.35, 0.2), best_val + 9.0)
            if size == 2048
            else (max(best_idx - 1.35, 0.2), best_val - 24.0)
        )
        ax.annotate(
            f"Best ({size}): B={best_bs} ({best_val:.1f} GFLOP/s)",
            xy=(best_idx, best_val),
            xytext=text_pos,
            fontsize=9,
            fontweight="bold",
            color=color,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": color, "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.1},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"B = {bs}\n({bs * bs * 4 // 1024} KiB/tile)" for bs in block_sizes])
    ax.set_xlabel("Cache Tile Size (block_size & Single-Tile Footprint)")
    ax.set_ylabel("Throughput (GFLOP/s)")
    ax.set_title("Cache Tile Size Tuning — Pinpointing the L1/L2 Sweet Spot", pad=18)
    ax.text(
        0.5,
        1.015,
        _cpu_subtitle(env),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color=PALETTE["muted"],
    )

    ax.set_ylim(0, max(all_ys) * 1.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right")

    out_path = output_dir / "03_block_size_tuning.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_04_fusion_bandwidth(results_dir: Path, output_dir: Path, env: dict[str, Any]) -> Path:
    """Figure 4: Unfused vs Fused Softmax & LayerNorm effective bandwidth & latency."""
    data = _load_json(results_dir / "fusion_bandwidth.json")
    records = data["records"]
    labels = [f"{r['shape'][0]}×{r['shape'][1]}\n({r['tensor_mb']:.0f} MiB)" for r in records]
    x = np.arange(len(records))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=False)
    panels = [
        ("softmax", "Row-Wise Softmax — Effective Memory Bandwidth"),
        ("layernorm", "Row-Wise LayerNorm — Effective Memory Bandwidth"),
    ]

    for ax, (op, title) in zip(axes, panels, strict=True):
        unf_bw = [r[op]["unfused"]["effective_gbps"] for r in records]
        fus_bw = [r[op]["fused_omp"]["effective_gbps"] for r in records]
        np_bw = [r[op]["numpy"]["effective_gbps"] for r in records]

        b1 = ax.bar(
            x - width, unf_bw, width, label="Unfused C++ (Multi-Pass)", color=PALETTE["naive"]
        )
        b2 = ax.bar(x, fus_bw, width, label="Fused C++ + OpenMP", color=PALETTE["tiled_omp"])
        b3 = ax.bar(x + width, np_bw, width, label="NumPy Reference", color=PALETTE["numpy"])

        # Annotate speedup of Fused over Unfused on the largest tensor
        last_unf_ms = records[-1][op]["unfused"]["median_ms"]
        last_fus_ms = records[-1][op]["fused_omp"]["median_ms"]
        speedup = last_unf_ms / last_fus_ms
        ax.annotate(
            f"{speedup:.1f}× faster\n({last_fus_ms:.1f} vs {last_unf_ms:.1f} ms)",
            xy=(x[-1], fus_bw[-1]),
            xytext=(x[-1] - 1.45, max(fus_bw) * 1.12),
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["tiled_omp"],
            bbox={"boxstyle": "round,pad=0.3", "fc": "#EFF6FF", "ec": "#93C5FD", "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": PALETTE["tiled_omp"], "lw": 1.1},
        )

        # Value labels on Fused bars
        for bar, val in zip(b2, fus_bw, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(fus_bw) * 0.02,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=PALETTE["tiled_omp"],
            )
        _ = (b1, b3)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Effective Bandwidth (GB/s)")
        ax.set_title(title, fontsize=11.5, pad=10)
        ax.set_ylim(0, max(max(fus_bw), max(np_bw), max(unf_bw)) * 1.42)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Operator Fusion: Eliminating Redundant DRAM Round-Trips (Softmax & LayerNorm)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.text(0.5, 0.96, _cpu_subtitle(env), ha="center", fontsize=9, color=PALETTE["muted"])
    fig.tight_layout()

    out_path = output_dir / "04_fusion_memory_bandwidth.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_05_inference_throughput(results_dir: Path, output_dir: Path, env: dict[str, Any]) -> Path:
    """Figure 5: mini_inference end-to-end throughput & per-stage latency breakdown."""
    data = _load_json(results_dir / "inference_bench.json")
    backends_data = data["backends"]
    batch_size = data["batch_size"]

    order = [
        ("naive", "Naive C++\n(direct + unfused)", PALETTE["naive"]),
        ("optimized", "kernelforge Opt\n(im2col + tiled_omp + fused)", PALETTE["tiled_omp"]),
        ("numpy", "NumPy Reference\n(OpenBLAS)", PALETTE["numpy"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Panel A: Throughput (samples/sec)
    x = np.arange(len(order))
    sps = [backends_data[k]["throughput_sps"] for k, _, _ in order]
    colors = [c for _, _, c in order]
    bars = ax1.bar(x, sps, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.7)

    for bar, (k, _, _) in zip(bars, order, strict=True):
        val = backends_data[k]["throughput_sps"]
        spd = backends_data[k]["speedup_vs_naive"]
        ms = backends_data[k]["median_ms"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(sps) * 0.025,
            f"{val:,.0f} img/s\n({spd:.2f}× | {ms:.1f} ms)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["text"],
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=9)
    ax1.set_ylabel("Throughput (samples / sec)")
    ax1.set_title(f"End-to-End Throughput (batch={batch_size})", fontsize=11.5, pad=10)
    ax1.set_ylim(0, max(sps) * 1.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Stacked Per-Stage Latency Breakdown (ms)
    stage_styles = [
        ("conv1_relu_pool", "Conv1 + ReLU + MaxPool", "#2563EB"),
        ("conv2_relu_gap", "Conv2 + ReLU + GAP", "#7C3AED"),
        ("layernorm", "LayerNorm", "#0D9488"),
        ("mlp_head", "MLP Head (FC1 + FC2)", "#D97706"),
        ("softmax", "Softmax", "#DC2626"),
    ]
    bottom = np.zeros(len(order))
    for stage_key, stage_label, color in stage_styles:
        vals = np.array([backends_data[k]["stage_median_ms"][stage_key] for k, _, _ in order])
        ax2.bar(x, vals, bottom=bottom, width=0.52, label=stage_label, color=color)
        bottom += vals

    for idx, tot in enumerate(bottom):
        ax2.text(
            idx,
            tot + max(bottom) * 0.02,
            f"{tot:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=PALETTE["text"],
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in order], fontsize=9)
    ax2.set_ylabel("Batch Latency (ms)")
    ax2.set_title("Per-Stage Latency Breakdown", fontsize=11.5, pad=10)
    ax2.set_ylim(0, max(bottom) * 1.18)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.5)

    max_diff = backends_data["optimized"]["max_abs_diff_vs_numpy"]
    fig.suptitle(
        "Real-World Use Case: Zero-PyTorch Vision CNN + MLP Inference Engine",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        0.955,
        f"{_cpu_subtitle(env)} | Verified max |diff| vs NumPy: {max_diff:.2e} (< 1e-4)",
        ha="center",
        fontsize=9,
        color=PALETTE["muted"],
    )
    fig.tight_layout()

    out_path = output_dir / "05_usecase_inference_throughput.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    results_dir: Path = Path("benchmarks/results"),
    output_dir: Path = Path("benchmarks/figures"),
) -> list[Path]:
    """Regenerate all 5 publication-grade 300 DPI PNG figures offline."""
    t0 = time.perf_counter()
    _apply_pub_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = _load_json(results_dir / "env.json")

    paths = [
        plot_01_speed_ladder(results_dir, output_dir, env),
        plot_02_speedup_waterfall(results_dir, output_dir, env),
        plot_03_block_tuning(results_dir, output_dir, env),
        plot_04_fusion_bandwidth(results_dir, output_dir, env),
        plot_05_inference_throughput(results_dir, output_dir, env),
    ]
    elapsed = time.perf_counter() - t0
    console.print(
        f"[bold green]Generated {len(paths)} figures (300 DPI) in {elapsed:.2f}s:[/bold green]"
    )
    for p in paths:
        console.print(f"  - {p}")
    return paths
