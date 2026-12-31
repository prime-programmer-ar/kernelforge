"""Standalone entrypoint for the zero-PyTorch kernelforge CPU inference demo."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from examples.mini_inference.model import run_backend_comparison


def render_demo(batch_size: int = 32, warmup: int = 2, runs: int = 5) -> dict:
    """Execute the 3-backend inference comparison and display a Rich report."""
    console = Console()
    console.print(
        f"\n[bold cyan]kernelforge mini_inference[/bold cyan] — "
        f"2-Layer Vision CNN + MLP Classifier (Zero PyTorch, batch_size={batch_size})\n"
    )

    report = run_backend_comparison(batch_size=batch_size, warmup=warmup, runs=runs)
    backends = report["backends"]

    table = Table(title="End-to-End CPU Inference Comparison", show_lines=True)
    table.add_column("Backend", style="bold")
    table.add_column("Median Latency (ms)", justify="right")
    table.add_column("Throughput (samples/s)", justify="right")
    table.add_column("Speedup vs Naive", justify="right", style="green")
    table.add_column("Max |Diff| vs NumPy", justify="right")
    table.add_column("Numerical Check", justify="center")

    labels = {
        "naive": "Naive C++ (direct + unfused)",
        "optimized": "kernelforge (im2col + tiled_omp + fused)",
        "numpy": "NumPy Reference (OpenBLAS)",
    }

    for key in ("naive", "optimized", "numpy"):
        row = backends[key]
        diff = row["max_abs_diff_vs_numpy"]
        passed = diff < 1e-4
        status = "[bold green]PASS (<1e-4)[/bold green]" if passed else "[bold red]FAIL[/bold red]"
        table.add_row(
            labels[key],
            f"{row['median_ms']:.2f}",
            f"{row['throughput_sps']:.1f}",
            f"{row['speedup_vs_naive']:.2f}x",
            f"{diff:.2e}",
            status,
        )

    console.print(table)

    stage_table = Table(title="Per-Stage Median Latency Breakdown (ms)")
    stage_table.add_column("Stage", style="bold")
    stage_table.add_column("Naive C++", justify="right")
    stage_table.add_column("kernelforge Opt", justify="right", style="cyan")
    stage_table.add_column("NumPy", justify="right")

    stage_keys = list(backends["optimized"]["stage_median_ms"].keys())
    for stage in stage_keys:
        stage_table.add_row(
            stage,
            f"{backends['naive']['stage_median_ms'][stage]:.3f}",
            f"{backends['optimized']['stage_median_ms'][stage]:.3f}",
            f"{backends['numpy']['stage_median_ms'][stage]:.3f}",
        )
    console.print(stage_table)
    return report


if __name__ == "__main__":
    render_demo()
