"""Typer + Rich command-line interface for kernelforge."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import psutil
import typer
from rich.console import Console
from rich.table import Table

import kernelforge as kf

app = typer.Typer(
    name="kernelforge",
    help="CPU-level ML operator optimization in C++20 + OpenMP with benchmarks and inference demo.",
    no_args_is_help=True,
)
console = Console()


def _detect_cpu_info() -> dict[str, str]:
    """Read host CPU model and cache hierarchy from lscpu when on Linux."""
    info: dict[str, str] = {
        "cpu_model": platform.processor() or platform.machine(),
        "l1d_cache": "unknown",
        "l2_cache": "unknown",
        "l3_cache": "unknown",
    }
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if ":" not in line:
                continue
            key, val = (p.strip() for p in line.split(":", 1))
            if key == "Model name":
                info["cpu_model"] = val
            elif key == "L1d cache":
                info["l1d_cache"] = val
            elif key == "L2 cache":
                info["l2_cache"] = val
            elif key == "L3 cache":
                info["l3_cache"] = val
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return info


def collect_environment_info() -> dict:
    """Gather machine hardware, OS, Python, and C++ build metadata."""
    cpu = _detect_cpu_info()
    binfo = kf.build_info()
    mem = psutil.virtual_memory()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "cpu_model": cpu["cpu_model"],
        "physical_cores": psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True),
        "logical_cores": psutil.cpu_count(logical=True),
        "l1d_cache": cpu["l1d_cache"],
        "l2_cache": cpu["l2_cache"],
        "l3_cache": cpu["l3_cache"],
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "compiler": binfo["compiler"],
        "cxx_standard": binfo["cxx_standard"],
        "cxx_flags": binfo["cxx_flags"],
        "build_type": binfo["build_type"],
        "openmp_enabled": binfo["openmp_enabled"],
        "openmp_max_threads": binfo["max_threads"],
    }


def _ensure_repo_root_on_path() -> None:
    """Ensure the repository root (containing examples/) is importable."""
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[2],
    ]
    for path in candidates:
        if (path / "examples" / "mini_inference").is_dir():
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            return


@app.command()
def info() -> None:
    """Display CPU hardware specs, cache hierarchy, and C++20/OpenMP build metadata."""
    env = collect_environment_info()
    table = Table(title="kernelforge Runtime & Hardware Environment", show_lines=False)
    table.add_column("Property", style="bold cyan")
    table.add_column("Value")
    for k, v in env.items():
        table.add_row(k, str(v))
    console.print(table)


@app.command()
def demo(
    batch_size: int = typer.Option(32, min=1, help="Number of 28x28 images per inference batch."),
    warmup: int = typer.Option(2, min=0, help="Warmup forward passes per backend."),
    runs: int = typer.Option(5, min=1, help="Timed forward passes per backend."),
) -> None:
    """Run the zero-PyTorch CNN+MLP CPU inference engine across Naive, Optimized, and NumPy."""
    _ensure_repo_root_on_path()
    from examples.mini_inference.run_demo import render_demo

    render_demo(batch_size=batch_size, warmup=warmup, runs=runs)


@app.command()
def bench(
    suite: str = typer.Option(
        "all",
        help="Benchmark suite to run: all, matmul, tuning, fusion, conv2d, or inference.",
    ),
    output_dir: Path = typer.Option(
        Path("benchmarks/results"),
        help="Directory where raw JSON benchmark results and env.json are saved.",
    ),
) -> None:
    """Run CPU kernel benchmarks and persist raw JSON + machine specs."""
    from kernelforge.benchmarks import run_benchmarks

    run_benchmarks(suite=suite, output_dir=output_dir)


@app.command()
def plot(
    results_dir: Path = typer.Option(
        Path("benchmarks/results"),
        help="Directory containing saved JSON benchmark results.",
    ),
    output_dir: Path = typer.Option(
        Path("benchmarks/figures"),
        help="Directory where 300 DPI PNG figures will be written.",
    ),
) -> None:
    """Regenerate all 5 publication-grade 300 DPI PNG figures offline from saved JSONs."""
    from kernelforge.plotting import generate_all_figures

    generate_all_figures(results_dir=results_dir, output_dir=output_dir)


if __name__ == "__main__":
    app()
