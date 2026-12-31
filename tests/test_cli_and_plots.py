"""Tests for the kernelforge CLI and offline plot regeneration."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from kernelforge.cli import app

runner = CliRunner()


def test_cli_info():
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "openmp_enabled" in result.stdout
    assert "C++20" in result.stdout


def test_cli_plot_offline_regeneration(tmp_path: Path):
    results_dir = Path("benchmarks/results")
    if not (results_dir / "env.json").exists():
        pytest.skip("Benchmark results JSON not generated yet")

    result = runner.invoke(
        app,
        ["plot", "--results-dir", str(results_dir), "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0

    expected_files = [
        "01_speed_ladder_gflops.png",
        "02_optimization_speedup_bar.png",
        "03_block_size_tuning.png",
        "04_fusion_memory_bandwidth.png",
        "05_usecase_inference_throughput.png",
    ]
    for fname in expected_files:
        fpath = tmp_path / fname
        assert fpath.exists(), f"Missing generated figure {fname}"
        assert fpath.stat().st_size > 10_000, f"Figure {fname} unexpectedly small"
