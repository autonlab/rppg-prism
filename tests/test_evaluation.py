"""Check the evaluator, chunk pairing and filter boundaries."""

import csv
from importlib.metadata import requires, version
from pathlib import Path
import subprocess
import sys

import numpy as np
from packaging.requirements import Requirement
import pytest
import yaml

from scripts.core import DEFAULT_MIN_WINDOW_LEN_FRAMES, build_valid_slices


ROOT = Path(__file__).resolve().parents[1]


def test_installed_scipy_meets_package_requirements():
    deps = {req.name: req.specifier for req in map(Requirement, requires("prism"))}
    assert version("scipy") in deps["scipy"]
    assert "1.15.0" in deps["scipy"]
    assert "1.14.1" not in deps["scipy"]


@pytest.mark.parametrize("tail", [8, 9, 10, 11])
def test_bandpass_window_boundary(tail):
    expected = [slice(0, 300)]
    if tail >= 10:
        expected.append(slice(300, 300 + tail))
    assert build_valid_slices(300 + tail, 30, 10, 9) == expected


def test_unfiltered_default_keeps_nine_frames():
    cfg = yaml.safe_load((ROOT / "config/defaults.yaml").read_text())
    for minimum in (cfg["min_window_len_frames"], DEFAULT_MIN_WINDOW_LEN_FRAMES):
        windows = build_valid_slices(309, 30, 10, minimum, {"use_bandpass": False})
        assert windows == [slice(0, 300), slice(300, 309)]


def run_cli(root, output, *, check=True):
    return subprocess.run(
        [
            sys.executable, str(ROOT / "scripts/PRISM.py"),
            "--preproc_root", str(root), "--workers", "1",
            "--per_video_csv", str(output),
        ],
        cwd=root, check=check, timeout=90, capture_output=True, text=True,
    )


@pytest.mark.parametrize(("problem", "reason"), [
    ("missing_label", "missing labels [1]"),
    ("missing_input", "missing inputs [1]"),
    ("duplicate", "Duplicate chunk index"),
    ("corrupt", "Cannot load chunk"),
    ("short_middle", "Unequal chunk lengths"),
])
def test_cli_rejects_misaligned_chunks(tmp_path, problem, reason):
    for i in range(3):
        np.save(tmp_path / f"pulse_input{i}.npy", np.ones((300, 2, 2, 3)))
        np.save(tmp_path / f"pulse_label{i}.npy", np.ones(300))
    if problem.startswith("missing_"):
        kind = problem.removeprefix("missing_")
        (tmp_path / f"pulse_{kind}1.npy").unlink()
    elif problem == "duplicate":
        np.save(tmp_path / "pulse_label01.npy", np.ones(300))
    elif problem == "short_middle":
        np.save(tmp_path / "pulse_label1.npy", np.ones(299))
    else:
        (tmp_path / "pulse_label1.npy").write_bytes(b"invalid array")

    output = tmp_path / "metrics.csv"
    result = run_cli(tmp_path, output, check=False)
    assert result.returncode != 0
    assert reason in result.stderr
    assert not output.exists()


def test_cli_paired_chunks_with_partial_final_label(tmp_path):
    # Different pulse rates expose any shift between the two streams.
    for i, bpm in enumerate((72, 90, 108)):
        t = np.arange(300) / 30
        pulse = np.sin(2 * np.pi * (bpm / 60) * t)
        rgb = 1 + pulse[:, None] * np.array([-0.02, 0.05, -0.01])
        frames = np.broadcast_to(rgb[:, None, None, :], (300, 2, 2, 3))
        np.save(tmp_path / f"pulse_input{i}.npy", frames)
        np.save(tmp_path / f"pulse_label{i}.npy", pulse[:-1] if i == 2 else pulse)

    output = tmp_path / "metrics.csv"
    run_cli(tmp_path, output)
    with output.open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["name"] == "pulse"
    assert float(row["mae_ours"]) < 0.01
    assert float(row["acc5_ours"]) == 100.0


def test_cli_synthetic_and_short_tail(tmp_path):
    for name, length in (("synthetic", 300), ("short_tail", 309)):
        t = np.arange(length) / 30
        pulse = np.sin(2 * np.pi * 1.2 * t).astype("float32")
        weights = np.array([-0.02, 0.05, -0.01], dtype="float32")
        rgb = 1.0 + pulse[:, None] * weights
        frames = np.broadcast_to(rgb[:, None, None, :], (length, 8, 8, 3))
        np.save(tmp_path / f"{name}_input0.npy", frames)
        np.save(tmp_path / f"{name}_label0.npy", pulse)

    output = tmp_path / "metrics.csv"
    run_cli(tmp_path, output)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert sorted(r["name"] for r in rows) == ["AVG_ALL", "short_tail", "synthetic"]
    for row in rows:
        assert float(row["mae_ours"]) < 0.01
        assert float(row["rmse_ours"]) < 0.01
        assert float(row["acc5_ours"]) == 100.0
