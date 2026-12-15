"""Evaluate a synthetic 72 bpm pulse with known reference samples."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paper-grid", action="store_true", help="use config/paper-grid.yaml")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="prism-demo-") as directory:
        folder = Path(directory)
        t = np.arange(300) / 30.0
        pulse = np.sin(2 * np.pi * 1.2 * t).astype(np.float32)
        # Same pulse at each pixel, with different amplitudes in R, G and B.
        gains = np.array([-0.02, 0.05, -0.01], dtype=np.float32)
        rgb = 1 + pulse[:, None, None, None] * gains
        np.save(folder / "synthetic_input0.npy", np.broadcast_to(rgb, (300, 8, 8, 3)))
        np.save(folder / "synthetic_label0.npy", pulse)
        output = folder / "metrics.csv"
        cmd = [
            sys.executable, "scripts/PRISM.py", "--preproc_root", directory,
            "--workers", "1", "--per_video_csv", str(output),
        ]
        if args.paper_grid:
            cmd.extend(["--params_yaml", "config/paper-grid.yaml"])
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        with output.open(encoding="utf-8", newline="") as stream:
            metrics = next(csv.DictReader(stream))
        print("Synthetic pulse, 72 bpm, 10 seconds at 30 fps")
        print(f"Mean absolute error: {float(metrics['mae_ours']):.2f} bpm")
        print(f"Root mean squared error: {float(metrics['rmse_ours']):.2f} bpm")


if __name__ == "__main__":
    main()
