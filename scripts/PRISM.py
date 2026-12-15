#!/usr/bin/env python3
import argparse
import glob
import os
import re
import sys
from multiprocessing import get_context
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml
from core import PRISM, build_valid_slices, get_fft_hr

DEFAULT_NUM_THREADS = 1
THREAD_ENV_VARS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]

DEFAULT_PREPROC_ROOT = "./preprocessed"
DEFAULT_PER_VIDEO_CSV = "per_video_metrics.csv"
DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "config", "defaults.yaml"
)
DEFAULT_WORKERS = 32


_cli_threads = None
if "--num_threads" in sys.argv:
    idx = sys.argv.index("--num_threads")
    if idx + 1 < len(sys.argv):
        _cli_threads = int(sys.argv[idx + 1])
else:
    for arg in sys.argv:
        if arg.startswith("--num_threads="):
            _cli_threads = int(arg.split("=", 1)[1])
            break

# Worker processes inherit the thread limits.
_bootstrap_threads = int(os.environ.get("PRISM_NUM_THREADS", DEFAULT_NUM_THREADS))
if _cli_threads is not None:
    _bootstrap_threads = _cli_threads

for var in THREAD_ENV_VARS:
    if _cli_threads is not None:
        os.environ[var] = str(_bootstrap_threads)
    else:
        os.environ.setdefault(var, str(_bootstrap_threads))


def load_params(config_path, override_path=None):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        params = yaml.safe_load(f) or {}

    if override_path:
        with open(override_path, "r") as f:
            overrides = yaml.safe_load(f) or {}
        stack = [(params, overrides)]
        while stack:
            dst, src = stack.pop()
            for key, value in src.items():
                if isinstance(value, dict) and isinstance(dst.get(key), dict):
                    stack.append((dst[key], value))
                else:
                    dst[key] = value

    params["fs"] = float(params["fs"])
    params["window_size_sec"] = float(params["window_size_sec"])
    params["min_window_len_frames"] = int(params["min_window_len_frames"])

    prism = params["prism"]
    prism["lams"] = [float(x) for x in prism["lams"]]
    prism["alphas"] = [float(x) for x in prism["alphas"]]
    prism["c_band_low"] = list(map(float, prism["c_band_low"]))
    prism["c_band_high"] = list(map(float, prism["c_band_high"]))
    prism["k"] = float(prism["k"])

    fft = params.get("fft", {})
    use_bandpass = fft.get("use_bandpass", True)
    if isinstance(use_bandpass, str):
        use_bandpass = use_bandpass.strip().lower() in {"1", "true", "yes", "y"}
    params["fft"] = {"use_bandpass": bool(use_bandpass)}

    exclusions = params.get("exclusions") or {}
    exclude_list = exclusions.get("list") or []
    exclusions["list"] = [str(x) for x in exclude_list]
    params["exclusions"] = exclusions

    return params


def load_chunk(path):
    try:
        chunk = np.load(path)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"Cannot load chunk {path}: {exc}") from exc
    if not isinstance(chunk, np.ndarray) or not chunk.ndim or not chunk.size:
        raise ValueError(f"Expected a nonempty array in {path}")
    return chunk


def collect_sequences(preproc_root):
    # Scanning both streams also catches labels with no input.
    pattern = os.path.join(glob.escape(os.fspath(preproc_root)), "**", "*_*.npy")
    groups = {}
    for p in glob.iglob(pattern, recursive=True):
        m = re.fullmatch(r"(.+)_(input|label)(\d+)\.npy", os.path.basename(p))
        if not m:
            continue
        prefix = os.path.join(os.path.dirname(p), m.group(1))
        kind, idx = m.group(2), int(m.group(3))
        groups.setdefault(prefix, {"inputs": [], "labels": []})
        groups[prefix][kind + "s"].append((idx, p))
    return groups


def sort_and_validate_chunks(prefix, grp):
    indices = {}
    for kind, chunks in grp.items():
        chunks.sort()
        indices[kind] = {idx for idx, _ in chunks}
        if len(indices[kind]) != len(chunks):
            raise ValueError(f"Duplicate chunk index in {kind} for {prefix}")
    inputs, labels = indices["inputs"], indices["labels"]
    if inputs != labels:
        raise ValueError(
            f"Unpaired chunks for {prefix}: missing inputs {sorted(labels - inputs)}, "
            f"missing labels {sorted(inputs - labels)}"
        )


def load_sequence(grp):
    """Load matched pairs in time order, allowing a partial final pair."""
    frames, reference = [], []
    last_index = grp["inputs"][-1][0]
    for (idx, input_path), (_, label_path) in zip(grp["inputs"], grp["labels"], strict=True):
        data = load_chunk(input_path)
        labels = np.atleast_1d(load_chunk(label_path).squeeze())
        if labels.ndim != 1:
            raise ValueError(f"Expected one reference sample per frame in {label_path}")
        # Only the last pair can differ in length without shifting later samples.
        if idx != last_index and len(data) != len(labels):
            raise ValueError(
                f"Unequal chunk lengths: {input_path} has {len(data)} frames, "
                f"{label_path} has {len(labels)} samples"
            )
        n = min(len(data), len(labels))
        frames.append(data[:n, ..., :3] if data.ndim == 4 else data[:n])
        reference.append(labels[:n])
    return np.concatenate(frames).astype("float32"), np.concatenate(reference).astype("float32")


def eval_one(job):
    prefix, grp, cfg = job
    fs = float(cfg["fs"])
    prism_cfg = cfg["prism"]
    fft_cfg = cfg["fft"]

    data_input, labels_input = load_sequence(grp)
    N = len(data_input)

    out_dict = PRISM(
        prefix=prefix,
        data_or_rgb=data_input,
        fs=fs,
        labels_input=labels_input,
        lams=prism_cfg["lams"],
        alphas=prism_cfg["alphas"],
        k=prism_cfg["k"],
        C_band_low=prism_cfg["c_band_low"],
        C_band_high=prism_cfg["c_band_high"],
        win_size_sec=cfg["window_size_sec"],
        min_window_len_frames=cfg["min_window_len_frames"],
        fft_params=fft_cfg,
    )
    bvp_prism = out_dict["best_bvp"]

    gt_vals = []
    pred_prism_vals = []

    for sl in build_valid_slices(
        N, fs, cfg["window_size_sec"], cfg["min_window_len_frames"], fft_cfg
    ):
        gt_vals.append(get_fft_hr(labels_input[sl], fs=fs, **fft_cfg))
        pred_prism_vals.append(get_fft_hr(bvp_prism[sl], fs=fs, **fft_cfg))

    gt = np.asarray(gt_vals, dtype=float)
    pred_prism = np.asarray(pred_prism_vals, dtype=float)

    if gt.size == 0:
        mae_ours = rmse_ours = mape_ours = acc_ours = np.nan
    else:
        diff = pred_prism - gt
        abs_diff = np.abs(diff)
        mae_ours = float(np.mean(abs_diff))
        rmse_ours = float(np.sqrt(np.mean(diff ** 2)))
        ape = np.where(gt > 0, abs_diff / gt, 0.0)
        mape_ours = float(np.mean(ape) * 100.0)
        acc_ours = float(100.0 * np.mean(abs_diff <= 5.0))

    name = os.path.basename(prefix)
    return {
        "name": name,
        "mae_ours": float(mae_ours),
        "rmse_ours": float(rmse_ours),
        "mape_ours": float(mape_ours),
        "acc5_ours": float(acc_ours),
        "selected_lambda": out_dict.get("best_lam"),
        "selected_alpha": out_dict.get("best_alpha"),
        "score": out_dict.get("best_score"),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Run PRISM evaluation on preprocessed *_input*.npy and *_label*.npy sequences."
    )
    ap.add_argument(
        "--preproc_root",
        default=DEFAULT_PREPROC_ROOT,
        help="Root with *_input*.npy and *_label*.npy",
    )
    ap.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="Path to base YAML config.",
    )
    ap.add_argument(
        "--params_yaml",
        type=str,
        default=None,
        help="YAML overrides merged on top of --config.",
    )
    ap.add_argument(
        "--per_video_csv",
        type=str,
        default=DEFAULT_PER_VIDEO_CSV,
        help="Output CSV with per-video metrics",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel workers (overrides default)",
    )
    ap.add_argument(
        "--num_threads",
        type=int,
        default=_bootstrap_threads,
        help="Threads for BLAS/OMP (overrides PRISM_NUM_THREADS env)",
    )
    args = ap.parse_args()

    params = load_params(args.config, args.params_yaml)
    groups = collect_sequences(args.preproc_root)
    if not groups:
        raise SystemExit("No sequences found under preproc_root")

    # Exclusions match sequence basenames, regardless of the dataset directory.
    exclusion_list = params.get("exclusions", {}).get("list", [])
    if exclusion_list:
        baseprefixes = {
            os.path.basename(prefix.rstrip(os.sep)) for prefix in groups.keys()
        }
        if baseprefixes.intersection(exclusion_list):
            before = len(groups)
            groups = {
                prefix: grp
                for prefix, grp in groups.items()
                if os.path.basename(prefix.rstrip(os.sep)) not in exclusion_list
            }
            after = len(groups)
            print(
                f"[INFO] Excluded {before - after} sequences using config exclusions; remaining: {after}"
            )
        else:
            print("[INFO] Config exclusion list did not match dataset; no exclusions applied.")

    for prefix, grp in groups.items():
        sort_and_validate_chunks(prefix, grp)
    jobs = [(prefix, grp, params) for prefix, grp in groups.items()]
    print(f"[INFO] Running {len(jobs)} sequences")

    workers = args.workers if args.workers is not None else DEFAULT_WORKERS
    workers = max(1, int(workers))
    chunksize = max(1, len(jobs) // (workers * 8))

    results = []
    ctx = get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        for out in tqdm(
            pool.imap_unordered(eval_one, jobs, chunksize=chunksize),
            total=len(jobs),
            ncols=80,
        ):
            results.append(out)

    rows = [r for r in results if r]
    df = pd.DataFrame(rows)
    summary_row = df.mean(numeric_only=True).to_dict()
    summary_row["name"] = "AVG_ALL"
    df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)

    print(df.tail())
    df.to_csv(args.per_video_csv, index=False)
    print(f"Saved per-video metrics to: {args.per_video_csv}")


if __name__ == "__main__":
    main()
