# Evaluating PRISM

PRISM estimates heart rate from RGB video without training a model. The evaluator takes preprocessed RGB face crops and a synchronized reference pulse. It produces one row of error metrics per sequence.

## Installation

Run commands from the repository root on Linux with Python 3.10 to 3.12. The demo generates ten seconds of RGB frames and a synchronized 72 bpm pulse locally. Expect a mean absolute error near zero on this synthetic signal.

### uv

```bash
uv run --python 3.12 python tools/demo.py
```

### pip

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python tools/demo.py
```

## Input format

Store each sequence as pairs of NumPy arrays. Number the chunks in time order.

```text
preprocessed/
  subject01_task01_input0.npy
  subject01_task01_label0.npy
  subject01_task01_input1.npy
  subject01_task01_label1.npy
```

| File suffix | Contents | Shape |
| --- | --- | --- |
| `_inputN.npy` | RGB frames | `(frames, height, width, 3)` |
| `_labelN.npy` | Reference PPG sampled at the video frame rate | `(frames,)` or equivalent after squeezing |

The evaluator pairs inputs and labels by directory, sequence prefix and chunk number. It stops if a file lacks a partner, a chunk number is duplicated or a file cannot be read. Each pair must have one reference sample per frame. Only the final pair may differ in length, in which case the evaluator trims the longer array at the end.

## Evaluate recordings

```bash
.venv/bin/python scripts/PRISM.py \
  --preproc_root preprocessed \
  --per_video_csv per_video_metrics.csv
```

The [default configuration](../config/defaults.yaml) assumes 30 Hz and consecutive 10-second windows. With the default bandpass filter, a final partial window needs at least 10 frames. The exclusion list matches sequence names in any directory. Use an empty list for data with overlapping names.

Use `--params_yaml` to override selected settings. For example, save the following as `local.yaml` for 60 Hz data with no exclusions.

```yaml
fs: 60.0
exclusions:
  list: []
```

Pass `--params_yaml local.yaml` to the evaluation command. Use `--config` to replace the entire base configuration.

The [paper's search parameters](../config/paper-grid.yaml) are available with `--params_yaml config/paper-grid.yaml`. This sets ten linearly spaced α values from 0.5 to 1, ten logarithmically spaced λ values from 0.01 to 1, and k = 1/3.

## Outputs

| CSV column | Meaning |
| --- | --- |
| `name` | Sequence prefix |
| `mae_ours`, `rmse_ours` | Mean absolute and root mean squared error in bpm |
| `mape_ours` | Mean absolute percentage error |
| `acc5_ours` | Percentage of windows within ±5 bpm of the reference |
| `selected_lambda`, `selected_alpha` | Smoothing and color projection parameters selected for the sequence |
| `score` | Selection objective for that parameter pair |

The final `AVG_ALL` row averages sequences. The paper averages participants. To compare with the paper, use the same recordings, preprocessing and experimental settings, and aggregate each participant's windows before averaging across participants.
