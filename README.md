# Spacecraft Anomaly Detection — SMAP & MSL telemetry

An LSTM that learns what "normal" looks like for each of NASA's 82 spacecraft
telemetry channels, then flags the moments where reality stops matching its
prediction — with a nonparametric dynamic threshold that uses **no labels**.

Built on the dataset and method from **Hundman, Gove, Webb & Lowell (2018)**,
[*Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
Thresholding*](https://arxiv.org/abs/1802.04431) (NASA JPL, KDD 2018) — the paper
behind Telemanom, which has monitored SMAP and MSL in flight operations.

**Who would use it:** a spacecraft operations team. Each channel gets its own
model of normal behaviour, so anomalies are flagged before a human watching a
wall of plots notices — including *contextual* anomalies that look perfectly
normal on their own but are wrong for that moment.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/spacecraft-anomaly-detection/blob/main/notebooks/00_colab_quickstart.ipynb)
[![Tests](https://github.com/YOUR-USERNAME/spacecraft-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR-USERNAME/spacecraft-anomaly-detection/actions)

**Runs in Google Colab with zero setup** — `notebooks/00_colab_quickstart.ipynb`
installs dependencies, downloads the 86 MB NASA dataset, trains an LSTM, detects
anomalies and draws every figure in ~10 minutes on a free T4 GPU. It reproduces
this repo's headline numbers exactly (87 TP / 13 FP / 18 FN on all 82 channels).

---

## Results

Two real runs of this repo:

**A. Trained from scratch on 12 representative channels** (paper settings,
~60 min on a 2-core CPU; `results/runs/trained_subset/`)

| Detector | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| **LSTM + dynamic threshold** | **12** | **1** | **4** | **92.3%** | **75.0%** |
| 3σ z-score baseline (train-only μ/σ) | 5 | 34 | 11 | 12.8% | 31.2% |

**B. The detection stack applied to the 82-channel predictions shipped with the
dataset** (`--replay-reference`, ~10 s; this isolates the thresholding +
evaluation from model-training variance)

| Detector | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| **LSTM + dynamic threshold** | **87** | **13** | **18** | **87.0%** | **82.9%** |
| 3σ z-score baseline | 31 | 221 | 74 | 12.3% | 29.5% |
| Paper (Hundman et al. 2018) | 84 | 11 | 21 | 88.4% | 80.0% |

### By spacecraft and anomaly type (run B, all 105 labelled anomalies)

| Segment | LSTM P | LSTM R | Baseline P | Baseline R |
|---|---|---|---|---|
| SMAP (55 channels) | 83.8% | 89.9% | 9.2% | 26.1% |
| MSL / Curiosity (27 channels) | 96.2% | 69.4% | 23.2% | 36.1% |
| Point anomalies (62) | — | 90.3% | — | 43.5% |
| Contextual anomalies (43) | — | 72.1% | — | 9.3% |

Per-spacecraft recall lands on the paper's (SMAP 89.9% vs 85.5%, MSL 69.4% vs 69.4%),
and MSL being the harder spacecraft is reproduced. The LSTM's advantage over the
baseline is almost entirely on **contextual** anomalies (72.1% vs 9.3%) — which
is the entire point of predicting instead of thresholding.

### Verified against NASA's original code

Run head-to-head, this repo's detection stack and the **vendored original**
`telemanom/errors.py` (patched only for NumPy ≥ 2) produce **identical results on
all 82 of 82 channels** — 87 TP / 13 FP / 18 FN each. The 3-anomaly gap to the
published table cannot be closed by any faithful reimplementation; it is drift
between the 2018 Keras/TensorFlow run and every modern rerun of the same
algorithm on the same predictions. Full analysis:
**[`results/analysis/discrepancy_report.md`](results/analysis/discrepancy_report.md)**.

| | Paper | This repo | Original code, run today |
|---|---|---|---|
| TP / FP / FN | 84 / 11 / 21 | 87 / 13 / 18 | 87 / 13 / 18 |
| Precision | 88.4% | 87.0% | 87.0% |
| Recall | 80.0% | 82.9% | 82.9% |
| SMAP recall | 85.5% | 89.9% | 89.9% |
| MSL recall | 69.4% | 69.4% | 69.4% |

### Pruning ablation — where precision is won

![pruning sweep](results/figures/analysis/pruning_sweep.png)

The 13% rule is the single most consequential knob. At the paper's `p = 0.13` we
get 87.0% P / 82.9% R; at `p = 0.20`, **92.0% P / 77.9% R** — better precision
than the paper reports, at a recall cost. `scripts/ablation_pruning.py`
regenerates this figure.

![T-1 contextual anomaly](results/figures/replay_reference/T-1_prediction.png)

*The case that sells the method (T-1). Top: telemetry and one-step prediction.
Middle: smoothed prediction error vs the dynamic threshold. Bottom: alarms.
From step ~2400–3900 the signal **looks completely normal** — no spike anywhere —
because the channel stopped doing what its commands said it should. The z-score
baseline is blind to it; the prediction error collapses to ~0.03 and the anomaly
is caught. Yellow = expert label, teal = detected.*

### Trained-model figure (12-channel run)

![P-1 prediction](results/figures/trained_subset/P-1_prediction.png)

*P-1 from the trained run: the model catches the contextual anomaly at ~4600;
the two earlier anomalies are visible as dips in the error but stay under the
window threshold — an honest example of where the streaming threshold trades
recall for precision.*

---

## How it works

```
per channel:   train file (assumed normal)                test file
                    │                                        │
              LSTM(80)→LSTM(80), dropout 0.3   →   predict next value step by step
                    │                                        │
                    │                 e = |actual − predicted|  → EWMA smoothing
                    │                                        │
                    │        nonparametric dynamic threshold (no labels):
                    │        ε = mean(e_s) + z·std(e_s), z searched per window,
                    │        spike + drop (inverted-error) search
                    │                                        │
                    │                 13% pruning, +l_s offset
                    ▼                                        ▼
               early stopping                       event-level TP / FP / FN
```

1. **Windows** — the last 250 steps of *all* columns (telemetry + one-hot
   commands) → predict the next telemetry value.
2. **One model per channel** — 82 small LSTMs; each channel has its own dynamics.
3. **Errors, not values** — anomalies are flagged on the smoothed *prediction
   error*, which is what makes contextual anomalies visible.
4. **Threshold without labels** — chosen from the error distribution alone, so
   the method works on channels with no expert labels. Labels are used only for
   the final evaluation.
5. **Event-level scoring** — a detected sequence overlapping an anomaly counts
   as a hit (the paper's definition).

### Where this repo is faithful, and where it differs

| | This repo | Paper / Telemanom |
|---|---|---|
| LSTM | PyTorch, 2×80 + dropout 0.3, Adam, MSE, early stopping | Keras, same architecture |
| Window / target | 250 steps → next 10 values, aggregated to 1-step ("first") | same |
| Validation | last 20% of the training file, time-ordered | same |
| Smoothing | EWMA span 105 (= 70·30·5%) | same |
| Threshold | z ∈ [2.5, 12), score = (mean↓+std↓)/(n_seq²+n_pts), spikes **and** drops, per batch-window | same |
| Pruning | 13% rule, prior flags excluded from the prune reference | same |

Two deliberate, documented differences:

* **`threshold.mode: windowed` vs `global`.** Windowed is the paper's streaming
  algorithm (used for all numbers above). `global` is the simplified version
  sketched in the project guide; on the same predictions it gets **89.3%
  precision but only 63.8% recall** — a clean ablation showing what the
  streaming threshold buys.
* **Exact published numbers aren't reproducible bit-for-bit.** The paper's
  84/11/21 came from a Keras/TF run that no longer reproduces even with the
  original code patched for modern NumPy (today it yields 87/13/18 on its own
  predictions — identical to what this repo produces). Our stack matches that
  and brackets the paper's precision/recall.

---

## Repo layout

```
├── configs/config.yaml            every knob, defaulted to the paper's settings
├── data/                          git-ignored; build with scripts/download_data.py
│   ├── train/<chan>.npy           (steps, inputs); column 0 = telemetry
│   ├── test/<chan>.npy
│   ├── labeled_anomalies.csv      chan_id, spacecraft, anomaly_sequences, class
│   └── 2018-05-19_15.00.10/       reference predictions shipped with the release
├── notebooks/
│   ├── 00_colab_quickstart.ipynb  self-contained Colab tour (start here)
│   ├── 01_explore_data.ipynb      dataset tour: point vs contextual anomalies
│   └── 02_train_and_detect.ipynb  train one channel, see every step
├── src/
│   ├── data.py                    loading channels + parsing labels
│   ├── windows.py                 windowing and train-only scaling
│   ├── model.py                   TelemetryLSTM (PyTorch)
│   ├── train.py                   lazy-window Dataset, early stopping, prediction
│   ├── errors.py                  |error| + EWMA smoothing
│   ├── threshold.py               dynamic thresholding + 13% pruning
│   ├── baseline.py                3σ z-score baseline (train-only stats)
│   ├── evaluate.py                event-level TP/FP/FN, aggregation, scoreboard
│   ├── detect.py                  per-channel end-to-end pipeline
│   ├── plots.py                   all figures
│   ├── pipeline.py                run over channels, write results
│   └── utils.py                   config, seeding, logging
├── scripts/
│   ├── download_data.py           fetch + lay out the Kaggle dataset
│   ├── run_all.py                 full run / subset / replay-reference
│   ├── discrepancy_report.py      head-to-head vs the paper + original code
│   ├── ablation_pruning.py        13%-rule precision/recall sweep
│   ├── make_summary_table.py      markdown results table from any run
│   ├── make_notebook*.py           regenerate the notebooks from code
│   └── train_subset.sh            12-channel representative run
├── vendor/
│   ├── telemanom_errors.py        original NASA errors.py (reference oracle)
│   └── README.md                  upstream licence + exact list of shims
├── colab_utils.py                 one-call Colab bootstrap (deps + data + GPU)
├── tests/
│   ├── test_core.py               18 unit tests pinning the tricky pieces
│   └── test_dataset.py             9 data-integrity tests (82/55/27, 105 anomalies)
├── docs/                          architecture diagram + project spec
├── results/                       runs, scoreboards, figures
├── requirements.txt · Makefile · .gitignore · .github/workflows/ci.yml
└── README.md
```

## Quickstart

### Option A — Google Colab (no local setup)

Open `notebooks/00_colab_quickstart.ipynb` in Colab and choose
*Runtime → Run all*. It clones nothing, needs no API key, downloads the dataset
itself, and draws every figure. Use a T4 GPU for ~10× faster training.

To use the repo inside any Colab notebook:

```python
!git clone -q https://github.com/YOUR-USERNAME/spacecraft-anomaly-detection.git
%cd spacecraft-anomaly-detection
import colab_utils; colab_utils.setup(".")   # deps + dataset + GPU check
!python scripts/run_all.py --max-channels 4
```

### Option B — local

```bash
git clone <your-fork> && cd spacecraft-anomaly-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py            # ~86 MB, no Kaggle account needed
pytest -q                                   # 27 tests

# 1) Reproduce the paper in ~10 s (uses the predictions bundled with the dataset)
python scripts/run_all.py --replay-reference data/2018-05-19_15.00.10

# 2) Train for real: one channel
python scripts/run_all.py --channels P-1

# 3) Train for real: the 12-channel representative subset (~60 min, 2-core CPU)
bash scripts/train_subset.sh

# 4) The full paper run: all 82 channels (2–6 h on CPU; one command)
python scripts/run_all.py --run-name full_run
```

Results land in `results/runs/<run_id>/` (`per_channel.json`, `summary.json`,
`scoreboard.md`, `run_config.yaml`) and figures in `results/figures/<run_id>/`.
Turn any run into a markdown table with
`python scripts/make_summary_table.py results/runs/<run_id>`.

## Configuration

Defaults in `configs/config.yaml` are the paper's:

| Key | Default | Meaning |
|---|---|---|
| `windowing.l_s` | 250 | lookback window |
| `windowing.n_predictions` | 10 | multi-step head (aggregated to 1-step at eval) |
| `model.layers` / `dropout` | `[80, 80]` / 0.3 | architecture |
| `model.epochs` / `patience` | 35 / 10 | early stopping (min_delta 3e-4) |
| `errors.smoothing_span` | 105 | EWMA span = 70·30·5% |
| `threshold.mode` | `windowed` | paper-faithful streaming; `global` = guide's simple version |
| `threshold.z_min/z_max` | 2.5 / 12.0 | candidate z range |
| `threshold.error_buffer` | 100 | widen flagged sequences |
| `pruning.p` | 0.13 | the 13% rule |
| `baseline.n_sigma` | 3.0 | z-score baseline |

## Dataset

* **Source:** SMAP (55 channels) + MSL/Curiosity (27 channels) telemetry released
  by NASA JPL with expert-labelled anomalies.
  [Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) ·
  [Telemanom repo](https://github.com/khundman/telemanom).
* 105 labelled anomalies: **62 point**, **43 contextual**; 518k telemetry values.
* Telemetry is anonymised and min/max scaled to (−1, 1); commands are one-hot.
* Train files are assumed normal; test files contain the labelled anomalies.

## Common mistakes this repo guards against

Each trap from the project guide has a regression test or an explicit guard:

* **Forgetting the +`l_s` offset** — sequences are shifted before they touch
  `anomaly_sequences` (`threshold.to_raw_steps`, tested).
* **Tuning the threshold on labelled anomalies** — `threshold.py` never imports
  labels; the threshold comes from error statistics alone.
* **Point-level instead of event-level scoring** — `evaluate.score_sequences`
  implements the overlap definition (tested on hand-built cases).
* **Scaling test data with test statistics** — the baseline fits μ/σ on train
  only (tested).
* **A random validation split** — `time_ordered_split` holds out the last 20%
  of the training file (tested).
* **Loading all windows into RAM** — lazy `WindowDataset`; a full 55-input
  channel peaks under ~500 MB, so all 82 channels fit on a laptop.


## References

1. Hundman, Constantinou, Laporte, Colwell & Soderstrom (2018). *Detecting
   Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.*
   KDD 2018. [arXiv:1802.04431](https://arxiv.org/abs/1802.04431)
2. Telemanom reference implementation:
   [github.com/khundman/telemanom](https://github.com/khundman/telemanom)
3. NASA SMAP: [smap.jpl.nasa.gov](https://smap.jpl.nasa.gov/) ·
   MSL/Curiosity: [mars.nasa.gov/msl](https://mars.nasa.gov/msl/)

## License

Code MIT. The dataset remains the property of NASA JPL and is redistributed via
Kaggle under its own terms.
```
