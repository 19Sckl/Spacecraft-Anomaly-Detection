#!/usr/bin/env python3
"""Generate every explanatory figure in ``visuals/``.

Two kinds of figure end up here, and they are labelled differently on purpose:

* **Method figures** (pipeline, architecture, threshold mechanics, pruning, event
  scoring, anomaly types, dataset card) illustrate *how the algorithm works* and
  the *published results*. They contain no fabricated measurements.
* **Demonstration figures** run synthetic telemetry through the repo's real code
  (`src.errors`, `src.threshold`, `src.evaluate`) so the mechanics are shown
  working end to end. Those panels carry a footer saying the signal is
  synthetic -- they demonstrate behaviour, they are not NASA data.

The real per-channel plots come from an actual run; see ``results/README.md``.

Usage::

    python scripts/make_visuals.py                # write into ./visuals
    python scripts/make_visuals.py --out-dir X    # elsewhere
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src.errors import smoothed_errors  # noqa: E402
from src.evaluate import score_sequences  # noqa: E402
from src.threshold import ThresholdConfig, detect_sequences, to_raw_steps  # noqa: E402

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------
INK = "#1b1b1b"
MUTED = "#6b7280"
GRID = "#e5e7eb"
TEAL = "#2a9d8f"
TEAL_L = "#a8dadc"
AMBER = "#ffd166"
AMBER_D = "#e9a100"
CORAL = "#e76f51"
RED = "#c1121f"
BLUE = "#1f77b4"
DARK = "#264653"
PANEL = "#f8f9fa"

STYLE = {
    "figure.dpi": 220,
    "savefig.dpi": 220,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#c9ccd1",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
}

SYNTHETIC_NOTE = "Illustrative: synthetic telemetry pushed through the repo's real detection code - not NASA data."


def _style() -> None:
    plt.rcParams.update(STYLE)


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    _palettise(path)
    print(f"  wrote {path.name}  ({path.stat().st_size / 1024:.0f} KB)")
    return path


def _palettise(path: Path, colors: int = 128) -> None:
    """Re-encode a figure as a 128-colour PNG.

    These are flat diagram and line-art figures, so a palette costs nothing
    visible (~2.6 MB -> ~0.9 MB for the set) and keeps the gallery cheap to
    clone. Skipped silently when Pillow is unavailable -- the PNG matplotlib
    already wrote is perfectly good, just larger.
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - optional dependency
        return
    img = Image.open(path).convert("RGB")
    img = img.quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                       dither=Image.Dither.NONE)
    img.save(path, optimize=True)


def _footnote(fig, text: str, y: float = 0.005) -> None:
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=7.2,
             color=MUTED, style="italic")


def _box(ax, x, y, w, h, title, body="", fc="#ffffff", ec=TEAL, lw=1.4,
         title_color=INK, body_size=8.0, title_size=9.3, pad=0.008):
    """Rounded box with a bold title and optional smaller body text."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.018",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2,
    ))
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_size, color=MUTED, zorder=3, linespacing=1.45)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color,
                zorder=3, linespacing=1.45)


def _arrow(ax, p0, p1, color=MUTED, lw=1.5, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=13, linewidth=lw,
        color=color, zorder=1, shrinkA=2, shrinkB=2,
        connectionstyle=f"arc3,rad={rad}",
    ))


# ---------------------------------------------------------------------------
# 1. Pipeline
# ---------------------------------------------------------------------------
def fig_pipeline(out_dir: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "How it works: one LSTM per telemetry channel",
            ha="center", va="top", fontsize=13.5, fontweight="bold")
    ax.text(0.5, 0.905,
            "Train on normal data, predict the next value, and flag where the prediction error "
            "becomes abnormal.",
            ha="center", va="top", fontsize=9.2, color=MUTED)

    # --- top row: data -> model -> prediction
    row1, h1, w1 = 0.60, 0.155, 0.20
    xs1 = [0.02, 0.265, 0.510, 0.755]
    labels1 = [
        ("Training file", "assumed normal\n(no labels used)", BLUE, "#eef4fb"),
        ("LSTM (80, 80)", "dropout 0.3\nearly stopping", TEAL, "#eef7f5"),
        ("Forecast", "next 10 values\n-> 1 per step", DARK, "#f1f4f5"),
        ("Prediction error", "e = |actual - predicted|", CORAL, "#fdf0ec"),
    ]
    for x, (t, b, ec, fc) in zip(xs1, labels1):
        _box(ax, x, row1, w1, h1, t, b, ec=ec, fc=fc)
    for i in range(3):
        _arrow(ax, (xs1[i] + w1, row1 + h1 / 2), (xs1[i + 1], row1 + h1 / 2))

    # --- second row: smoothing -> threshold -> pruning -> alarms
    row2, h2 = 0.28, 0.155
    xs2 = [0.02, 0.265, 0.510, 0.755]
    labels2 = [
        ("EWMA smoothing", "span 105 = 70 x 30 x 5%", CORAL, "#fdf0ec"),
        ("Dynamic threshold", "eps = mean + z*std\nz searched per window", TEAL, "#eef7f5"),
        ("13% pruning", "drop sequences that\nbarely stand out", AMBER_D, "#fff8e6"),
        ("Alarm sequences", "shifted by +l_s\ninto test steps", TEAL, "#eef7f5"),
    ]
    for x, (t, b, ec, fc) in zip(xs2, labels2):
        _box(ax, x, row2, w1, h2, t, b, ec=ec, fc=fc)
    for i in range(3):
        _arrow(ax, (xs2[i] + w1, row2 + h2 / 2), (xs2[i + 1], row2 + h2 / 2))

    # connector: end of row 1 -> start of row 2
    _arrow(ax, (0.90, row1), (0.90, row2 + h2 / 2), color=MUTED, rad=-0.35)
    _arrow(ax, (0.90, row2 + h2 / 2), (xs2[0] + w1, row2 + h2 / 2), color=MUTED)

    # --- bottom: evaluation
    _box(ax, 0.24, 0.055, 0.52, 0.135,
         "Event-level scoring (labels used ONLY here)",
         "a true anomaly counts as found if any alarm sequence overlaps it\n"
         "TP / FP / FN  ->  precision, recall, per spacecraft and per anomaly class",
         ec=DARK, fc=PANEL)
    _arrow(ax, (0.40, row2), (0.40, 0.19), color=MUTED)
    _arrow(ax, (0.83, row2), (0.73, 0.19), color=MUTED, rad=0.25)

    ax.text(0.5, 0.012,
            "No labels anywhere in the loop above the evaluation box: the threshold is chosen "
            "from the error distribution alone.",
            ha="center", fontsize=8.2, color=MUTED, style="italic")
    return _save(fig, out_dir, "01_pipeline.png")


# ---------------------------------------------------------------------------
# 2. Point vs contextual anomalies  (the core motivation)
# ---------------------------------------------------------------------------
def _base_signal(n: int, rng) -> np.ndarray:
    """A plausible command-driven telemetry trace: slow drift + cyclic response."""
    t = np.linspace(0, 11 * np.pi, n)
    base = 0.55 * np.sin(t) + 0.22 * np.sin(2.7 * t + 0.6) + 0.10 * np.sin(0.35 * t)
    return base + rng.normal(scale=0.012, size=n)


def fig_anomaly_types(out_dir: Path) -> Path:
    _style()
    rng = np.random.default_rng(7)
    n = 1600
    smooth = _base_signal(n, rng)

    point = smooth.copy()
    point[820:850] += 1.5  # a visible spike

    # contextual: telemetry looks perfectly healthy, it just stops matching the
    # command-driven rhythm -- no amplitude signature at all
    ctx = smooth.copy()
    cycle = 0.55 * np.sin(np.linspace(0, 11 * np.pi, n))
    ctx[600:1150] = smooth[600:1150] - cycle[600:1150] * 0.9 + 0.02

    fig, axes = plt.subplots(2, 1, figsize=(12.4, 6.4), sharex=True)

    ax = axes[0]
    ax.axvspan(820, 850, color=AMBER, alpha=0.45, lw=0, zorder=0,
               label="labelled point anomaly")
    ax.plot(point, lw=0.85, color=INK, zorder=3, label="telemetry")
    ax.set_ylabel("scaled value")
    ax.set_ylim(point.min() - 0.25, point.max() + 0.42)
    ax.set_title("Point anomaly  -  values leave the normal range  (62 of the 105 labelled anomalies)")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none")
    ax.annotate("a threshold on the raw value catches this one",
                xy=(843, point[843]), xytext=(920, point.max() + 0.24),
                fontsize=8.6, color=MUTED, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1,
                                connectionstyle="arc3,rad=-0.2"))

    ax = axes[1]
    ax.axvspan(600, 1150, color=AMBER, alpha=0.32, lw=0, zorder=0,
               label="labelled contextual anomaly")
    ax.plot(smooth, lw=0.9, color=BLUE, ls="--", alpha=0.8, zorder=2,
            label="what the commands predict")
    ax.plot(ctx, lw=0.9, color=INK, zorder=3, label="telemetry")
    ax.set_ylabel("scaled value")
    ax.set_xlabel("test step")
    ax.set_ylim(ctx.min() - 0.2, ctx.max() + 0.42)
    ax.set_title("Contextual anomaly  -  every value is in range, but out of step with context  (43 of 105)")
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none")

    fig.tight_layout()
    _footnote(fig, SYNTHETIC_NOTE)
    return _save(fig, out_dir, "02_anomaly_types.png")


# ---------------------------------------------------------------------------
# 3. Detection walkthrough (real repo code)
# ---------------------------------------------------------------------------
def _demo_channel(seed: int = 3, n: int = 3200):
    """Synthetic telemetry + a plausible forecast, with one contextual anomaly."""
    rng = np.random.default_rng(seed)
    truth = _base_signal(n, rng)
    # the "model" tracks the rhythm but loses the channel during the anomaly
    pred = truth.copy()
    pred += rng.normal(scale=0.02, size=n)
    pred[1450:1620] = truth[1450:1620] - 0.42 * np.sin(
        np.linspace(0, 11 * np.pi, n))[1450:1620]
    truth[1450:1620] += 0.30
    return truth, pred, [[1450, 1620]]


def fig_walkthrough(out_dir: Path) -> Path:
    _style()
    l_s = 250
    truth, pred, truth_seqs = _demo_channel()
    # smooth from l_s onward, exactly as src/detect.py does (the first l_s file
    # steps never receive a prediction), so no synthetic warm-up flat line appears
    e_s = smoothed_errors(truth[l_s:], pred[l_s:], l_s=l_s, span=105, warmup_fill=True)
    cfg = ThresholdConfig()
    res = detect_sequences(e_s, truth, l_s, cfg)
    pred_seqs = to_raw_steps(res.sequences, l_s)
    score = score_sequences(pred_seqs, truth_seqs)

    x = np.arange(len(truth))
    fig, axes = plt.subplots(
        4, 1, figsize=(13, 9), sharex=True,
        gridspec_kw={"height_ratios": [2.3, 1.5, 2.0, 0.8]},
    )

    # (a) telemetry vs forecast
    ax = axes[0]
    ax.plot(x, truth, lw=1.5, color=INK, zorder=2)
    ax.plot(x, pred, lw=0.7, color=CORAL, ls=(0, (2, 1.4)), zorder=3)
    for a, b in truth_seqs:
        ax.axvspan(a, b, color=AMBER, alpha=0.40, lw=0, zorder=0)
    for a, b in pred_seqs:
        ax.axvspan(a, b, color=TEAL, alpha=0.20, lw=0, zorder=0)
    ax.set_ylabel("value")
    ax.set_title("1  Telemetry and one-step forecast: the model tracks normal behaviour, then misses")
    ax.legend(handles=[
        plt.Line2D([], [], color=INK, lw=1.2, label="actual telemetry"),
        plt.Line2D([], [], color=CORAL, lw=1.0, ls=(0, (2, 1.4)),
                   label="LSTM forecast (1 step ahead)"),
        mpatches.Patch(color=AMBER, label="expert label"),
        mpatches.Patch(color=TEAL, alpha=0.35, label="detected (alarm sequence)"),
    ], loc="lower left", ncol=4, frameon=True, facecolor="white",
        framealpha=0.92, edgecolor="none", fontsize=8.0)

    # (b) raw error
    ax = axes[1]
    err = np.abs(truth - pred)
    ax.plot(x, err, lw=0.7, color=MUTED, alpha=0.85, zorder=3)
    for a, b in truth_seqs:
        ax.axvspan(a, b, color=AMBER, alpha=0.40, lw=0, zorder=0)
    ax.set_ylabel("|error|")
    ax.set_title("2  Raw prediction error - noisy, hard to threshold directly")

    # (c) smoothed error + thresholds
    ax = axes[2]
    x_e = np.arange(l_s, l_s + len(e_s))   # e_s starts at step l_s, like the pipeline
    ax.plot(x_e, e_s, lw=1.0, color=RED, label="smoothed error  $e_s$  (EWMA span 105)")
    if res.epsilons:
        eps = np.asarray(res.epsilons, dtype=float)
        ax.axhline(float(np.median(eps)), color=INK, ls="--", lw=1.3,
                   label="threshold  $\\epsilon$ = mean + z·std   (z searched per window)")
        ax.fill_between(x_e, float(np.median(eps)), e_s.max() * 1.05,
                        where=e_s > np.median(eps), color=TEAL, alpha=0.10, lw=0)
    for a, b in truth_seqs:
        ax.axvspan(a, b, color=AMBER, alpha=0.40, lw=0, zorder=0)
    ax.set_ylabel("smoothed |error|")
    ax.set_ylim(0, float(np.max(e_s)) * 1.62)
    ax.set_title("3  EWMA smoothing, then a threshold picked from the error's own distribution")
    ax.legend(loc="upper right", frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none", fontsize=8.0)
    ax.annotate("spike AND drop are searched: 43 of the 105 anomalies\n"
                "are dips below the prediction, caught via the inverted error",
                xy=(l_s + 40, float(np.max(e_s)) * 1.42), fontsize=8.2,
                color=MUTED, va="center", ha="left", linespacing=1.5)

    # (d) alarm strip
    ax = axes[3]
    flags = np.zeros(len(truth), dtype=bool)
    for a, b in pred_seqs:
        flags[max(0, a): min(len(truth), b + 1)] = True
    ax.fill_between(x, flags.astype(float), step="mid", color=TEAL, alpha=0.85, lw=0)
    for a, b in truth_seqs:
        ax.axvspan(a, b, color=AMBER, alpha=0.40, lw=0, zorder=0)
    ax.set_yticks([])
    ax.set_ylabel("alarm")
    ax.set_xlabel("test step")
    ax.set_title(
        f"4  Alarm sequences  ->  event-level score:  TP {score.tp}   FP {score.fp}   FN {score.fn}"
    )

    fig.tight_layout()
    _footnote(fig, SYNTHETIC_NOTE + "  Generated by src/errors.py, src/threshold.py, src/evaluate.py.")
    return _save(fig, out_dir, "03_detection_walkthrough.png")


# ---------------------------------------------------------------------------
# 4. Threshold mechanics
# ---------------------------------------------------------------------------
def fig_threshold_mechanics(out_dir: Path) -> Path:
    _style()
    rng = np.random.default_rng(11)
    e_s = rng.gamma(shape=2.4, scale=0.075, size=900)
    e_s[380:440] += np.linspace(0.25, 0.95, 60)
    mu, sd = float(e_s.mean()), float(e_s.std())
    zs = np.arange(2.5, 10.0, 0.5)

    from src.threshold import consec

    def objective(e, eps):
        pruned = e[e < eps]
        flagged = np.flatnonzero(e >= eps)
        if len(flagged) == 0 or len(pruned) < 2:
            return np.nan, 0, 0
        buff = np.arange(1, 100)
        idx = np.unique(np.concatenate(
            [flagged + b for b in buff] + [flagged - b for b in buff] + [flagged]))
        idx = idx[(idx >= 0) & (idx < len(e))]
        seqs = [s for s in consec(idx) if s[1] > s[0]]
        mean_dec = (mu - pruned.mean()) / (mu + 1e-12)
        sd_dec = (sd - pruned.std()) / (sd + 1e-12)
        score = (mean_dec + sd_dec) / (len(seqs) ** 2 + len(idx))
        return score, len(idx), len(seqs)

    scores = np.array([objective(e_s, mu + z * sd)[0] for z in zs])
    best_i = int(np.nanargmax(scores))
    best_z = zs[best_i]
    best_eps = mu + best_z * sd

    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.50, wspace=0.40)

    # (a) the trace with candidate thresholds
    ax = fig.add_subplot(gs[0, :])
    ax.plot(e_s, lw=0.9, color=MUTED, alpha=0.9, label="smoothed error $e_s$")
    for z, alpha in [(2.5, 0.30), (5.0, 0.30), (9.5, 0.30)]:
        ax.axhline(mu + z * sd, color=BLUE, ls=":", lw=1.0, alpha=alpha)
    ax.axhline(best_eps, color=TEAL, lw=2.0,
               label=f"chosen $\\epsilon$  (z = {best_z:.1f})")
    ax.fill_between(np.arange(len(e_s)), best_eps, e_s,
                    where=e_s >= best_eps, color=TEAL, alpha=0.35, lw=0,
                    label="flagged")
    ax.set_ylabel("smoothed error $e_s$")
    ax.set_xlabel("window position (steps)")
    ax.set_title("Candidate thresholds: z is swept from 2.5 to 10 in steps of 0.5, dotted blue")
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none")

    # (b) the objective
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(zs, scores, "o-", color=DARK, ms=4, lw=1.4)
    ax.plot([best_z], [scores[best_i]], "o", ms=11, color=TEAL, zorder=5)
    ax.set_xlabel("z   ($\\epsilon$ = mean + z·std)")
    ax.set_ylabel("score")
    ax.set_xlim(zs[0] - 0.25, zs[-1])
    ax.set_ylim(float(np.nanmin(scores)) * 0.55, float(np.nanmax(scores)) * 1.18)
    ax.set_title("Objective: (mean↓ + std↓) / (n_seq² + n_pts)", pad=10)
    ax.annotate("argmax", xy=(best_z, scores[best_i]), xytext=(14, -2),
                textcoords="offset points", fontsize=8, color=TEAL,
                fontweight="bold", va="center")

    # (c) what the score balances
    n_pts = np.array([objective(e_s, mu + z * sd)[1] for z in zs])
    n_seq = np.array([objective(e_s, mu + z * sd)[2] for z in zs])
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(zs, n_pts, "s-", color=CORAL, ms=4, lw=1.3, label="points flagged")
    ax2 = ax.twinx()
    ax2.plot(zs, n_seq, "^-", color=BLUE, ms=4, lw=1.3, label="sequences flagged")
    ax2.grid(False)
    ax2.set_ylabel("sequences", color=BLUE)
    ax2.set_ylim(-0.08, 1.08)
    ax.set_xlabel("z")
    ax.set_xlim(zs[0], zs[-1])
    ax.set_ylabel("points", color=CORAL)
    ax.set_title("Higher z  →  fewer, tighter alarms", pad=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.02, 0.62),
              frameon=True, facecolor="white", framealpha=0.94, edgecolor="none",
              fontsize=8.0)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    # (d) the guardrails
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.set_title("Guardrails reject a candidate that...", loc="left", pad=10)
    rules = [
        ("more than 5 sequences per window", "n_seq > max_sequences"),
        ("flags over 50% of the points", "n_pts < 0.5 · len(e_s)"),
        ("error is under 5% of the value range", "e_s > 0.05 · IQR  (Eq. 6)"),
        ("the window is flat / uninformative", "sd_e_s > 0.05 · sd_values"),
    ]
    for i, (human, code) in enumerate(rules):
        y = 0.93 - i * 0.215
        ax.text(0.02, y, "✕", fontsize=11, color=CORAL, fontweight="bold", va="center")
        ax.text(0.10, y + 0.035, human, fontsize=8.8, va="center", color=INK)
        ax.text(0.10, y - 0.055, code, fontsize=7.6, va="center", color=MUTED,
                family="monospace")
    ax.text(0.02, 0.06, "No labels are involved anywhere in this search.",
            fontsize=8.2, color=TEAL, fontweight="bold", va="top")

    fig.suptitle("The nonparametric dynamic threshold (paper section 4.2)",
                 fontsize=13.5, fontweight="bold", y=0.985)
    _footnote(fig, "Computed with the repo's real objective in src/threshold.py on a synthetic error sequence.")
    return _save(fig, out_dir, "04_threshold_mechanics.png")


# ---------------------------------------------------------------------------
# 5. The 13% pruning rule
# ---------------------------------------------------------------------------
def fig_pruning(out_dir: Path) -> Path:
    """The 13% rule, using peaks/floor values that exercise the real decision."""
    _style()
    from src.threshold import prune_sequences_simple

    starts = {120: 1.000, 300: 0.660, 470: 0.330, 640: 0.225}
    floor = 0.210  # highest error outside any candidate sequence
    n = 800
    e_s = np.zeros(n)
    for s, peak in starts.items():
        e_s[s : s + 26] = peak
    seqs = [[s, s + 25] for s in starts]

    kept = prune_sequences_simple(seqs, e_s, non_anom_peak=floor, p=0.13)
    kept_set = {tuple(x) for x in kept}
    pruned = [x for x in seqs if tuple(x) not in kept_set]

    fig, axes = plt.subplots(
        1, 3, figsize=(13.8, 4.6), gridspec_kw={"width_ratios": [1.5, 1.0, 1.5]}
    )

    # (a) candidates on the error trace
    ax = axes[0]
    ax.plot(e_s, lw=0.9, color=MUTED)
    ax.axhline(floor, color=MUTED, ls=":", lw=1.1,
               label=f"noise floor {floor:.2f} (max error outside any sequence)")
    for (a, b), peak in zip(seqs, starts.values()):
        is_kept = (a, b) in kept_set
        ax.axvspan(a, b, color=TEAL if is_kept else CORAL,
                   alpha=0.30 if is_kept else 0.26, lw=0)
        ax.annotate(f"{peak:.2f}", xy=((a + b) / 2, peak), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8.4,
                    color=TEAL if is_kept else CORAL, fontweight="bold")
    ax.set_title("Four candidate sequences ranked by peak error")
    ax.set_xlabel("step")
    ax.set_ylabel("smoothed error $e_s$")
    ax.legend(loc="upper right", fontsize=7.8)

    # (b) the pairwise drops that decide it
    ax = axes[1]
    peaks_sorted = sorted(starts.values(), reverse=True) + [floor]
    labels = [f"S{i + 1}" for i in range(len(seqs))] + ["noise"]
    colors = [TEAL if tuple(x) in kept_set else CORAL for x in seqs] + [MUTED]
    ax.bar(range(len(peaks_sorted)), peaks_sorted, color=colors, alpha=0.88, width=0.62)
    for i in range(len(peaks_sorted) - 1):
        hi, lo = peaks_sorted[i], peaks_sorted[i + 1]
        drop = (hi - lo) / hi
        below = drop < 0.13
        ax.annotate(f"{drop:.0%}", xy=(i + 0.5, (hi + lo) / 2), ha="center",
                    fontsize=8.2, color=RED if below else DARK, fontweight="bold")
    ax.axhline(0.13, color=RED, ls="--", lw=1.0, alpha=0.45)
    ax.set_xticks(range(len(peaks_sorted)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("peak $e_s$")
    ax.set_title("Relative drop between\nconsecutive peaks")
    ax.text(0.5, -0.32, "drop < 13%  →  the lower one is noise",
            transform=ax.transAxes, ha="center", fontsize=8.2, color=RED)

    # (c) result
    ax = axes[2]
    ax.plot(e_s, lw=0.9, color=MUTED, alpha=0.45)
    for a, b in kept:
        ax.axvspan(a, b, color=TEAL, alpha=0.35, lw=0)
    for a, b in pruned:
        ax.axvspan(a, b, color=CORAL, alpha=0.22, lw=0)
    ax.set_title(f"Kept {len(kept)} of {len(seqs)} sequences")
    ax.set_xlabel("step")
    ax.text(0.97, 0.78,
            "S4 clears the noise floor by only 6%,\n"
            "so it is not separable from the\n"
            "signal around it  →  pruned",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
            color=MUTED, linespacing=1.5)

    fig.suptitle("The 13% pruning rule  -  where precision is won",
                 fontsize=13.2, fontweight="bold", y=1.03)
    fig.tight_layout()
    _footnote(
        fig,
        "The rule is strictly pairwise: with 1.00 / 0.96 / 0.58 / 0.41 and a quiet floor it keeps all four, "
        "because the 4% gap is under 13% but the later gaps reset the run.\n"
        "Both cases come straight out of src/threshold.py::prune_sequences_simple.",
        y=-0.13,
    )
    return _save(fig, out_dir, "05_pruning_rule.png")


# ---------------------------------------------------------------------------
# 6. Event-level scoring
# ---------------------------------------------------------------------------
def fig_event_scoring(out_dir: Path) -> Path:
    _style()
    true = [[120, 260], [430, 520], [700, 800]]
    pred = [[150, 240], [300, 380], [455, 500], [760, 830]]
    sc = score_sequences(pred, true, ["point", "contextual", "point"],
                         chan_id="X", spacecraft="SMAP")

    fig, ax = plt.subplots(figsize=(12.6, 4.8))
    ax.set_xlim(60, 900)
    ax.set_ylim(-0.95, 2.45)
    ax.set_yticks([1.55, 0.0])
    ax.set_yticklabels(["expert labels", "detections"])
    ax.grid(axis="x", alpha=0.6)

    def overlap(a, b):
        return a[0] <= b[1] and b[0] <= a[1]

    # expert labels
    for a, b in true:
        ax.add_patch(mpatches.Rectangle(
            (a, 1.22), b - a, 0.62, fc=AMBER, ec=AMBER_D, lw=1.3, zorder=3))
        ax.text((a + b) / 2, 1.95, f"true anomaly\nsteps {a}-{b}", ha="center",
                va="bottom", fontsize=8, color=MUTED, linespacing=1.4)

    # detections
    for a, b in pred:
        hit = any(overlap((a, b), t) for t in true)
        color, ec = (TEAL, "#1d7871") if hit else (CORAL, RED)
        ax.add_patch(mpatches.Rectangle(
            (a, -0.32), b - a, 0.62, fc=color, ec=ec, lw=1.3, zorder=3))
        ax.text((a + b) / 2, -0.46, "TP" if hit else "FP", ha="center", va="top",
                fontsize=9.5, fontweight="bold", color=ec,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])

    # missed label
    for a, b in true:
        if not any(overlap((a, b), p) for p in pred):
            ax.annotate("FN  -  no detection\noverlaps this label",
                        xy=((a + b) / 2, 1.22), xytext=((a + b) / 2 - 70, 0.42),
                        fontsize=8.6, color=RED, fontweight="bold", ha="center",
                        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))

    # overlap brackets
    for t, p in [([120, 260], [150, 240]), ([430, 520], [455, 500]), ([700, 800], [760, 830])]:
        x0, x1 = max(t[0], p[0]), min(t[1], p[1])
        ax.plot([x0, x1], [0.95, 0.95], color=DARK, lw=1.6)
        ax.plot([x0, x0], [0.88, 1.02], color=DARK, lw=1.0)
        ax.plot([x1, x1], [0.88, 1.02], color=DARK, lw=1.0)
        ax.text((x0 + x1) / 2, 0.80, "overlap → hit", ha="center", va="top",
                fontsize=7.8, color=DARK)

    ax.set_xlim(60, 900)
    ax.set_ylim(-0.95, 2.45)
    ax.set_xlabel("test step")
    ax.set_title(
        f"Event-level scoring:  TP {sc.tp}   FP {sc.fp}   FN {sc.fn}"
        f"    →   precision {sc.precision:.0%},  recall {sc.recall:.0%}"
    )
    fig.tight_layout()
    _footnote(fig, "Each true anomaly scores at most once, no matter how many detections overlap it.  "
                   "Every detection overlapping no label is a false alarm.  "
                   "Computed with src/evaluate.py::score_sequences.", y=-0.02)
    return _save(fig, out_dir, "06_event_scoring.png")


# ---------------------------------------------------------------------------
# 7. Dataset card
# ---------------------------------------------------------------------------
def fig_dataset(out_dir: Path) -> Path:
    _style()
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.42)

    # (a) channels by spacecraft
    ax = fig.add_subplot(gs[0, 0])
    vals = [55, 27]
    bars = ax.bar(["SMAP", "MSL / Curiosity"], vals, color=[BLUE, CORAL], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, str(v), ha="center",
                fontsize=13, fontweight="bold")
    ax.set_ylim(0, 66)
    ax.set_ylabel("telemetry channels")
    ax.set_title("82 channels total\none small LSTM each", linespacing=1.6)


    # (b) anomaly classes
    ax = fig.add_subplot(gs[0, 1])
    vals = [62, 43]
    bars = ax.bar(["point", "contextual"], vals, color=[AMBER_D, "#8e7dbe"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, str(v), ha="center",
                fontsize=13, fontweight="bold")
    ax.set_ylim(0, 74)
    ax.set_ylabel("labelled anomalies")
    ax.set_title("105 anomalies total\ncontextual ones are the hard half", linespacing=1.6)


    # (c) where each class is findable
    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(2)
    w = 0.30
    lstm = [90.3, 72.1]
    base = [43.5, 9.3]
    ax.bar(x - w / 2, lstm, w, color=TEAL, label="LSTM + dynamic threshold")
    ax.bar(x + w / 2, base, w, color="#b9bec6", label="3σ z-score baseline")
    for xi, (l_val, b_val) in zip(x, zip(lstm, base)):
        ax.text(xi - w / 2, l_val + 2, f"{l_val:.1f}%", ha="center", fontsize=9,
                fontweight="bold", color=TEAL)
        ax.text(xi + w / 2, b_val + 2, f"{b_val:.1f}%", ha="center", fontsize=9,
                fontweight="bold", color="#6b7280")
    ax.set_xticks(x)
    ax.set_xticklabels(["point", "contextual"])
    ax.set_ylim(0, 118)
    ax.set_ylabel("recall %")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("Why predicting beats thresholding\ncontextual recall 7.8x higher",
                 linespacing=1.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
              fontsize=8.2, frameon=False)

    fig.suptitle("The dataset: real NASA telemetry with expert labels",
                 fontsize=13.5, fontweight="bold", y=1.05)
    fig.subplots_adjust(bottom=0.22)
    _footnote(fig, "Channel and anomaly counts from the SMAP/MSL release; recall figures as reported in the README.",
              y=-0.02)
    return _save(fig, out_dir, "07_dataset_and_class_gap.png")


# ---------------------------------------------------------------------------
# 8. Headline results
# ---------------------------------------------------------------------------
def fig_results(out_dir: Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8),
                             gridspec_kw={"width_ratios": [1.0, 1.25, 1.25], "wspace": 0.32})

    # (a) precision / recall
    ax = axes[0]
    names = ["LSTM +\ndynamic threshold", "3σ z-score\nbaseline", "Paper\n(2018)"]
    p = [87.0, 12.3, 88.4]
    r = [82.9, 29.5, 80.0]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, p, w, color=TEAL, label="precision")
    ax.bar(x + w / 2, r, w, color=BLUE, label="recall")
    for xi, (pp, rr) in enumerate(zip(p, r)):
        ax.text(xi - w / 2, pp + 1.8, f"{pp:.1f}", ha="center", fontsize=8.4, fontweight="bold")
        ax.text(xi + w / 2, rr + 1.8, f"{rr:.1f}", ha="center", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("%")
    ax.set_ylim(0, 118)
    ax.set_title("Event-level precision and recall")
    ax.legend(loc="upper center", ncol=2)

    # (b) confusion counts
    ax = axes[1]
    groups = ["This repo", "Paper", "Baseline"]
    tp = [87, 84, 31]
    fp = [13, 11, 221]
    fn = [18, 21, 74]
    x = np.arange(3)
    w = 0.26
    ax.bar(x - w, tp, w, color=TEAL, label="TP")
    ax.bar(x, fp, w, color=CORAL, label="FP")
    ax.bar(x + w, fn, w, color=AMBER_D, label="FN")
    for xi, (a, b, c) in enumerate(zip(tp, fp, fn)):
        for off, v in [(-w, a), (0, b), (w, c)]:
            ax.text(xi + off, v + 4, str(v), ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("events")
    ax.set_ylim(0, 275)
    ax.set_title("87 TP / 13 FP / 18 FN  vs  84 / 11 / 21")
    ax.legend(loc="upper center", ncol=3)

    # (c) per spacecraft
    ax = axes[2]
    segs = ["SMAP\n(55 ch)", "MSL / Curiosity\n(27 ch)"]
    lr = [89.9, 69.4]
    br = [26.1, 36.1]
    pr_ = [85.5, 69.4]
    x = np.arange(2)
    w = 0.26
    ax.bar(x - w, lr, w, color=TEAL, label="LSTM recall")
    ax.bar(x, br, w, color="#b9bec6", label="baseline recall")
    ax.bar(x + w, pr_, w, color=BLUE, alpha=0.55, label="paper recall")
    for xi, (a, b, c) in enumerate(zip(lr, br, pr_)):
        for off, v in [(-w, a), (0, b), (w, c)]:
            ax.text(xi + off, v + 1.8, f"{v:.1f}", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(segs, fontsize=8.6)
    ax.set_ylim(0, 128)
    ax.set_ylabel("recall %")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("MSL is the harder spacecraft - reproduced")
    ax.legend(loc="upper center", ncol=1)

    fig.suptitle("Headline results on all 82 channels (detection stack on the shipped predictions)",
                 fontsize=13.2, fontweight="bold", y=1.04)
    fig.subplots_adjust(bottom=0.20)
    _footnote(fig, "Numbers as reported in the README; regenerate locally with  make data && make replay.", y=-0.01)
    return _save(fig, out_dir, "08_headline_results.png")


# ---------------------------------------------------------------------------
# 9. Network architecture
# ---------------------------------------------------------------------------
def fig_architecture(out_dir: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.97, "The per-channel network  (TelemetryLSTM, PyTorch)",
            ha="center", va="top", fontsize=13.5, fontweight="bold")
    ax.text(0.5, 0.90,
            "Deliberately small: 82 of these, one per channel, all trainable on a laptop.",
            ha="center", va="top", fontsize=9.2, color=MUTED)

    y, h = 0.42, 0.30
    w = 0.155
    xs = [0.02, 0.215, 0.410, 0.605, 0.800]
    specs = [
        ("Input window", "250 steps x n_inputs\ntelemetry + one-hot\ncommands", DARK, "#f1f4f5"),
        ("LSTM layer 1", "80 units\nreturn_sequences", TEAL, "#eef7f5"),
        ("Dropout", "p = 0.3", MUTED, PANEL),
        ("LSTM layer 2", "80 units\nlast timestep", TEAL, "#eef7f5"),
        ("Linear head", "10 outputs\n= next 10 values", CORAL, "#fdf0ec"),
    ]
    for x, (t, b, ec, fc) in zip(xs, specs):
        _box(ax, x, y, w, h, t, b, ec=ec, fc=fc, body_size=7.8)
    for i in range(4):
        _arrow(ax, (xs[i] + w, y + h / 2), (xs[i + 1], y + h / 2))

    # aggregation note (below the head, not on top of it)
    _box(ax, 0.800, 0.02, w, 0.22, "Aggregate",
         "keep column 0\n(1-step ahead)", ec=BLUE, fc="#eef4fb", body_size=7.8)
    _arrow(ax, (0.8775, y), (0.8775, 0.25), color=MUTED)

    ax.text(0.02, 0.315,
            "Loss  MSE      Optimiser  Adam, lr 1e-3      Batch  64",
            fontsize=8.4, color=INK, va="top", family="monospace")
    ax.text(0.02, 0.250,
            "Early stopping  patience 10, min_delta 3e-4      Validation  last 20% of train",
            fontsize=8.4, color=INK, va="top", family="monospace")
    ax.text(0.02, 0.150,
            "Each window forecasts 10 steps; only the 1-step-ahead forecast is kept,\n"
            "matching Telemanom's aggregate_predictions(method=\"first\").",
            fontsize=8.2, color=MUTED, ha="left", va="center", linespacing=1.5)

    ax.text(0.5, -0.05,
            "Cross-channel sharing is deliberately not attempted: every channel has its own dynamics, "
            "and 82 small models fit in laptop memory.",
            ha="center", fontsize=8.2, color=MUTED, style="italic")
    return _save(fig, out_dir, "09_architecture.png")


# ---------------------------------------------------------------------------
# 10. Error-magnitude workflow (why smoothing matters)
# ---------------------------------------------------------------------------
def fig_smoothing(out_dir: Path) -> Path:
    """Why the error is smoothed: raw noise trips any fixed threshold."""
    _style()
    rng = np.random.default_rng(21)
    n = 900
    raw = rng.gamma(shape=2.0, scale=0.06, size=n)
    raw[400:470] += np.hanning(70) * 0.85
    from src.errors import ewma_smooth

    # Threshold the *quiet* stretches, which is what a per-channel z-score
    # threshold ends up fitted to. Single noisy steps then cross it outside the
    # anomaly: those are the false alarms that smoothing removes.
    quiet = np.r_[raw[:400], raw[470:]]
    thr = quiet.mean() + 3.0 * quiet.std()
    raw_cross = raw > thr
    # anything in 470:600 is the anomaly's own decay, not a false alarm
    n_false_raw = int(raw_cross[:400].sum() + raw_cross[600:].sum())

    fig, axes = plt.subplots(2, 1, figsize=(12.4, 6.4), sharex=True)

    ax = axes[0]
    ax.plot(raw, lw=0.7, color=MUTED, alpha=0.9, zorder=2)
    ax.axhline(thr, color=RED, ls="--", lw=1.3, zorder=3,
               label=f"fixed threshold  (quiet mean + 3σ = {thr:.2f})")
    false_idx = np.r_[np.flatnonzero(raw_cross[:400]), np.flatnonzero(raw_cross[600:])]
    ax.scatter(false_idx, raw[false_idx], s=18, color=RED, zorder=4,
               label=f"isolated crossings outside the anomaly: {n_false_raw}")
    ax.axvspan(400, 470, color=AMBER, alpha=0.45, lw=0, zorder=1, label="true anomaly")
    ax.set_ylabel("raw |error|")
    ax.set_title(f"Raw error: {n_false_raw} isolated noisy steps cross a fixed threshold  →  false alarms")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none")

    ax = axes[1]
    spans: list[tuple[int, int]] = []
    for span, color, lw in [(105, RED, 1.6), (30, BLUE, 1.0)]:
        sm = ewma_smooth(raw, span)
        label = f"EWMA span {span}" + ("  (paper)" if span == 105 else "")
        ax.plot(sm, lw=lw, color=color, zorder=3, label=label)
        n_false = int((sm > thr)[:400].sum() + (sm > thr)[600:].sum())
        spans.append((span, n_false))
    ax.axhline(thr, color=RED, ls="--", lw=1.0, alpha=0.5, zorder=2)
    ax.axvspan(400, 470, color=AMBER, alpha=0.45, lw=0, zorder=1)
    ax.set_ylabel("smoothed error $e_s$")
    ax.set_xlabel("step")
    ax.set_title("EWMA smoothing: the anomaly keeps its shape, the isolated spikes go")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none")
    ax.text(0.985, 0.55,
            "crossings outside the anomaly\n"
            f"   raw error: {n_false_raw}\n"
            + "".join(f"   EWMA span {sp}: {c}\n" for sp, c in spans)
            + "the anomaly itself still clears the line",
            transform=ax.transAxes, ha="right", va="center", fontsize=7.8,
            color=MUTED, linespacing=1.5)

    fig.suptitle("Why the error is smoothed before thresholding  (span = 70 · 30 · 5% = 105)",
                 fontsize=12.8, fontweight="bold", y=0.995)
    fig.tight_layout()
    _footnote(
        fig,
        "Computed with src/errors.py::ewma_smooth on a synthetic error sequence; the threshold is fitted on "
        "the quiet stretches so the crossing counts are reproducible.",
        y=-0.03,
    )
    return _save(fig, out_dir, "10_error_smoothing.png")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
BUILDERS = [
    fig_pipeline,
    fig_anomaly_types,
    fig_walkthrough,
    fig_threshold_mechanics,
    fig_pruning,
    fig_event_scoring,
    fig_dataset,
    fig_results,
    fig_architecture,
    fig_smoothing,
]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", default=str(ROOT / "visuals"))
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    print(f"writing figures to {out_dir.resolve()}")
    for build in BUILDERS:
        build(out_dir)
    print(f"\n{len(BUILDERS)} figures written.")


if __name__ == "__main__":
    main()
