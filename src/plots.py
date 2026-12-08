"""Figures for reports, notebook and README.

Every plot is label-agnostic except for the shaded expert labels; nothing here
influences detection, so it is safe to draw true anomalies for the reader.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import Channel  # noqa: E402

PLOT_STYLE = {
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
}

SMAP_COLOR = "#1f77b4"
MSL_COLOR = "#d62728"
ANOM_COLOR = "#ffd166"
DETECT_COLOR = "#2a9d8f"


def _setup() -> None:
    plt.rcParams.update(PLOT_STYLE)


def _shade(
    ax,
    seqs: Sequence[Sequence[int]],
    color: str,
    alpha: float,
    label: Optional[str] = None,
) -> None:
    first = True
    for a, b in seqs:
        ax.axvspan(a, b, color=color, alpha=alpha, lw=0, label=label if first else None)
        first = False


def _save(fig, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_channel_overview(
    ch: Channel,
    out_path: str | Path,
    detected: Optional[Sequence[Sequence[int]]] = None,
    show_train: bool = True,
) -> Path:
    """Train + test telemetry with the labelled anomalies shaded.

    Use this for step 1 of the build guide: look at a point vs contextual
    anomaly and see how long the test file is compared to the training one.
    """
    _setup()
    fig, axes = plt.subplots(
        2 if show_train else 1, 1, figsize=(11, 6 if show_train else 3.4), squeeze=False
    )
    ax0 = axes[0, 0]
    if show_train:
        tr = ch.train_values
        ax0.plot(np.arange(len(tr)), tr, lw=0.6, color=SMAP_COLOR)
        ax0.set_title(
            f"{ch.chan_id} ({ch.spacecraft}) - training telemetry "
            f"({len(tr)} steps, assumed normal)"
        )
        ax0.set_xlabel("step")
        ax0.set_ylabel("value")
        ax1 = axes[1, 0]
    else:
        ax1 = ax0

    te = ch.test_values
    ax1.plot(np.arange(len(te)), te, lw=0.6, color="#333333", label="test telemetry")
    _shade(ax1, ch.anomaly_sequences, ANOM_COLOR, 0.65, "expert anomaly")
    if detected:
        _shade(ax1, detected, DETECT_COLOR, 0.28, "detected")
    ax1.set_title(
        f"test telemetry ({len(te)} steps) - "
        f"{len(ch.anomaly_sequences)} labelled anomaly sequence(s)"
    )
    ax1.set_xlabel("step")
    ax1.set_ylabel("value")
    ax1.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_prediction(
    chan_id: str,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    e_s: np.ndarray,
    epsilons: Sequence[float],
    true_seqs: Sequence[Sequence[int]],
    pred_seqs: Sequence[Sequence[int]],
    out_path: str | Path,
    l_s: int = 250,
    title_suffix: str = "",
) -> Path:
    """The money shot: telemetry vs forecast, smoothed error, threshold line,
    true anomalies shaded, detected sequences highlighted."""
    _setup()
    n = len(y_true)
    x = np.arange(l_s, l_s + n)
    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 2.2, 1.4]}
    )

    ax = axes[0]
    ax.plot(x, y_true, lw=0.7, color="#222222", label="actual telemetry")
    ax.plot(x, y_hat, lw=0.7, color="#e76f51", alpha=0.85, label="LSTM prediction")
    _shade(ax, [[a, b] for a, b in true_seqs], ANOM_COLOR, 0.55, "expert anomaly")
    _shade(ax, [[a, b] for a, b in pred_seqs], DETECT_COLOR, 0.22, "detected")
    ax.set_ylabel("telemetry")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title(f"{chan_id} - telemetry and one-step prediction {title_suffix}".strip())

    ax = axes[1]
    ax.plot(x, e_s, lw=0.8, color=MSL_COLOR, label="smoothed error $e_s$")
    # thresholds move window-by-window; draw the median chosen epsilon
    if len(epsilons):
        eps_arr = np.asarray(epsilons, dtype=float)
        ax.axhline(
            float(np.median(eps_arr)),
            color="k",
            ls="--",
            lw=1.0,
            label=f"threshold $\\epsilon$ (median over windows: {np.median(eps_arr):.3f})",
        )
    _shade(ax, [[a, b] for a, b in true_seqs], ANOM_COLOR, 0.55)
    ax.set_ylabel("smoothed |error|")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[2]
    flagged = np.zeros(n, dtype=bool)
    for a, b in pred_seqs:
        flagged[max(0, a - l_s) : max(0, b - l_s + 1)] = True
    ax.fill_between(x, flagged.astype(float), step="mid", color=DETECT_COLOR, alpha=0.5)
    _shade(ax, [[a, b] for a, b in true_seqs], ANOM_COLOR, 0.55)
    ax.set_ylabel("alarm")
    ax.set_yticks([])
    ax.set_xlabel("test step")

    fig.tight_layout()
    return _save(fig, out_path)


def plot_error_diagnostics(
    e_s: np.ndarray,
    epsilons: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Error distribution used by the dynamic threshold: histogram of the
    smoothed errors with the chosen thresholds, and a quantile curve."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    ax.hist(e_s, bins=120, color="#457b9d", alpha=0.75)
    for eps in np.unique(np.round(epsilons, 4)):
        ax.axvline(eps, color=MSL_COLOR, ls="--", lw=1.0)
    ax.set_xlabel("smoothed error $e_s$")
    ax.set_ylabel("count")
    ax.set_title("Error distribution and chosen thresholds")

    ax = axes[1]
    q = np.linspace(0, 100, 500)
    ax.plot(np.percentile(e_s, q), q, color="#1d3557", lw=1.2)
    ax.set_xlabel("smoothed error $e_s$")
    ax.set_ylabel("percentile")
    ax.set_title("Quantile curve (tail = anomaly candidates)")

    fig.tight_layout()
    return _save(fig, out_path)


def plot_results_overview(per_channel: List[Dict], out_path: str | Path) -> Path:
    """Precision/recall per channel, grouped by spacecraft, with baseline recall."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, sc in zip(axes, ["SMAP", "MSL"]):
        rows = [r for r in per_channel if r["spacecraft"] == sc]
        if not rows:
            ax.set_visible(False)
            continue
        names = [r["chan_id"] for r in rows]
        prec = [float(r.get("precision", np.nan)) for r in rows]
        rec = [float(r.get("recall", np.nan)) for r in rows]
        x = np.arange(len(names))
        w = 0.38
        ax.bar(x - w / 2, prec, w, label="LSTM precision", color=DETECT_COLOR, zorder=2)
        ax.bar(x + w / 2, rec, w, label="LSTM recall", color=SMAP_COLOR, zorder=2)
        if any("baseline_recall" in r for r in rows):
            ax.plot(
                x,
                [float(r.get("baseline_recall", np.nan)) for r in rows],
                "k^",
                ms=4.5,
                ls="none",
                label="z-score recall",
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_title(f"{sc} - {len(rows)} channels")
        ax.set_ylim(0, 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            fontsize=8,
            frameon=False,
            bbox_to_anchor=(0.5, 1.02),
        )
    axes[0].set_ylabel("event-level score")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out_path)


def plot_training_curves(history: Dict[str, List[float]], out_path: str | Path) -> Path:
    """Train / validation MSE per epoch."""
    _setup()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(history.get("train_loss", []), label="train MSE")
    ax.plot(history.get("val_loss", []), label="validation MSE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE")
    ax.set_title("LSTM training curves")
    ax.legend()
    fig.tight_layout()
    return _save(fig, out_path)


def plot_baseline_vs_model(
    model_scores: Dict[str, Dict],
    baseline_scores: Dict[str, Dict],
    out_path: str | Path,
) -> Path:
    """Summary comparison bars: overall / SMAP / MSL."""
    _setup()
    groups = ["overall", "SMAP", "MSL"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(groups))
    w = 0.2

    def vals(src, key):
        return [float(src.get(g, {}).get(key, np.nan) or np.nan) for g in groups]

    ax.bar(x - 1.5 * w, vals(model_scores, "precision"), w, color=DETECT_COLOR, label="LSTM precision")
    ax.bar(x - 0.5 * w, vals(model_scores, "recall"), w, color=DETECT_COLOR, alpha=0.55,
           label="LSTM recall")
    ax.bar(x + 0.5 * w, vals(baseline_scores, "precision"), w, color="0.55",
           label="z-score precision")
    ax.bar(x + 1.5 * w, vals(baseline_scores, "recall"), w, color="0.75", label="z-score recall")
    ax.set_xticks(x)
    ax.set_xticklabels(["Overall", "SMAP", "MSL"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("event-level score")
    ax.set_title("LSTM + dynamic threshold vs 3-sigma z-score baseline")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return _save(fig, out_path)
