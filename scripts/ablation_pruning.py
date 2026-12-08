#!/usr/bin/env python3
"""Ablation: how the 13% pruning threshold trades precision against recall.

Runs our detection stack on the bundled predictions for several values of
``pruning.p`` and plots the precision/recall curve. This is the evidence behind
the claim in the discrepancy report that "pruning is where precision is won".

Row accounting
--------------
The shipped label CSV has 82 rows but only 81 unique channels (``P-2`` is listed
twice with slightly different spans), and ``T-10`` has data files but no label
row.

This script de-duplicates by default, so every row below is scored against the
SAME 81 channels / 104 anomalies and the only thing that changes between rows is
``p`` -- which is what an ablation should do. (Scoring the raw 82 rows gives one
extra TP on P-2's second label row; the canonical by-row run is
``scripts/run_all.py --replay-reference``, reported in the README.)

Outputs::

    results/analysis/pruning_sweep.csv
    results/figures/analysis/pruning_sweep.png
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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import load_channel, load_labels  # noqa: E402
from src.errors import smoothed_errors  # noqa: E402
from src.evaluate import aggregate, score_sequences  # noqa: E402
from src.threshold import ThresholdConfig, detect_sequences, to_raw_steps  # noqa: E402
from src.utils import ensure_dir, load_config  # noqa: E402

P_SWEEP = [0.05, 0.13, 0.20, 0.25, 0.32, 0.40, 0.50]


def run_sweep(dedupe: bool = True, config_path: str | Path | None = None,
              data_dir: str | Path | None = None):
    """Score the detection stack for each pruning threshold in :data:`P_SWEEP`."""
    cfg = load_config(config_path or ROOT / "configs" / "config.yaml")
    data_root = Path(data_dir) if data_dir else ROOT / cfg["data"]["root"]
    if not (data_root / "labeled_anomalies.csv").exists():
        raise SystemExit(
            f"dataset not found at {data_root.resolve()}\n"
            "run `python scripts/download_data.py` first"
        )
    labels = load_labels(data_root, cfg["data"]["labels_file"], dedupe=dedupe)
    ref_dir = data_root / "2018-05-19_15.00.10"
    l_s = cfg["windowing"]["l_s"]
    t = cfg["threshold"]
    skip = set(cfg["errors"].get("warmup_fill_skip", []) or [])

    # precompute smoothed errors once - the sweep only changes pruning
    cache = {}
    for _, row in labels.iterrows():
        cid = row["chan_id"]
        yh_path = ref_dir / "y_hat" / f"{cid}.npy"
        if not yh_path.exists():
            continue
        ch = load_channel(data_root, row)
        y_hat = np.load(yh_path).astype(np.float64)
        y_true = ch.test[l_s : l_s + len(y_hat), 0].astype(np.float64)
        e_s = smoothed_errors(
            y_true,
            y_hat,
            l_s=l_s,
            span=cfg["errors"].get("smoothing_span", 105),
            smoothing_perc=cfg["errors"].get("smoothing_perc"),
            warmup_fill=bool(cfg["errors"].get("warmup_fill", True)) and cid not in skip,
        )
        cache[cid] = (ch, y_true, e_s)

    if not cache:
        raise SystemExit(
            f"no reference predictions under {ref_dir}/y_hat - "
            "run scripts/download_data.py first"
        )

    rows = []
    for p in P_SWEEP:
        th_cfg = ThresholdConfig(
            mode=t.get("mode", "windowed"),
            z_min=t["z_min"], z_max=t["z_max"], z_step=t["z_step"],
            max_sequences=t["max_sequences"], max_anom_fraction=t["max_anom_fraction"],
            error_buffer=t["error_buffer"], pruning_p=p,
            exclude_prior_flags=t.get("exclude_prior_flags", True),
        )
        scores = []
        for cid, (ch, y_true, e_s) in cache.items():
            res = detect_sequences(e_s, y_true, l_s, th_cfg, chan_id=cid)
            pred = to_raw_steps(res.sequences, l_s)
            scores.append(
                score_sequences(
                    pred, ch.anomaly_sequences, ch.anomaly_classes,
                    chan_id=cid, spacecraft=ch.spacecraft,
                )
            )
        agg = aggregate(scores)["overall"]
        n_true = int(labels.anomaly_sequences.apply(len).sum())
        rows.append({"p": p, "n_true": n_true, **agg})
        print(
            f"p={p:.2f}  P={agg['precision']:.3f}  R={agg['recall']:.3f}  "
            f"TP={agg['tp']} FP={agg['fp']} FN={agg['fn']}  (n_true={n_true})"
        )
    return rows


def plot_sweep(rows):
    """Precision/recall vs pruning threshold, plus the TP/FP trade-off."""
    plt.rcParams.update({
        "figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titleweight": "bold",
    })
    ps = [r["p"] for r in rows]
    prec = [r["precision"] for r in rows]
    rec = [r["recall"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.plot(ps, prec, "o-", color="#2a9d8f", label="precision")
    ax.plot(ps, rec, "s-", color="#1f77b4", label="recall")
    if any(abs(p - 0.13) < 1e-9 for p in ps):
        ax.axvline(0.13, color="#e76f51", ls="--", lw=1, label="paper default (0.13)")
    ax.set_xlabel("pruning threshold p")
    ax.set_ylabel("event-level score")
    ax.set_title("13% rule: precision/recall trade-off")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8)

    ax = axes[1]
    fp = [r["fp"] for r in rows]
    tp = [r["tp"] for r in rows]
    ax.plot(fp, tp, "o-", color="#264653")
    for r in rows:
        ax.annotate(
            f"p={r['p']:.2f}", (r["fp"], r["tp"]),
            textcoords="offset points", xytext=(4, 4), fontsize=7,
        )
    ax.scatter([11], [84], marker="*", s=160, color="#e76f51", zorder=5,
               label="paper (84 TP / 11 FP)")
    ax.set_xlabel("false positives")
    ax.set_ylabel("true positives")
    ax.set_title("Detection counts per pruning setting")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = ensure_dir(ROOT / "results" / "figures" / "analysis") / "pruning_sweep.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--data-dir", default=None, help="override data.root from the config")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="score all 82 CSV rows instead of 81 unique channels")
    args = ap.parse_args(argv)

    rows = run_sweep(dedupe=not args.no_dedupe, config_path=args.config,
                     data_dir=args.data_dir)
    out_dir = ensure_dir(ROOT / "results" / "analysis")
    csv = out_dir / "pruning_sweep.csv"
    with open(csv, "w", encoding="utf-8") as f:
        f.write("p,n_true,tp,fp,fn,precision,recall\n")
        for r in rows:
            f.write(
                f"{r['p']},{r['n_true']},{r['tp']},{r['fp']},{r['fn']},"
                f"{r['precision']:.4f},{r['recall']:.4f}\n"
            )
    print(f"wrote {csv}")
    plot_sweep(rows)


if __name__ == "__main__":
    main()
