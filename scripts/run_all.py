#!/usr/bin/env python3
"""Run the full spacecraft anomaly detection pipeline.

Modes
-----
1. Full training run (default)::

       python scripts/run_all.py --config configs/config.yaml

   Trains one LSTM per channel (~2-6 min/channel on CPU) and evaluates all 82
   channels at the paper's settings.

2. Replay mode (no training)::

       python scripts/run_all.py --replay-reference data/2018-05-19_15.00.10

   Uses the prediction files that ship with the Kaggle release and runs our
   smoothing -> dynamic threshold -> pruning -> event scoring on them. Useful
   to validate the detection stack and to get the numbers immediately; it is
   also the honest way to check the implementation against the paper.

3. Subset run::

       python scripts/run_all.py --max-channels 8 --run-name smoke
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.baseline import score_baseline  # noqa: E402
from src.data import load_channel, load_labels  # noqa: E402
from src.errors import smoothed_errors  # noqa: E402
from src.evaluate import aggregate, format_scoreboard, score_sequences  # noqa: E402
from src.pipeline import run_experiment  # noqa: E402
from src.plots import plot_baseline_vs_model, plot_prediction  # noqa: E402
from src.threshold import ThresholdConfig, detect_sequences, to_raw_steps  # noqa: E402
from src.utils import ensure_dir, load_config, save_json, setup_logging  # noqa: E402

logger = logging.getLogger("scad")

# channels whose full prediction figure is drawn in replay mode
REPLAY_PLOT_CHANNELS = {"P-1", "T-1", "S-1", "E-2", "C-2"}

PAPER_REFERENCE = "Paper: precision 0.884, recall 0.800 (84 TP / 11 FP / 21 FN)"


def threshold_config(cfg: Dict) -> ThresholdConfig:
    """Build a :class:`ThresholdConfig` from the YAML config (single source of truth)."""
    t = cfg["threshold"]
    return ThresholdConfig(
        mode=t.get("mode", "windowed"),
        z_min=t["z_min"],
        z_max=t["z_max"],
        z_step=t["z_step"],
        max_sequences=t["max_sequences"],
        max_anom_fraction=t["max_anom_fraction"],
        error_buffer=t["error_buffer"],
        inter_range_floor=t.get("inter_range_floor", 0.05),
        pruning_p=cfg["pruning"]["p"],
        exclude_prior_flags=t.get("exclude_prior_flags", True),
    )


def replay_reference(
    config_path: str, ref_dir: str, run_name: str = "replay_reference", make_plots: bool = True
) -> Dict:
    """Apply our detection stack to the bundled reference predictions."""
    cfg = load_config(config_path)
    data_root = Path(cfg["data"]["root"])
    labels = load_labels(data_root, cfg["data"]["labels_file"])
    ref = Path(ref_dir)

    l_s = cfg["windowing"]["l_s"]
    th_cfg = threshold_config(cfg)
    skip = set(cfg["errors"].get("warmup_fill_skip", []) or [])

    run_dir = ensure_dir(Path(cfg["output"]["run_dir"]) / run_name)
    fig_dir = ensure_dir(Path(cfg["output"]["figures_dir"]) / run_name)

    model_scores, base_scores, rows = [], [], []
    for _, row in labels.iterrows():
        cid = row["chan_id"]
        yhat_path = ref / "y_hat" / f"{cid}.npy"
        if not yhat_path.exists():
            logger.warning(f"no reference predictions for {cid}, skipping")
            continue
        ch = load_channel(data_root, row)
        y_hat = np.load(yhat_path).astype(np.float64)
        y_true = ch.test[l_s : l_s + len(y_hat), 0].astype(np.float64)

        e_s = smoothed_errors(
            y_true,
            y_hat,
            l_s=l_s,
            span=cfg["errors"].get("smoothing_span", 105),
            smoothing_perc=cfg["errors"].get("smoothing_perc"),
            warmup_fill=bool(cfg["errors"].get("warmup_fill", True)) and cid not in skip,
        )
        res = detect_sequences(e_s, y_true, l_s, th_cfg, chan_id=cid)
        pred = to_raw_steps(res.sequences, l_s)

        sc = score_sequences(
            pred, ch.anomaly_sequences, ch.anomaly_classes,
            chan_id=cid, spacecraft=ch.spacecraft,
        )
        b = score_baseline(
            ch.train_values, ch.test_values, ch.anomaly_sequences, ch.anomaly_classes,
            chan_id=cid, spacecraft=ch.spacecraft, n_sigma=cfg["baseline"]["n_sigma"],
        )
        model_scores.append(sc)
        base_scores.append(b)
        rows.append({
            **sc.to_dict(),
            "baseline_tp": b.tp, "baseline_fp": b.fp, "baseline_fn": b.fn,
            "baseline_precision": round(b.precision, 4),
            "baseline_recall": round(b.recall, 4),
        })
        logger.info(
            f"{cid:6s} LSTM TP={sc.tp} FP={sc.fp} FN={sc.fn} | "
            f"z-score TP={b.tp} FP={b.fp} FN={b.fn}"
        )

        if make_plots and cid in REPLAY_PLOT_CHANNELS:
            plot_prediction(
                cid, y_true, y_hat, e_s, res.epsilons, ch.anomaly_sequences, pred,
                fig_dir / f"{cid}_prediction.png", l_s=l_s,
            )

    agg_m = aggregate(model_scores)
    agg_b = aggregate(base_scores)
    summary = {
        "run_id": run_name,
        "note": "detection stack applied to the prediction files bundled with the Kaggle release",
        "n_channels": len(rows),
        "thresholding_mode": cfg["threshold"].get("mode", "windowed"),
        "lstm": agg_m,
        "zscore_baseline": agg_b,
    }
    save_json(rows, run_dir / "per_channel.json")
    save_json(summary, run_dir / "summary.json")
    md = (
        "# Replay of the paper's reference predictions\n\n"
        "## LSTM + dynamic threshold\n\n"
        + format_scoreboard(agg_m)
        + "\n\n## 3-sigma baseline\n\n"
        + format_scoreboard(agg_b)
        + "\n"
    )
    (run_dir / "scoreboard.md").write_text(md, encoding="utf-8")
    if make_plots:
        plot_baseline_vs_model(agg_m, agg_b, fig_dir / "baseline_vs_model.png")
    print(md)
    print(PAPER_REFERENCE)
    return summary


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--channels", nargs="*", default=None)
    ap.add_argument("--max-channels", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-reuse", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument(
        "--replay-reference",
        nargs="?",
        const="data/2018-05-19_15.00.10",
        default=None,
        help="run the detection stack on the bundled predictions "
             "(default path: data/2018-05-19_15.00.10)",
    )
    args = ap.parse_args(argv)

    setup_logging(True)
    if args.replay_reference:
        replay_reference(
            args.config,
            args.replay_reference,
            args.run_name or "replay_reference",
            make_plots=not args.no_plots,
        )
        return

    run_experiment(
        args.config,
        channel_ids=args.channels,
        max_channels=args.max_channels,
        reuse_models=not args.no_reuse,
        make_plots=not args.no_plots,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
