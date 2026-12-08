"""Run the whole experiment: LSTM detector + z-score baseline over all channels.

Outputs (under ``results/runs/<run_id>/``):

    per_channel.json     one row per channel: TP/FP/FN, precision/recall, z, epsilon
    summary.json         aggregated event-level scores (overall / SMAP / MSL / point / contextual)
    scoreboard.md        markdown table for the README
    run_config.yaml      exact config used (copy for reproducibility)
    models/<chan>.pt     trained weights (reused on the next run)

Figures land in ``results/figures/<run_id>/``.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .baseline import score_baseline
from .data import dataset_summary, load_channel, load_labels
from .detect import ChannelResult, detect_channel
from .evaluate import ChannelScore, aggregate, format_scoreboard
from .plots import (
    plot_baseline_vs_model,
    plot_channel_overview,
    plot_error_diagnostics,
    plot_prediction,
    plot_results_overview,
)
from .utils import ensure_dir, load_config, save_json, set_seed, setup_logging

logger = logging.getLogger("scad")

# channels whose full prediction figure is drawn when --plot-channels is absent
DEFAULT_PLOT_CHANNELS = {"P-1", "P-11", "S-1", "T-1", "C-2", "E-1"}


def run_experiment(
    config_path: str | Path,
    channel_ids: Optional[List[str]] = None,
    max_channels: Optional[int] = None,
    reuse_models: bool = True,
    make_plots: bool = True,
    plot_channels: Optional[List[str]] = None,
    run_name: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """Train + evaluate every requested channel; return the summary dict."""
    cfg = load_config(config_path)
    set_seed(cfg.get("output", {}).get("seed", 42))
    seed = cfg.get("output", {}).get("seed", 42)

    data_root = Path(cfg["data"]["root"])
    labels = load_labels(data_root, cfg["data"]["labels_file"])

    if channel_ids is None:
        channel_ids = list(labels["chan_id"])
        if max_channels:
            channel_ids = channel_ids[:max_channels]
        elif cfg["data"].get("max_channels"):
            channel_ids = channel_ids[: int(cfg["data"]["max_channels"])]
    logger.info(f"Running {len(channel_ids)} channels")

    # de-duplicate while preserving order (P-2 appears twice in the CSV)
    seen: set = set()
    channel_ids = [c for c in channel_ids if not (c in seen or seen.add(c))]

    run_id = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ensure_dir(Path(cfg["output"]["run_dir"]) / run_id)
    fig_dir = ensure_dir(Path(cfg["output"]["figures_dir"]) / run_id)
    model_dir = ensure_dir(run_dir / "models")
    shutil.copy(config_path, run_dir / "run_config.yaml")

    if plot_channels is None:
        plot_channels = [c for c in channel_ids if c in DEFAULT_PLOT_CHANNELS]

    per_channel: List[Dict] = []
    results: Dict[str, ChannelResult] = {}
    baseline_rows: List[Dict] = []
    t_start = time.time()

    for i, cid in enumerate(channel_ids, 1):
        row = labels[labels.chan_id == cid].iloc[0]
        ch = load_channel(data_root, row)
        logger.info(
            f"[{i}/{len(channel_ids)}] {cid} ({ch.spacecraft}) "
            f"train={ch.train.shape} test={ch.test.shape} anoms={len(ch.anomaly_sequences)}"
        )

        res = detect_channel(
            ch,
            cfg,
            model_path=str(model_dir / f"{cid}.pt"),
            reuse_model=reuse_models,
            verbose=verbose,
        )
        results[cid] = res
        row_out = res.to_dict()

        # ---- baseline, same event-level metric, train-only statistics ----
        base = score_baseline(
            ch.train_values,
            ch.test_values,
            ch.anomaly_sequences,
            ch.anomaly_classes,
            chan_id=cid,
            spacecraft=ch.spacecraft,
            n_sigma=cfg["baseline"]["n_sigma"],
        )
        row_out["baseline_tp"] = base.tp
        row_out["baseline_fp"] = base.fp
        row_out["baseline_fn"] = base.fn
        row_out["baseline_precision"] = round(base.precision, 4)
        row_out["baseline_recall"] = round(base.recall, 4)
        baseline_rows.append({"chan_id": cid, "spacecraft": ch.spacecraft, **base.to_dict()})
        per_channel.append(row_out)

        sc = res.score
        logger.info(
            f"    LSTM  TP={sc.tp} FP={sc.fp} FN={sc.fn}  "
            f"(P={sc.precision:.2f} R={sc.recall:.2f})  |  "
            f"z-score TP={base.tp} FP={base.fp} FN={base.fn}  "
            f"(P={base.precision:.2f} R={base.recall:.2f})"
        )

        if make_plots and cid in plot_channels:
            plot_prediction(
                cid,
                res.y_true,
                res.y_hat,
                res.e_s,
                res.epsilons,
                ch.anomaly_sequences,
                res.pred_seqs,
                fig_dir / f"{cid}_prediction.png",
                l_s=cfg["windowing"]["l_s"],
            )
            plot_error_diagnostics(res.e_s, res.epsilons, fig_dir / f"{cid}_errors.png")
            plot_channel_overview(ch, fig_dir / f"{cid}_overview.png", detected=res.pred_seqs)

    # ---- aggregate -----------------------------------------------------
    model_scores = aggregate([r.score for r in results.values()])
    baseline_scores = aggregate([_row_to_score(r) for r in baseline_rows])

    summary = {
        "run_id": run_id,
        "config": str(config_path),
        "n_channels": len(results),
        "wall_time_s": round(time.time() - t_start, 1),
        "dataset": dataset_summary(data_root, cfg["data"]["labels_file"]),
        "lstm": {k: _clean(v) for k, v in model_scores.items()},
        "zscore_baseline": {k: _clean(v) for k, v in baseline_scores.items()},
        "thresholding_mode": cfg["threshold"].get("mode", "windowed"),
        "seed": seed,
    }

    save_json(per_channel, run_dir / "per_channel.json")
    save_json(summary, run_dir / "summary.json")

    scoreboard_md = (
        "# Results\n\n"
        f"Run `{run_id}` - {len(results)} channels - {summary['thresholding_mode']} thresholding\n\n"
        "## LSTM predictor + nonparametric dynamic threshold\n\n"
        + format_scoreboard(model_scores)
        + "\n\n## Baseline: 3-sigma z-score on raw telemetry (train-only mean/std)\n\n"
        + format_scoreboard(baseline_scores)
        + "\n"
    )
    (run_dir / "scoreboard.md").write_text(scoreboard_md, encoding="utf-8")

    if make_plots:
        base_by_chan = {r["chan_id"]: r for r in baseline_rows}
        merged = []
        for row in per_channel:
            row = dict(row)
            b = base_by_chan.get(row["chan_id"], {})
            row["baseline_recall"] = b.get("recall", np.nan)
            merged.append(row)
        if merged:
            plot_results_overview(merged, fig_dir / "results_overview.png")
        plot_baseline_vs_model(model_scores, baseline_scores, fig_dir / "baseline_vs_model.png")

    print()
    print(scoreboard_md)
    logger.info(f"Done in {summary['wall_time_s']}s -> {run_dir}")
    return summary


def _clean(d: Dict) -> Dict:
    """NaN/Inf -> None for JSON."""
    out = {}
    for k, v in d.items():
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            out[k] = None
        else:
            out[k] = v
    return out


def _row_to_score(row: Dict) -> ChannelScore:
    sc = ChannelScore(
        chan_id=row["chan_id"],
        spacecraft=row["spacecraft"],
        tp=row["tp"],
        fp=row["fp"],
        fn=row["fn"],
        n_true=row["n_true"],
        n_pred=row["n_pred"],
    )
    sc.by_class = row.get("by_class", {})
    return sc


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the LSTM anomaly detection experiment")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--channels", nargs="*", default=None, help="channel ids, e.g. P-1 T-1")
    parser.add_argument("--max-channels", type=int, default=None)
    parser.add_argument("--no-reuse", action="store_true", help="retrain even if a model exists")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--plot-channels", nargs="*", default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)

    setup_logging(True)
    run_experiment(
        args.config,
        channel_ids=args.channels,
        max_channels=args.max_channels,
        reuse_models=not args.no_reuse,
        make_plots=not args.no_plots,
        plot_channels=args.plot_channels,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
