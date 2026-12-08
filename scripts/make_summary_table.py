#!/usr/bin/env python3
"""Build the README/markdown results table from one or more run summaries.

Usage::

    python scripts/make_summary_table.py results/runs/trained_subset
    python scripts/make_summary_table.py results/runs/full_run --out results/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(x, digits: int = 1) -> str:
    """Format a 0-1 fraction as a percentage, or '-' when missing."""
    return f"{100 * x:.{digits}f}%" if isinstance(x, (int, float)) else "-"


def row(label: str, d: dict, show_prec: bool = True) -> str:
    tp, fp, fn = d.get("tp", "-"), d.get("fp", "-"), d.get("fn", "-")
    p = pct(d.get("precision")) if show_prec else "-"
    r = pct(d.get("recall"))
    return f"| {label} | {tp} | {fp} | {fn} | {p} | {r} |"


def build(run_dir: Path) -> str:
    """Render one ``results/runs/<run_id>/`` directory as markdown."""
    summary = json.loads((run_dir / "summary.json").read_text())
    lstm = summary["lstm"]
    base = summary["zscore_baseline"]
    lines = [
        f"# Results - `{summary.get('run_id', run_dir.name)}`",
        "",
        f"- Channels: **{summary.get('n_channels', '-')}**",
        f"- Thresholding: **{summary.get('thresholding_mode', 'windowed')}**",
    ]
    if summary.get("wall_time_s") is not None:
        lines.append(f"- Wall time: **{summary['wall_time_s']}s**")
    if summary.get("note"):
        lines.append(f"- Note: _{summary['note']}_")
    lines += [
        "",
        "## LSTM predictor + nonparametric dynamic threshold",
        "",
        "| Segment | TP | FP | FN | Precision | Recall |",
        "|---|---|---|---|---|---|",
        row("All channels", lstm["overall"]),
        row("SMAP", lstm.get("SMAP", {})),
        row("MSL", lstm.get("MSL", {})),
        "",
        "| Anomaly class | TP | FN | Recall |",
        "|---|---|---|---|",
        f"| Point | {lstm.get('class_point', {}).get('tp', '-')} "
        f"| {lstm.get('class_point', {}).get('fn', '-')} "
        f"| {pct(lstm.get('class_point', {}).get('recall'))} |",
        f"| Contextual | {lstm.get('class_contextual', {}).get('tp', '-')} "
        f"| {lstm.get('class_contextual', {}).get('fn', '-')} "
        f"| {pct(lstm.get('class_contextual', {}).get('recall'))} |",
        "",
        "## 3-sigma z-score baseline (train-only mean/std)",
        "",
        "| Segment | TP | FP | FN | Precision | Recall |",
        "|---|---|---|---|---|---|",
        row("All channels", base["overall"]),
        row("SMAP", base.get("SMAP", {})),
        row("MSL", base.get("MSL", {})),
        "",
        "*Paper reference: 84 TP / 11 FP / 21 FN -> 88.4% precision, 80.0% recall.*",
        "",
    ]

    # per-channel table
    per = json.loads((run_dir / "per_channel.json").read_text())
    if per:
        lines += [
            "## Per-channel detail",
            "",
            "| Channel | Spacecraft | TP | FP | FN | P | R | z (median) | base P | base R |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in per:
            lines.append(
                f"| {r['chan_id']} | {r['spacecraft']} | {r.get('tp', '-')} | {r.get('fp', '-')} "
                f"| {r.get('fn', '-')} | {pct(r.get('precision'))} | {pct(r.get('recall'))} "
                f"| {r.get('z_median', '-')} | {pct(r.get('baseline_precision'))} "
                f"| {pct(r.get('baseline_recall'))} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_dir", nargs="+", help="results/runs/<run_id> (one or more)")
    ap.add_argument("--out", default=None, help="write the table here instead of stdout")
    args = ap.parse_args()

    md = "\n\n---\n\n".join(build(Path(d)) for d in args.run_dir)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
