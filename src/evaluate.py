"""Event-level scoring, exactly like the paper.

An anomaly counts as FOUND (true positive) if ANY predicted anomalous sequence
overlaps its ``[start, end]`` interval. Every predicted sequence that overlaps no
true anomaly is a false positive. Missed true anomalies are false negatives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence

from .data import overlap


@dataclass
class ChannelScore:
    """Event-level TP/FP/FN for one channel."""

    chan_id: str
    spacecraft: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    n_true: int = 0
    n_pred: int = 0
    # per-class bookkeeping: class -> dict(tp, fn)
    by_class: Dict[str, Dict[str, int]] = field(default_factory=dict)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 1.0

    def to_dict(self) -> Dict:
        return {
            "chan_id": self.chan_id,
            "spacecraft": self.spacecraft,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "n_true": self.n_true,
            "n_pred": self.n_pred,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "by_class": self.by_class,
        }


def score_sequences(
    pred_seqs: Sequence[Sequence[int]],
    true_seqs: Sequence[Sequence[int]],
    true_classes: Optional[Sequence[str]] = None,
    chan_id: str = "",
    spacecraft: str = "",
) -> ChannelScore:
    """Score one channel's predicted sequences against the expert labels."""
    sc = ChannelScore(
        chan_id=chan_id, spacecraft=spacecraft, n_true=len(true_seqs), n_pred=len(pred_seqs)
    )

    # TP: every true anomaly overlapped by at least one prediction
    found = [any(overlap(p, t) for p in pred_seqs) for t in true_seqs]
    sc.tp = int(sum(found))
    sc.fn = int(sum(not f for f in found))
    # FP: every predicted sequence that overlaps no true anomaly
    sc.fp = int(sum(not any(overlap(p, t) for t in true_seqs) for p in pred_seqs))

    if true_classes is not None:
        for _t, c, f in zip(true_seqs, true_classes, found):
            d = sc.by_class.setdefault(c, {"tp": 0, "fn": 0})
            d["tp" if f else "fn"] += 1
    return sc


# ----------------------------------------------------------------------------
# Aggregation across channels / spacecraft / anomaly classes
# ----------------------------------------------------------------------------
def _pr(tp: int, fp: int, fn: int) -> Dict[str, float]:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
    }


def aggregate(scores: Iterable[ChannelScore]) -> Dict[str, Dict]:
    """Aggregate event-level counts overall, per spacecraft and per class."""
    scores = list(scores)
    out: Dict[str, Dict] = {}

    def totals(items):
        tp = sum(s.tp for s in items)
        fp = sum(s.fp for s in items)
        fn = sum(s.fn for s in items)
        return _pr(tp, fp, fn)

    out["overall"] = totals(scores)
    out["overall"]["n_channels"] = len(scores)
    out["overall"]["n_true"] = sum(s.n_true for s in scores)
    out["overall"]["n_pred"] = sum(s.n_pred for s in scores)

    for sc_name in ("SMAP", "MSL"):
        subset = [s for s in scores if s.spacecraft == sc_name]
        out[sc_name] = totals(subset)
        out[sc_name]["n_channels"] = len(subset)

    # class-wise TP/FN (FP has no class -- a false alarm is a false alarm).
    # Only emitted when the caller supplied class labels; a ChannelScore without
    # by_class info contributes nothing here (recall still comes from TP/FN).
    for cls in ("point", "contextual"):
        if not any(cls in s.by_class for s in scores):
            continue
        tp = sum(d.get("tp", 0) for s in scores for c, d in s.by_class.items() if c == cls)
        fn = sum(d.get("fn", 0) for s in scores for c, d in s.by_class.items() if c == cls)
        out[f"class_{cls}"] = {
            "tp": tp,
            "fn": fn,
            "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
            # point-level precision is not well defined across classes; keep
            # the count of false alarms for reference
            "false_alarms_overall": out["overall"]["fp"],
        }
    return out


def _fmt_pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{x:.1%}"


def format_scoreboard(agg: Dict[str, Dict]) -> str:
    """Markdown table for the README / notebook output."""
    lines = [
        "| Segment | TP | FP | FN | Precision | Recall |",
        "|---|---|---|---|---|---|",
    ]
    n_ch = agg.get("overall", {}).get("n_channels", 0)
    for key, label in [
        ("overall", f"All {n_ch} channels"),
        ("SMAP", "SMAP"),
        ("MSL", "MSL"),
    ]:
        d = agg.get(key, {})
        lines.append(
            f"| {label} | {d.get('tp', '-')} | {d.get('fp', '-')} | {d.get('fn', '-')} "
            f"| {_fmt_pct(d.get('precision'))} | {_fmt_pct(d.get('recall'))} |"
        )
    for key, label in [
        ("class_point", "Point (recall)"),
        ("class_contextual", "Contextual (recall)"),
    ]:
        d = agg.get(key, {})
        if not d:
            continue
        lines.append(
            f"| {label} | {d.get('tp', '-')} | - | {d.get('fn', '-')} | - "
            f"| {_fmt_pct(d.get('recall'))} |"
        )
    return "\n".join(lines)
