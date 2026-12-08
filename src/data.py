"""Loading the SMAP / MSL telemetry dataset and its expert anomaly labels.

Dataset layout (Kaggle: patrickfleith/nasa-anomaly-detection-dataset-smap-msl)::

    data/
      train/<chan_id>.npy      shape (n_steps, n_inputs)   column 0 = telemetry
      test/<chan_id>.npy       shape (n_steps, n_inputs)   other columns = one-hot commands
    labeled_anomalies.csv        chan_id, spacecraft, anomaly_sequences, class, num_values

``anomaly_sequences`` is a stringified list of ``[start, end]`` step indices *into
the test file* (inclusive), and ``class`` is a parallel list of
``"point"``/``"contextual"``.

Dataset quirks worth knowing about (see :func:`label_audit`):

* the shipped CSV has 82 rows but only 81 unique ``chan_id`` values -- ``P-2``
  is listed twice with slightly different spans;
* ``T-10`` has telemetry files but no label row.

The paper's accounting is *82 rows / 105 anomalies*, so the pipeline uses every
row by default; pass ``dedupe=True`` to :func:`load_labels` for the
81-channel / 104-anomaly view.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Channel:
    """One telemetry stream (a single sensor / channel)."""

    chan_id: str
    spacecraft: str  # "SMAP" or "MSL"
    train: np.ndarray  # (n_steps, n_inputs)
    test: np.ndarray  # (n_steps, n_inputs)
    anomaly_sequences: List[List[int]] = field(default_factory=list)  # [[start, end], ...] inclusive
    anomaly_classes: List[str] = field(default_factory=list)  # parallel: "point" | "contextual"

    # -- convenience -----------------------------------------------------
    @property
    def train_values(self) -> np.ndarray:
        """Telemetry value (column 0) of the training file."""
        return self.train[:, 0]

    @property
    def test_values(self) -> np.ndarray:
        """Telemetry value (column 0) of the test file."""
        return self.test[:, 0]

    @property
    def n_inputs(self) -> int:
        return self.train.shape[1]

    def anomalies_by_class(self, cls: str) -> List[List[int]]:
        return [s for s, c in zip(self.anomaly_sequences, self.anomaly_classes) if c == cls]


def parse_sequences(cell: str) -> List[List[int]]:
    """'[[2149, 2349], [4536, 4844]]' -> [[2149, 2349], [4536, 4844]]."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    if isinstance(cell, (list, tuple)):
        return [[int(a), int(b)] for a, b in cell]
    text = str(cell).strip()
    if not text or text.lower() in {"nan", "none", "[]"}:
        return []
    seqs = ast.literal_eval(text)
    return [[int(a), int(b)] for a, b in seqs]


def parse_classes(cell: str) -> List[str]:
    """'[contextual, contextual]' (CSV quirk: bare strings) -> ['contextual', 'contextual']."""
    if isinstance(cell, (list, tuple)):
        return [str(c).strip().strip("'\"") for c in cell]
    text = str(cell).strip()
    if not text or text.lower() in {"nan", "none"}:
        return []
    # bare tokens are not valid python literals, so quote them first
    if text.startswith("["):
        inner = text[1:-1].strip()
        if not inner:
            return []
        tokens = [t.strip().strip("'\"") for t in inner.split(",")]
        return [t for t in tokens if t]
    return [text.strip().strip("'\"")]


def load_labels(
    data_root: str | Path,
    labels_file: str = "labeled_anomalies.csv",
    dedupe: bool = False,
) -> pd.DataFrame:
    """Read ``labeled_anomalies.csv`` and parse the sequence/class columns.

    Parameters
    ----------
    dedupe : keep the first row per ``chan_id`` (81 channels / 104 anomalies)
             instead of every row (82 / 105, the paper's accounting).
    """
    df = pd.read_csv(Path(data_root) / labels_file)
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(parse_sequences)
    df["anomaly_classes"] = df["class"].apply(parse_classes)
    if dedupe:
        df = df.drop_duplicates(subset="chan_id", keep="first").reset_index(drop=True)
    return df


def load_channel(data_root: str | Path, row: pd.Series) -> Channel:
    """Load one channel's train/test arrays from the label row."""
    root = Path(data_root)
    chan_id = row["chan_id"]
    train = np.load(root / "train" / f"{chan_id}.npy").astype(np.float32)
    test = np.load(root / "test" / f"{chan_id}.npy").astype(np.float32)
    return Channel(
        chan_id=chan_id,
        spacecraft=row["spacecraft"],
        train=train,
        test=test,
        anomaly_sequences=row["anomaly_sequences"],
        anomaly_classes=row["anomaly_classes"],
    )


def list_channels(data_root: str | Path, labels_file: str = "labeled_anomalies.csv") -> List[str]:
    """All channel ids found in the label file (checked against disk)."""
    df = load_labels(data_root, labels_file)
    root = Path(data_root)
    ids = []
    for chan_id in df["chan_id"]:
        if (root / "train" / f"{chan_id}.npy").exists() and (root / "test" / f"{chan_id}.npy").exists():
            ids.append(chan_id)
    return ids


def dataset_summary(data_root: str | Path, labels_file: str = "labeled_anomalies.csv") -> Dict:
    """Small stats table used in the README / notebook."""
    df = load_labels(data_root, labels_file)
    n_sequences = int(df["anomaly_sequences"].apply(len).sum())
    by_sc = df.groupby("spacecraft").agg(
        n_channels=("chan_id", "count"),
        n_values=("num_values", "sum"),
        n_anomalies=("anomaly_sequences", lambda s: int(s.apply(len).sum())),
    )
    cls_counts: Dict[str, int] = {}
    for classes in df["anomaly_classes"]:
        for c in classes:
            cls_counts[c] = cls_counts.get(c, 0) + 1
    return {
        "n_channels": int(len(df)),
        "n_unique_channels": int(df["chan_id"].nunique()),
        "n_anomaly_sequences": n_sequences,
        "anomaly_classes": cls_counts,
        "by_spacecraft": by_sc.to_dict(orient="index"),
    }


def label_audit(data_root: str | Path, labels_file: str = "labeled_anomalies.csv") -> Dict:
    """Audit the shipped label CSV against the files on disk.

    Reports every row-accounting discrepancy that changes headline counts:

    * ``duplicate_rows``   -- ``chan_id`` values listed more than once;
    * ``files_without_label_row`` -- telemetry on disk with no label row;
    * ``labels_without_files``    -- label rows with no telemetry on disk;
    * ``anomalies_by_row`` / ``anomalies_deduped`` / ``unique_channels``.

    ``scripts/discrepancy_report.py`` prints this; it is the reason the same
    results can legitimately be quoted as 87/13/18 (by row) or 86/13/18
    (by unique channel).
    """
    root = Path(data_root)
    df = load_labels(root, labels_file)
    deduped = load_labels(root, labels_file, dedupe=True)

    counts = df["chan_id"].value_counts()
    duplicates = {cid: int(n) for cid, n in counts[counts > 1].items()}

    on_disk = set()
    for split in ("train", "test"):
        d = root / split
        if d.is_dir():
            on_disk |= {p.stem for p in d.glob("*.npy")}
    # a channel is usable only if BOTH files exist
    usable = {
        cid for cid in on_disk
        if (root / "train" / f"{cid}.npy").exists() and (root / "test" / f"{cid}.npy").exists()
    }
    labelled = set(df["chan_id"])

    return {
        "n_rows": int(len(df)),
        "unique_channels": int(df["chan_id"].nunique()),
        "duplicate_rows": duplicates,
        "anomalies_by_row": int(df["anomaly_sequences"].apply(len).sum()),
        "anomalies_deduped": int(deduped["anomaly_sequences"].apply(len).sum()),
        "files_without_label_row": sorted(usable - labelled),
        "labels_without_files": sorted(labelled - usable),
        "classes": df["anomaly_classes"].explode().value_counts().to_dict(),
    }


def overlap(a: Tuple[int, int] | List[int], b: Tuple[int, int] | List[int]) -> bool:
    """True if closed intervals a and b overlap."""
    return a[0] <= b[1] and b[0] <= a[1]
