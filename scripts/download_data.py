#!/usr/bin/env python3
"""Download the SMAP / MSL telemetry dataset from Kaggle and lay it out as::

    data/
      train/<chan>.npy
      test/<chan>.npy
      labeled_anomalies.csv
      2018-05-19_15.00.10/     (optional reference predictions bundled with the release)

Usage
-----
    python scripts/download_data.py                 # uses the public Kaggle API endpoint
    python scripts/download_data.py --keep-raw      # also keep the raw zip in data/_raw
    python scripts/download_data.py --skip-download # re-extract an existing zip

The Kaggle dataset id is ``patrickfleith/nasa-anomaly-detection-dataset-smap-msl``.
No Kaggle account is needed for this public endpoint, but if it ever rate-limits
you, use ``kaggle datasets download -d <id>`` with your API token instead.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "patrickfleith/nasa-anomaly-detection-dataset-smap-msl"
)


def download(dest_zip: Path) -> None:
    """Fetch the Kaggle archive to ``dest_zip``."""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {DATASET_URL}\n  -> {dest_zip}")
    urllib.request.urlretrieve(DATASET_URL, dest_zip)


def extract(zip_path: Path, data_dir: Path, keep_raw: bool = False) -> None:
    """Unpack the release into ``data_dir`` (train/, test/, labels, reference run)."""
    tmp = data_dir / "_unzip"
    if tmp.exists():
        shutil.rmtree(tmp)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)

    # The release nests everything under data/data/ ; find the folder holding train/ and test/
    candidates = [
        p for p in tmp.rglob("*")
        if p.is_dir() and (p / "train").is_dir() and (p / "test").is_dir()
    ]
    if not candidates:
        raise SystemExit("could not find train/ and test/ inside the archive")
    inner = candidates[0]

    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        target = data_dir / name
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(inner / name), str(target))

    # labels file sits next to the data/data folder in this release
    label = next(tmp.rglob("labeled_anomalies.csv"), None)
    if label is None:
        raise SystemExit("labeled_anomalies.csv not found in the archive")
    shutil.copy(label, data_dir / "labeled_anomalies.csv")

    # reference predictions (optional but handy for --replay-reference)
    for run in inner.iterdir():
        if run.is_dir() and (run / "y_hat").is_dir():
            target = data_dir / run.name
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(run), str(target))
            print(f"kept reference run: {target}")
            break

    shutil.rmtree(tmp)
    if not keep_raw:
        zip_path.unlink()


def verify(data_dir: Path) -> None:
    """Sanity check the extracted layout (82 rows / 105 anomalies / all files present)."""
    import numpy as np
    import pandas as pd

    df = pd.read_csv(data_dir / "labeled_anomalies.csv")
    missing = [
        c
        for c in df.chan_id
        if not (data_dir / "train" / f"{c}.npy").exists()
        or not (data_dir / "test" / f"{c}.npy").exists()
    ]
    # the CSV cell looks like "[[2149, 2349], [4536, 4844]]": one outer list plus
    # one inner list per anomaly sequence
    n_seq = df.anomaly_sequences.apply(lambda s: max(0, str(s).count("[") - 1)).sum()
    print(
        f"channels: {len(df)}  "
        f"(SMAP {int((df.spacecraft == 'SMAP').sum())}, MSL {int((df.spacecraft == 'MSL').sum())})"
    )
    print(f"labelled anomaly sequences: {n_seq}  (expected 105)")
    print(f"missing channels: {len(missing)}")
    if missing:
        print("  ", missing[:10])
        sys.exit(1)
    a = np.load(data_dir / "train" / f"{df.chan_id.iloc[0]}.npy")
    b = np.load(data_dir / "test" / f"{df.chan_id.iloc[0]}.npy")
    print(f"example {df.chan_id.iloc[0]}: train {a.shape}, test {b.shape}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and unpack the SMAP/MSL dataset")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--zip", default=str(ROOT / "data" / "_nasa_smap_msl.zip"))
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--skip-download", action="store_true", help="only re-extract an existing zip")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    zip_path = Path(args.zip)
    if not args.skip_download and not zip_path.exists():
        download(zip_path)
    if not zip_path.exists():
        raise SystemExit(f"zip not found: {zip_path}")
    extract(zip_path, data_dir, keep_raw=args.keep_raw)
    verify(data_dir)


if __name__ == "__main__":
    main()
