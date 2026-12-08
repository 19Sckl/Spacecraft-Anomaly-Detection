"""
colab_utils.py — makes this repo work in Google Colab with one call.

Usage in any Colab notebook (after `!git clone` or `%cd /content/...`):

    import colab_utils
    colab_utils.setup(project_dir="/content/spacecraft-anomaly-detection")

or, if you have uploaded the repo as a zip:

    import colab_utils
    colab_utils.setup(project_dir="/content", zip_path="/content/spacecraft-anomaly-detection.zip")

What it does:
  * installs the Python dependencies that Colab does not ship with;
  * puts the repo root on sys.path so `from src... import ...` works;
  * sets a writable MPLCONFIGDIR (avoids a Colab cache warning);
  * downloads and lays out the SMAP/MSL dataset into data/ if missing;
  * prints GPU/CPU status so you know what you are training on.
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_MARKER = Path("src") / "data.py"


def _run(cmd: list[str], check: bool = True) -> int:
    print("$", " ".join(cmd))
    return subprocess.call(cmd, check=False) if not check else subprocess.check_call(cmd)


def _ensure_deps() -> None:
    """Install only what is missing; Colab already has numpy/pandas/matplotlib."""
    try:
        import torch  # noqa: F401
    except ImportError:
        _run([sys.executable, "-m", "pip", "install", "-q", "torch"])
    try:
        import yaml  # noqa: F401
    except ImportError:
        _run([sys.executable, "-m", "pip", "install", "-q", "PyYAML"])


def _unzip_if_needed(zip_path: str, project_dir: str | Path) -> Path:
    project_dir = Path(project_dir)
    if (project_dir / REPO_MARKER).exists():
        return project_dir
    zp = Path(zip_path)
    if zp.exists():
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(project_dir)
        # if the zip contained a single top-level folder, descend into it
        entries = [p for p in project_dir.iterdir() if p.is_dir()]
        for e in entries:
            if (e / REPO_MARKER).exists():
                return e
    return project_dir


def download_data(root: str | Path = "data", quiet: bool = False) -> Path:
    """Download + extract the Kaggle SMAP/MSL release into `root`/data.

    Works in Colab and locally; uses the public Kaggle API endpoint, so no
    API token is required.
    """
    root = Path(root)
    data_dir = root / "data"
    if (data_dir / "labeled_anomalies.csv").exists() and (data_dir / "train").is_dir():
        if not quiet:
            print(f"data already present in {data_dir.resolve()}")
        return data_dir

    url = (
        "https://www.kaggle.com/api/v1/datasets/download/"
        "patrickfleith/nasa-anomaly-detection-dataset-smap-msl"
    )
    tmp = root / "_nasa_smap_msl.zip"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if not tmp.exists():
        try:
            import urllib.request

            if not quiet:
                print(f"downloading {url}\n  -> {tmp}")
            urllib.request.urlretrieve(url, tmp)
        except Exception as exc:  # pragma: no cover - network dependent
            raise RuntimeError(
                "Could not download the dataset automatically. In Colab you can also do:\n"
                "  !pip install -q kagglehub && python -c \"import kagglehub; "
                "print(kagglehub.dataset_download('patrickfleith/nasa-anomaly-detection-dataset-smap-msl'))\"\n"
                "or download it manually from Kaggle and call colab_utils.unpack_zip(path)"
            ) from exc

    return unpack_zip(tmp, root)


def unpack_zip(zip_path: str | Path, root: str | Path = ".") -> Path:
    """Unpack the Kaggle zip (which nests data/data/) into a clean layout:

        root/data/train/*.npy
        root/data/test/*.npy
        root/data/labeled_anomalies.csv
        root/data/2018-05-19_15.00.10/   (reference predictions, optional)
    """
    import shutil

    root = Path(root)
    data_dir = root / "data"
    tmp = data_dir / "_unzip"
    if tmp.exists():
        shutil.rmtree(tmp)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)

    candidates = [
        p for p in tmp.rglob("*")
        if p.is_dir() and (p / "train").is_dir() and (p / "test").is_dir()
    ]
    if not candidates:
        raise RuntimeError("could not find train/ and test/ inside the archive")
    inner = candidates[0]

    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        target = data_dir / name
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(inner / name), str(target))

    label = next(tmp.rglob("labeled_anomalies.csv"), None)
    if label is None:
        raise RuntimeError("labeled_anomalies.csv not found in the archive")
    shutil.copy(label, data_dir / "labeled_anomalies.csv")

    # keep the bundled reference predictions if present (used by --replay-reference)
    for run in inner.iterdir():
        if run.is_dir() and (run / "y_hat").is_dir():
            target = data_dir / run.name
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(run), str(target))
            break

    shutil.rmtree(tmp)
    print(f"dataset ready at {data_dir.resolve()}")
    return data_dir


def setup(project_dir: str | Path = ".", zip_path: str | None = None,
          download: bool = True, quiet: bool = False) -> Path:
    """One-call Colab bootstrap. Returns the project directory."""
    _ensure_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    proj = Path(project_dir)
    if not (proj / REPO_MARKER).exists() and zip_path:
        proj = _unzip_if_needed(zip_path, proj)
    if (proj / REPO_MARKER).exists() and str(proj.resolve()) not in sys.path:
        sys.path.insert(0, str(proj.resolve()))

    if download:
        try:
            download_data(proj, quiet=quiet)   # creates proj/data/...
        except Exception as exc:  # keep going: user may already have data
            print(f"[warn] dataset install skipped: {exc}")

    try:
        import torch

        gpu = torch.cuda.is_available()
        print(f"torch {torch.__version__} | CUDA available: {gpu}"
              + (f" | {torch.cuda.get_device_name(0)}" if gpu else ""))
    except Exception:
        pass
    print(f"project dir: {proj.resolve()}")
    return proj


if __name__ == "__main__":
    setup(".")
