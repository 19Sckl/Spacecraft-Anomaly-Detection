# Spacecraft Anomaly Detection - common tasks
#
#   make install     install runtime + dev dependencies
#   make data        download and unpack the SMAP/MSL dataset (~86 MB)
#   make test        run the unit tests
#   make lint        ruff
#   make replay      reproduce the paper numbers in ~10 s (no training)
#   make train       train the 12-channel representative subset (~60 min CPU)
#   make full        train all 82 channels (2-6 h on CPU)
#   make analysis    pruning ablation + discrepancy report
#   make visuals     regenerate the explanatory figures in visuals/ (no data needed)
#   make clean       remove caches and build artefacts

PY ?= python3

.PHONY: help install data test lint replay train full analysis visuals notebook clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## install runtime + dev dependencies
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

data:  ## download and unpack the SMAP/MSL dataset
	$(PY) scripts/download_data.py

test:  ## run the unit tests
	$(PY) -m pytest -q

lint:  ## ruff
	ruff check src scripts tests colab_utils.py

replay:  ## reproduce the paper numbers from the bundled predictions (no training)
	$(PY) scripts/run_all.py --replay-reference data/2018-05-19_15.00.10

train:  ## train the 12-channel representative subset
	bash scripts/train_subset.sh

full:  ## train all 82 channels
	$(PY) scripts/run_all.py --run-name full_run

analysis:  ## pruning ablation + discrepancy report
	$(PY) scripts/ablation_pruning.py
	$(PY) scripts/discrepancy_report.py

visuals:  ## regenerate the explanatory figures in visuals/ (no dataset needed)
	$(PY) scripts/make_visuals.py --out-dir visuals

notebook:  ## open the Colab quickstart locally
	$(PY) -m jupyter notebook notebooks/00_colab_quickstart.ipynb

clean:  ## remove caches and build artefacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
