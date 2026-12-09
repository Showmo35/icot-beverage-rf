"""Locations of the dataset and of everything the experiments write.

ICOT_DATA : the extracted Zenodo record, version 2 (10.5281/zenodo.25027292; v1 lacks the
            chocolate_milk training captures), i.e. the folder holding data/, metadata/ and splits/
            (default: <repo>/data/ICOT_Beverage_RF_v2)
ICOT_WORK : working directory for caches, trained models, results and figures
            (default: <repo>/work)
"""
import os
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
DATA = Path(os.environ.get('ICOT_DATA', REPO / 'data' / 'ICOT_Beverage_RF_v2'))
WORK = Path(os.environ.get('ICOT_WORK', REPO / 'work'))

CACHE = WORK / 'cache'          # preprocessed arrays (prepare_data.py)
RUNS = WORK / 'runs'            # trained networks and their predictions
RESULTS = WORK / 'results'      # tables and statistics
FIGURES = WORK / 'figures'
META = WORK / 'capture_metadata.csv'        # per-capture metadata (prepare_data.py)
AUDIT = SRC / 'canonical_audit.csv'         # L0-L3 tuple per class

for _d in (CACHE, RUNS, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
