"""Paths and constants shared by every script of paper 5.

Data locations can be set with environment variables. Without them, data/ of this repository is used when it
exists (the layout written by code/prep), otherwise the data folder of the author's earlier ECG project.
  ECG_PROCESSED  folder with <source>_X.npy, <source>_meta.parquet and excluded.csv written by code/prep
  PTBXL_DIR      folder of the PTB-XL 1.0.3 release (contains ptbxl_database.csv)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
_DATA = ROOT / "data" if (ROOT / "data" / "processed").exists() else ROOT.parent / "01_ecg_cross_database" / "data"

# Signals prepared by code/prep/preprocess.py (12 leads, 100 Hz, 10 s, 0.5-40 Hz, float16, mV). Read only.
PROCESSED = Path(os.environ.get("ECG_PROCESSED", _DATA / "processed"))
PTBXL_DIR = Path(os.environ.get("PTBXL_DIR", _DATA / "raw" / "ptbxl"
                                / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"))

FS = 100
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
INDEPENDENT = [0, 1, 6, 7, 8, 9, 10, 11]          # I, II, V1-V6
TRAIN_SOURCE = "ptbxl"
EXTERNAL_SOURCES = ["georgia", "chapman_shaoxing", "ningbo", "cpsc_2018", "cpsc_2018_extra"]
