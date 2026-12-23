"""PTB-XL recordings of the study: 8 independent leads, 100 Hz, 10 s, in mV (prepared by release/code/prep).

fit    folds 1 to 7   reader                                   a quality note of the cardiologists excludes a recording everywhere
A      fold 8, one half of the patients    decision thresholds, scale of the reader, alarm threshold of the front end
B      fold 8, the other half              critical values
test   fold 9                              development reading
held   fold 10                             read once under the second protocol; an earlier study of the front end used this fold, nothing of the certificate was chosen on it
noted_test, noted_held                     recordings of folds 9 and 10 that carry a quality note: real disturbances, compared with the diagnoses
Folds 8 to 10 give one recording per patient, drawn at random, so that recordings are independent units.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import PROCESSED, PTBXL_DIR, RESULTS, TRAIN_SOURCE  # noqa: E402
from isolation_linear import load  # noqa: E402

OUT = RESULTS / "certificate"
NOTES = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
FREQUENT = 100                                                      # positives in the fitting recordings that a label needs


class PTBXL:
    def __init__(self):
        meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
        self.array = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
        self.classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
        self.labels = meta[self.classes].values.astype(bool)
        db = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv").set_index("ecg_id").loc[meta.record.astype(int).values]
        self.patient, self.notes = db.patient_id.values.astype(int), db[NOTES].notna().any(axis=1).values
        fold = meta.strat_fold.values
        f8 = np.unique(self.patient[fold == 8])
        half = np.random.default_rng(8).permutation(f8)[: len(f8) // 2]
        self.parts = {"fit": np.flatnonzero((fold <= 7) & ~self.notes), "fold8": self.one_each(np.flatnonzero((fold == 8) & ~self.notes), 80), "test": self.one_each(np.flatnonzero((fold == 9) & ~self.notes), 90),
                      "held": self.one_each(np.flatnonzero((fold == 10) & ~self.notes), 100), "noted_test": self.one_each(np.flatnonzero((fold == 9) & self.notes), 91), "noted_held": self.one_each(np.flatnonzero((fold == 10) & self.notes), 101)}
        self.in_a = np.isin(self.patient[self.parts["fold8"]], half)
        self.frequent = np.array([self.labels[self.parts["fit"], j].sum() >= FREQUENT for j in range(len(self.classes))])

    def one_each(self, rows, seed):
        rows = np.random.default_rng(seed).permutation(rows)
        return np.sort(rows[np.unique(self.patient[rows], return_index=True)[1]])

    def signals(self, part):
        return load(self.parts[part], self.array)


if __name__ == "__main__":
    d = PTBXL()
    p = {k: set(d.patient[v]) for k, v in d.parts.items()} | {"A": set(d.patient[d.parts["fold8"]][d.in_a]), "B": set(d.patient[d.parts["fold8"]][~d.in_a])}
    assert not (p["fit"] & p["fold8"] or p["fit"] & p["test"] or p["fold8"] & p["test"] or p["A"] & p["B"])
    assert not ((p["held"] | p["noted_held"]) & (p["fit"] | p["fold8"] | p["test"] | p["noted_test"])) and not (p["noted_test"] & (p["fit"] | p["fold8"]))
    assert all(len(np.unique(d.patient[d.parts[q]])) == len(d.parts[q]) for q in ("fold8", "test", "held", "noted_test", "noted_held"))
    x = d.signals("test")
    assert x.shape[1:] == (8, 1000) and np.isfinite(x).all() and (np.diff(d.parts["test"]) > 0).all()
    print({k: len(v) for k, v in d.parts.items()}, "A", int(d.in_a.sum()), "B", int((~d.in_a).sum()), "labels", int(d.frequent.sum()), [c for c, f in zip(d.classes, d.frequent) if not f], "left out")
    print("test passed: no patient in two parts")
