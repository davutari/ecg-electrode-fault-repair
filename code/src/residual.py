"""Residual detector without training: the syndrome of the lead system used directly.

For electrode k the leads are predicted from the 7 directions orthogonal to its signature a_k (linear minimum mean
square estimate with the covariance of the clean training folds). e_k(t) = a_k^+ (y - y_hat_k) is what cannot be
explained by the other directions. z_k = robust z-score of log(var e_k / record power) against reference records.
Score of a record = max_k z_k; named electrode = argmax_k z_k.
"""
import numpy as np
import pandas as pd

from config import PROCESSED, PTBXL_DIR, ROOT, TRAIN_SOURCE
from isolation_linear import A, covariance, load
from repair_noise import repair_matrices

DB = PTBXL_DIR / "ptbxl_database.csv"
NOTES = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
U = (A / (A ** 2).sum(axis=0)).T                             # (9, 8): a_k^+


def log_ratio(y, r, chunk=2000):
    out = []
    for i in range(0, len(y), chunk):
        yc = y[i:i + chunk] - y[i:i + chunk].mean(axis=2, keepdims=True)
        power = (yc ** 2).mean(axis=(1, 2)) + 1e-12
        out.append(np.stack([np.log(np.einsum("l,nlt->nt", U[j], yc - np.einsum("lm,nmt->nlt", r[j], yc)).var(axis=1)
                                    / power + 1e-12) for j in range(9)], axis=1))
    return np.concatenate(out)


class Residual:
    """Fitted on PTB-XL folds 1-7 without a signal quality note; nothing is learned by gradient descent."""

    def __init__(self, n_ref=6000):
        meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
        arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
        fold = meta.strat_fold.values
        self.noted = pd.read_csv(DB).set_index("ecg_id").loc[meta.record.astype(int).values][NOTES] \
            .notna().any(axis=1).values
        self.cov = covariance(arr, np.flatnonzero(fold <= 7))
        self.r = repair_matrices(self.cov)
        ref = log_ratio(load(np.flatnonzero((fold <= 7) & ~self.noted)[:n_ref], arr), self.r)
        self.med = np.median(ref, axis=0)
        self.mad = np.median(np.abs(ref - self.med), axis=0)

    def z(self, y):
        return (log_ratio(y, self.r) - self.med) / self.mad

    def score(self, y):
        z = self.z(y)
        return z.max(axis=1), z.argmax(axis=1)
