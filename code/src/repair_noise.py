"""Step 11: detect, repair, classify for noise on one electrode (no model is refitted).

The noise decoder (isolation_cnn.py, syndrome input, trained with synthetic noise) names the electrode k. The fault
lies along the column a_k of the electrode-to-lead matrix, so the 7 directions orthogonal to a_k are free of it.
Repair is the linear minimum mean square estimate of the 8 leads from these 7 directions with the covariance C of
the clean training folds:  y_hat = C B^T (B C B^T)^-1 B y,  B = basis of the complement of a_k.
Soft repair (Wiener): the fault estimate e_hat = a_k^+ (y - y_hat) has variance sigma^2 + v_k, where v_k is the
prediction error of clean records; sigma^2 is estimated per record and only the share sigma^2 / (sigma^2 + v_k)
of e_hat is removed, so that weak faults leave the record almost untouched.
Classifiers: plain and augmented (classifier_headroom.py). Test: recorded noise (em, ma) at 0 / 6 / 12 dB on a
random electrode of every record of fold 9, the same faults for all methods.
Writes results/repair_noise.csv.
"""
import numpy as np
import pandas as pd
import torch
from scipy.linalg import null_space

from classifier_headroom import Classifier, macro_auc, predict as classify
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, fit_whitening
from isolation_linear import A, covariance, load
from isolation_real_noise import noise_bank, segments


def repair_matrices(cov):
    out = []
    for k in range(9):
        b = null_space(A[:, k][None, :]).T                   # (7, 8)
        out.append(cov @ b.T @ np.linalg.inv(b @ cov @ b.T) @ b)
    return np.stack(out).astype(np.float32)                  # (9, 8, 8)


def main():
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    cov = covariance(arr, fit)
    wf, dp, _ = fit_whitening(cov)
    y_thr, y_val = load(thr_idx, arr), load(val, arr)
    labels = meta.iloc[np.sort(val)][classes].values.astype(int)
    r = repair_matrices(cov)
    u = (A / (A ** 2).sum(axis=0)).T.astype(np.float32)      # (9, 8): a_k^+ for every electrode
    v = np.array([u[k] @ (np.eye(8) - r[k]) @ cov @ (np.eye(8) - r[k]).T @ u[k] for k in range(9)])

    decoder = Decoder(wf, dp)
    decoder.load_state_dict(torch.load(RESULTS / "experiments" / "isolation_cnn.pt"))
    clfs = {}
    for name in ("plain", "aug"):
        clfs[name] = Classifier(len(classes))
        clfs[name].load_state_dict(torch.load(RESULTS / "experiments" / f"classifier_{name}.pt"))
    thr = np.quantile(1 - predict(decoder, y_thr)[:, 0], 0.95)

    def repair(y, k_true=None, soft=False):
        if k_true is None:
            p = predict(decoder, y)
            k = np.where(1 - p[:, 0] > thr, p[:, 1:].argmax(axis=1), -1)
        else:
            k = k_true
        mean = y.mean(axis=2, keepdims=True)
        out = y.copy()
        for j in range(9):
            yc = (y - mean)[k == j]
            hat = np.einsum("lm,nmt->nlt", r[j], yc)
            if soft:
                e = np.einsum("l,nlt->nt", u[j], yc - hat)
                sigma2 = np.maximum(e.var(axis=1) - v[j], 0)
                hat = yc - A32[:, j][None, :, None] * (sigma2 / (sigma2 + v[j]))[:, None, None] * e[:, None, :]
            out[k == j] = hat + mean[k == j]
        return out.astype(np.float32)

    def row(cond, snr, y, k_true):
        yr, ys = repair(y), repair(y, soft=True)
        res = {"condition": cond, "snr_db": snr}
        for name, clf in clfs.items():
            res[name] = macro_auc(labels, classify(clf, y))[0]
            res["repair_" + name] = macro_auc(labels, classify(clf, yr))[0]
            res["soft_" + name] = macro_auc(labels, classify(clf, ys))[0]
        if k_true is not None:
            res["repair_plain_k_known"] = macro_auc(labels, classify(clfs["plain"], repair(y, k_true)))[0]
        return res

    n, t = len(y_val), y_val.shape[2]
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    rows = [row("clean", np.nan, y_val, None)]
    for ki, kind in enumerate(("em", "ma")):
        bank = noise_bank(kind)
        for snr in (0, 6, 12):
            rng = np.random.default_rng([7, ki, snr])
            k = rng.integers(0, 9, n)
            e = segments(bank, n, t, rng) * (scale * 10 ** (-snr / 20))[:, None]
            yf = (y_val + A32[:, k].T[:, :, None] * e[:, None, :]).astype(np.float32)
            rows.append(row(kind, snr, yf, k))
            print(kind, snr, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "repair_noise.csv", index=False)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
