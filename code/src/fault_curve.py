"""Step 16: macro AUC against the number of faulty electrodes f = 0..3 (the code repairs one electrode per pass).

Front end: wide decoder (isolation_wide.py), soft repair of the most likely electrode, up to --passes passes.
Baseline: classifier augmented with interchange, synthetic and recorded noise (augreal). Test noise: second half of
the recorded em / ma noise, each faulty electrode with its own segment at the given SNR, electrodes distinct.
Fold 9, paired bootstrap over records (1000 resamples, mean over seeds). Writes results/fault_curve.csv.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from classifier_headroom import build, predict as classify
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, fit_whitening
from isolation_linear import A, covariance, load
from isolation_real_noise import noise_bank, segments
from repair_noise import repair_matrices
from repair_noise_seeds import macro_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    cov = covariance(arr, fit)
    wf, dp, _ = fit_whitening(cov)
    y_thr, y_val = load(thr_idx, arr), load(val, arr)
    val_meta = meta.iloc[np.sort(val)]
    keep = val_meta[classes].values.sum(axis=0) >= 10
    labels = val_meta[classes].values.astype(int)[:, keep]
    r = repair_matrices(cov)
    u = (A / (A ** 2).sum(axis=0)).T.astype(np.float32)
    v = np.array([u[k] @ (np.eye(8) - r[k]) @ cov @ (np.eye(8) - r[k]).T @ u[k] for k in range(9)])
    exp = RESULTS / "experiments"

    def soft_repair(decoder, thr, y, passes):
        """Returns the repaired records and the number of passes that changed each record."""
        y, used = y.copy(), np.zeros(len(y), int)
        for _ in range(passes):
            p = predict(decoder, y)
            k = np.where(1 - p[:, 0] > thr, p[:, 1:10].argmax(axis=1), -1)
            used += k >= 0
            mean = y.mean(axis=2, keepdims=True)
            for j in range(9):
                if not (k == j).any():
                    continue
                yc = (y - mean)[k == j]
                e = np.einsum("l,nlt->nt", u[j], yc - np.einsum("lm,nmt->nlt", r[j], yc))
                s2 = np.maximum(e.var(axis=1) - v[j], 0)
                y[k == j] = yc - A32[:, j][None, :, None] * (s2 / (s2 + v[j]))[:, None, None] * e[:, None, :] + mean[k == j]
        return y.astype(np.float32), used

    n, t = len(y_val), y_val.shape[2]
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    banks = {kind: (lambda b: b[:, b.shape[1] // 2:])(noise_bank(kind)) for kind in ("em", "ma")}

    def faulty(kind, snr, count):
        rng = np.random.default_rng([17, kind == "ma", snr + 6, count])
        order = np.argsort(rng.random((n, 9)), axis=1)           # distinct electrodes per record
        y = y_val.copy()
        for c in range(count):
            e = segments(banks[kind], n, t, rng) * (scale * 10 ** (-snr / 20))[:, None]
            y = y + A32[:, order[:, c]].T[:, :, None] * e[:, None, :]
        return y.astype(np.float32)

    models = {}
    for s in args.seeds:
        sfx = "" if s == 0 else f"_s{s}"
        dec = Decoder(wf, dp, n_out=11)
        dec.load_state_dict(torch.load(exp / f"isolation_wide{sfx}.pt"))
        clf = build("cnn", len(classes))
        clf.load_state_dict(torch.load(exp / f"classifier_augreal{sfx}.pt"))
        models[s] = (dec, np.quantile(1 - predict(dec, y_thr)[:, 0], 0.95), clf)

    boot = np.random.default_rng(0).integers(0, n, (1000, n))
    rows = []
    for kind, snr in (("em", 0), ("em", -6), ("ma", 0)):
        for count in range(4):
            y = faulty(kind, snr, count)
            pa, pr, used = [], [], []
            for s in args.seeds:
                dec, thr, clf = models[s]
                yr, n_used = soft_repair(dec, thr, y, args.passes)
                pa.append(classify(clf, y)[:, keep])
                pr.append(classify(clf, yr)[:, keep])
                used.append(n_used.mean())
            diff = np.array([np.mean([macro_auc(labels[b], q[b]) - macro_auc(labels[b], p[b]) for q, p in zip(pr, pa)])
                             for b in boot])
            a, b_ = np.mean([macro_auc(labels, p) for p in pa]), np.mean([macro_auc(labels, p) for p in pr])
            res = {"noise": kind, "snr_db": snr, "faulty_electrodes": count, "augmented": a, "repair+augmented": b_,
                   "gain": b_ - a, "gain_lo": np.quantile(diff, 0.025), "gain_hi": np.quantile(diff, 0.975),
                   "mean_passes_used": np.mean(used)}
            rows.append(res)
            print(res, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / ("fault_curve.csv" if args.passes == 3 else f"fault_curve_p{args.passes}.csv"), index=False)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
