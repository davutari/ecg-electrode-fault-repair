"""Step 17: interchange repair against the augmented classifier, PTB-XL fold 9 or an external database.

The interchange decoder (isolation_swap.py, one model) names the pair above its threshold (5 % false alarms on
clean PTB-XL fold 8) and the interchange is undone. Classifiers: plain and augreal (interchange + synthetic +
recorded noise in training), seeds 0-2. Nothing is refitted on the external database.
Rows: clean and the mean over the 8 interchanges. Gain = repair + augreal minus augreal alone, paired bootstrap
over records (1000 resamples, mean over seeds and interchanges).
Writes results/repair_interchange_ext[_<source>].csv.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from classifier_headroom import build, predict as classify
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import fit_whitening
from isolation_linear import covariance, load
from isolation_swap import NAMES, swap_matrices
from repair_noise_seeds import macro_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=TRAIN_SOURCE)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max_records", type=int, default=6000)
    args = ap.parse_args()
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    wf, dp, _ = fit_whitening(covariance(arr, fit))
    y_thr, y_val, val_meta = load(thr_idx, arr), load(val, arr), meta.iloc[np.sort(val)]
    if args.source != TRAIN_SOURCE:
        ext = pd.read_parquet(PROCESSED / f"{args.source}_meta.parquet")
        idx = np.arange(len(ext))
        if len(idx) > args.max_records:
            idx = np.sort(np.random.default_rng(0).choice(idx, args.max_records, replace=False))
        y_val, val_meta = load(idx, np.load(PROCESSED / f"{args.source}_X.npy", mmap_mode="r")), ext.iloc[idx]
    keep = val_meta[classes].values.sum(axis=0) >= 10
    labels = val_meta[classes].values.astype(int)[:, keep]
    m, exp, n = swap_matrices(), RESULTS / "experiments", len(y_val)

    decoder = Decoder(wf, dp)
    decoder.load_state_dict(torch.load(exp / "isolation_swap.pt"))
    thr = np.quantile(1 - predict(decoder, y_thr)[:, 0], 0.95)
    clf = {}
    for name in ("plain", "augreal"):
        for s in args.seeds:
            clf[name, s] = build("cnn", len(classes))
            clf[name, s].load_state_dict(torch.load(exp / f"classifier_{name}{'' if s == 0 else f'_s{s}'}.pt"))

    def repair(y):
        p = predict(decoder, y)
        fix = np.where(1 - p[:, 0] > thr, p[:, 1:len(NAMES) + 1].argmax(axis=1), -1)
        out = y.copy()
        for c in range(len(NAMES)):
            out[fix == c] = np.einsum("lm,nmt->nlt", m[c], y[fix == c])
        return out.astype(np.float32), fix

    methods = ("plain", "augreal", "repair+plain", "repair+augreal")
    boot = np.random.default_rng(0).integers(0, n, (1000, n))
    rows, diff_all = [], np.zeros(1000)
    for c, name in [(-1, "clean")] + list(enumerate(NAMES)):
        y = y_val if c < 0 else np.einsum("lm,nmt->nlt", m[c], y_val).astype(np.float32)
        yr, fix = repair(y)
        prob = {me: [classify(clf[me.split("+")[-1], s], yr if "+" in me else y)[:, keep] for s in args.seeds]
                for me in methods}
        res = {"source": args.source, "n": n, "labels": int(keep.sum()), "condition": name,
               "repaired_share": (fix >= 0).mean(), "right_pair_share": (fix == c).mean() if c >= 0 else np.nan}
        for me in methods:
            res[me] = np.mean([macro_auc(labels, p) for p in prob[me]])
        diff = np.array([np.mean([macro_auc(labels[b], q[b]) - macro_auc(labels[b], p[b])
                                  for q, p in zip(prob["repair+augreal"], prob["augreal"])]) for b in boot])
        res["gain"] = res["repair+augreal"] - res["augreal"]
        res["gain_lo"], res["gain_hi"] = np.quantile(diff, [0.025, 0.975])
        if c >= 0:
            diff_all += diff / len(NAMES)
        rows.append(res)
        print(name, f"{res['gain']:+.4f}", flush=True)
    d = pd.DataFrame(rows)
    mean = d.iloc[1:].mean(numeric_only=True).to_dict()
    mean.update(source=args.source, condition="mean of 8 interchanges")
    mean["gain_lo"], mean["gain_hi"] = np.quantile(diff_all, [0.025, 0.975])
    d.loc[len(d)] = mean
    sfx = "" if args.source == TRAIN_SOURCE else f"_{args.source}"
    d.to_csv(RESULTS / f"repair_interchange_ext{sfx}.csv", index=False)
    print("FINAL TABLE")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
