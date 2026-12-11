"""Week 1, step 8: class-conditional (Mondrian) thresholds for the interchange decoder.

With one global threshold the false alarms on clean records are 17-22 % for AF, LBBB and RBBB against 5 % for
sinus rhythm. Here the threshold is the split-conformal quantile of the clean score within a group of fold 8.
Groups come from the reference labels (priority LBBB, RBBB, AF, other), so this is an upper bound: in use the
group would come from the classifier. No decoder is refitted (weights of isolation_swap.py).
Writes results/isolation_mondrian.csv.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import fit_whitening
from isolation_linear import covariance, load
from isolation_swap import NAMES, PAIRS, swap_matrices

GROUPS = ["LBBB", "RBBB", "AF", "other"]


def group_of(meta):
    g = np.full(len(meta), "other", dtype=object)
    for name in reversed(GROUPS[:-1]):                       # the first of the list wins
        g[meta[name].values == 1] = name
    return g


def conformal_quantile(scores, alarm):
    n = len(scores)
    return np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alarm)) / n), method="higher")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alarm", type=float, default=0.05)
    args = ap.parse_args()
    torch.set_num_threads(4)

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    wf, dp, _ = fit_whitening(covariance(arr, fit))
    y_thr, y_val = load(thr_idx, arr), load(val, arr)
    g_thr, g_val = group_of(meta.iloc[np.sort(thr_idx)]), group_of(meta.iloc[np.sort(val)])
    m = swap_matrices()

    rows = []
    for method, tag in (("cnn", ""), ("cnn_raw", "_raw")):
        model = Decoder(wf, dp, raw_only=bool(tag))
        model.load_state_dict(torch.load(RESULTS / "experiments" / f"isolation_swap{tag}.pt"))
        s_thr, s_val = 1 - predict(model, y_thr)[:, 0], 1 - predict(model, y_val)[:, 0]
        thr_global = np.quantile(s_thr, 1 - args.alarm)
        thr_group = {g: conformal_quantile(s_thr[g_thr == g], args.alarm) for g in GROUPS}
        thr_val = np.array([thr_group[g] for g in g_val])
        hit_g = {g: {"global": [], "mondrian": []} for g in GROUPS + ["all"]}
        for c in range(len(PAIRS)):
            prob = predict(model, np.einsum("lm,nmt->nlt", m[c], y_val).astype(np.float32))
            s, hit = 1 - prob[:, 0], prob[:, 1:len(PAIRS) + 1].argmax(axis=1) == c
            for g in GROUPS + ["all"]:
                sel = np.ones(len(s), bool) if g == "all" else g_val == g
                hit_g[g]["global"].append(((s > thr_global) & hit)[sel].mean())
                hit_g[g]["mondrian"].append(((s > thr_val) & hit)[sel].mean())
        for g in GROUPS + ["all"]:
            sel = np.ones(len(s_val), bool) if g == "all" else g_val == g
            rows.append({"method": method, "group": g, "n_fold8": int((g_thr == g).sum()) if g != "all" else len(g_thr),
                         "n_fold9": int(sel.sum()),
                         "false_alarm_global": (s_val > thr_global)[sel].mean(),
                         "false_alarm_mondrian": (s_val > thr_val)[sel].mean(),
                         "hit_global": np.mean(hit_g[g]["global"]), "hit_mondrian": np.mean(hit_g[g]["mondrian"])})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "isolation_mondrian.csv", index=False)
    print("hit = detected and isolated, mean over", len(NAMES), "interchanges")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
