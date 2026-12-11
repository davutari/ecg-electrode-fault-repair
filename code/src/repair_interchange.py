"""Week 1, step 10: detect, repair, classify for electrode interchange (no model is refitted).

The interchange decoder (isolation_swap.py, syndrome input) names the pair; when its score is above the threshold
(5 % false alarms on clean fold 8) the same interchange matrix is applied again, which undoes it. The plain
classifier of classifier_headroom.py then reads the record. Macro AUC on fold 9: without repair, with repair,
and with the true pair known (upper bound). The clean row shows what the false alarms cost.
Writes results/repair_interchange.csv.
"""
import numpy as np
import pandas as pd
import torch

from classifier_headroom import Classifier, macro_auc, predict as classify
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import fit_whitening
from isolation_linear import covariance, load
from isolation_swap import NAMES, swap_matrices


def main():
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    wf, dp, _ = fit_whitening(covariance(arr, fit))
    y_thr, y_val = load(thr_idx, arr), load(val, arr)
    labels = meta.iloc[np.sort(val)][classes].values.astype(int)
    m = swap_matrices()

    decoder = Decoder(wf, dp)
    decoder.load_state_dict(torch.load(RESULTS / "experiments" / "isolation_swap.pt"))
    clf = Classifier(len(classes))
    clf.load_state_dict(torch.load(RESULTS / "experiments" / "classifier_plain.pt"))
    thr = np.quantile(1 - predict(decoder, y_thr)[:, 0], 0.95)

    def repair(y):
        p = predict(decoder, y)
        fix = np.where(1 - p[:, 0] > thr, p[:, 1:len(NAMES) + 1].argmax(axis=1), -1)
        out = y.copy()
        for c in range(len(NAMES)):
            out[fix == c] = np.einsum("lm,nmt->nlt", m[c], y[fix == c])
        return out, (fix >= 0).mean()

    clean_auc = macro_auc(labels, classify(clf, y_val))[0]
    rows = []
    for c, name in [(-1, "clean")] + list(enumerate(NAMES)):
        y = y_val if c < 0 else np.einsum("lm,nmt->nlt", m[c], y_val).astype(np.float32)
        yr, rate = repair(y)
        rows.append({"condition": name, "repaired_share": rate,
                     "auc_no_repair": macro_auc(labels, classify(clf, y))[0],
                     "auc_repair": macro_auc(labels, classify(clf, yr.astype(np.float32)))[0],
                     "auc_true_pair_known": clean_auc})
    d = pd.DataFrame(rows)
    d.loc[len(d)] = ["mean of 8 interchanges", d.repaired_share[1:].mean(), d.auc_no_repair[1:].mean(),
                     d.auc_repair[1:].mean(), clean_auc]
    d.to_csv(RESULTS / "repair_interchange.csv", index=False)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
