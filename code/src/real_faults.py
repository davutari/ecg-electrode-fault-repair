"""Step 13: records with a real fault, from the signal quality notes of PTB-XL (no fault is injected).

ptbxl_database.csv has free-text columns baseline_drift, static_noise, burst_noise and electrodes_problems that
name the affected leads. A note that names exactly one chest lead (V1..V6) is read as a fault of that electrode.
Nothing is refitted: noise decoder of isolation_cnn.py (trained with synthetic noise; annotated records of folds
1-7 were in its training set as "no fault"), threshold 5 % on fold 8, wide augmentation classifier, 3 seeds.

1. Alarm rate of the decoder for records without any note and for every kind of note.
2. Does the named electrode agree with the note (single chest lead)? Chance is 1/9.
3. Macro AUC of the augmented classifier with and without soft repair on the annotated records of fold 9.
Fold 9 is the held-out set; "all folds" is given for the first two questions because the notes are rare.
Writes results/real_faults_alarm.csv, results/real_faults_isolation.csv, results/real_faults_auc.csv.
"""
import argparse
import re

import numpy as np
import pandas as pd
import torch

from classifier_headroom import Classifier, predict as classify
from config import PROCESSED, PTBXL_DIR, RESULTS, ROOT, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, fit_whitening
from isolation_linear import A, ELECTRODES, covariance, load
from repair_noise import repair_matrices
from repair_noise_seeds import macro_auc

DB = PTBXL_DIR / "ptbxl_database.csv"
NOTES = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
SEEDS = (0, 1, 2)


def single_chest(text):
    """Index of the electrode (3..8 for V1..V6) when the note names exactly one chest lead and nothing else."""
    if not isinstance(text, str):
        return -1
    t = re.sub(r"[\s,?]", "", text.upper())
    return ELECTRODES.index(t) if re.fullmatch(r"V[1-6]", t) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", default="", help="tag of the decoder weights, e.g. _real (trained with recorded noise)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()
    seeds = args.seeds
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    db = pd.read_csv(DB).set_index("ecg_id").loc[meta.record.astype(int).values]
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8)
    cov = covariance(arr, fit)
    wf, dp, _ = fit_whitening(cov)
    r = repair_matrices(cov)
    u = (A / (A ** 2).sum(axis=0)).T.astype(np.float32)
    v = np.array([u[k] @ (np.eye(8) - r[k]) @ cov @ (np.eye(8) - r[k]).T @ u[k] for k in range(9)])
    y_all = load(np.arange(len(meta)), arr)

    noted = {c: db[c].notna().values for c in NOTES}
    any_note = np.any(list(noted.values()), axis=0)
    chest = np.max([db[c].map(single_chest).values for c in NOTES], axis=0)     # -1 or electrode index
    n_notes = np.sum([db[c].map(single_chest).values >= 0 for c in NOTES], axis=0)
    chest[n_notes > 1] = -1

    alarm, top, soft = [], [], []
    exp = RESULTS / "experiments"
    for s in seeds:
        sfx = "" if s == 0 else f"_s{s}"
        dec = Decoder(wf, dp)
        dec.load_state_dict(torch.load(exp / f"isolation_cnn{args.decoder}{sfx}.pt"))
        p = predict(dec, y_all)
        thr_sel = thr_idx[~any_note[thr_idx]] if "clean" in args.decoder else thr_idx
        thr = np.quantile(1 - p[thr_sel, 0], 0.95)
        alarm.append(1 - p[:, 0] > thr)
        top.append(p[:, 1:].argmax(axis=1))
        k = np.where(alarm[-1], top[-1], -1)
        y = y_all[fold == 9].copy()
        k9 = k[fold == 9]
        mean = y.mean(axis=2, keepdims=True)
        for j in range(9):
            if (k9 == j).any():
                yc = (y - mean)[k9 == j]
                e = np.einsum("l,nlt->nt", u[j], yc - np.einsum("lm,nmt->nlt", r[j], yc))
                s2 = np.maximum(e.var(axis=1) - v[j], 0)
                y[k9 == j] = yc - A32[:, j][None, :, None] * (s2 / (s2 + v[j]))[:, None, None] * e[:, None, :] + mean[k9 == j]
        clf = Classifier(len(classes))
        clf.load_state_dict(torch.load(exp / f"classifier_augwide{sfx}.pt"))
        soft.append((classify(clf, y_all[fold == 9]), classify(clf, y.astype(np.float32))))
        print("seed", s, "done", flush=True)
    alarm, top = np.array(alarm), np.array(top)

    rows = []
    for scope, sel in (("fold 9", fold == 9), ("all folds", np.ones(len(fold), bool))):
        groups = [("no note", ~any_note)] + [(c, noted[c]) for c in NOTES] + [("one chest lead named", chest >= 0)]
        for name, g in groups:
            m = sel & g
            rows.append({"scope": scope, "group": name, "n": int(m.sum()), "alarm_rate": alarm[:, m].mean(),
                         "alarm_rate_sd": alarm[:, m].mean(axis=1).std(ddof=1) if len(seeds) > 1 else np.nan})
    a = pd.DataFrame(rows)
    a.to_csv(RESULTS / f"real_faults_alarm{args.decoder}.csv", index=False)
    fmt = lambda x: f"{x:.3f}"
    print(a.to_string(index=False, float_format=fmt))

    rows = []
    for scope, sel in (("fold 9", fold == 9), ("all folds", np.ones(len(fold), bool))):
        m = sel & (chest >= 0)
        hit = top[:, m] == chest[m][None, :]
        al = alarm[:, m]
        rows.append({"scope": scope, "electrode": "all", "n": int(m.sum()), "alarm_rate": al.mean(),
                     "top1_agrees": hit.mean(), "top1_agrees_given_alarm": (hit & al).sum() / max(al.sum(), 1)})
        for j in range(3, 9):
            mj = m & (chest == j)
            if mj.sum() >= 5:
                hj, aj = top[:, mj] == j, alarm[:, mj]
                rows.append({"scope": scope, "electrode": ELECTRODES[j], "n": int(mj.sum()), "alarm_rate": aj.mean(),
                             "top1_agrees": hj.mean(), "top1_agrees_given_alarm": (hj & aj).sum() / max(aj.sum(), 1)})
    i = pd.DataFrame(rows)
    i.to_csv(RESULTS / f"real_faults_isolation{args.decoder}.csv", index=False)
    print(i.to_string(index=False, float_format=fmt))

    labels9 = meta[classes].values.astype(int)[fold == 9]
    boot_rng = np.random.default_rng(0)
    rows = []
    for name, g in (("all of fold 9", np.ones(len(fold), bool)), ("no note", ~any_note), ("any note", any_note),
                    ("baseline_drift", noted["baseline_drift"]), ("static_noise", noted["static_noise"]),
                    ("one chest lead named", chest >= 0)):
        m = g[fold == 9]
        keep = labels9[m].sum(axis=0) >= 10
        lab = labels9[m][:, keep]
        base = [macro_auc(lab, pa[m][:, keep]) for pa, _ in soft]
        rep = [macro_auc(lab, pr[m][:, keep]) for _, pr in soft]
        diff = []
        for _ in range(1000):
            b = boot_rng.integers(0, m.sum(), m.sum())
            diff.append(np.mean([macro_auc(lab[b], pr[m][:, keep][b]) - macro_auc(lab[b], pa[m][:, keep][b]) for pa, pr in soft]))
        rows.append({"records": name, "n": int(m.sum()), "labels": int(keep.sum()),
                     "repaired_share": np.mean([al[fold == 9][m].mean() for al in alarm]),
                     "augmented": np.mean(base), "repair+augmented": np.mean(rep), "gain": np.mean(rep) - np.mean(base),
                     "gain_lo": np.quantile(diff, 0.025), "gain_hi": np.quantile(diff, 0.975)})
    c = pd.DataFrame(rows)
    c.to_csv(RESULTS / f"real_faults_auc{args.decoder}.csv", index=False)
    print(c.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
