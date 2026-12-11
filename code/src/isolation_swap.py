"""Week 1, step 5: interchange of two electrodes. Every lead looks like a normal ECG; only the relation between
the leads is wrong, so this test needs the redundancy.

Fault: y = A P_ij A^+ y0 for 8 interchanges (RA-LA, RA-LL, LA-LL, V1-V2, ..., V5-V6). 9 classes with "none".
Decoders: CNN on whitened leads + signature projections, CNN on the 8 leads only (--raw_only).
Fitted on folds 1-7, threshold (5 % false alarms) on clean fold 8, evaluation on fold 9.
Writes results/isolation_swap[_raw][_bal].csv and results/isolation_swap_false_alarm[_raw][_bal].csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import fit_whitening
from isolation_linear import A, ELECTRODES, covariance, load

PAIRS = [(0, 1), (0, 2), (1, 2), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)]
NAMES = [f"{ELECTRODES[i]}-{ELECTRODES[j]}" for i, j in PAIRS]


def swap_matrices():
    pinv, out = np.linalg.pinv(A), []
    for i, j in PAIRS:
        p = np.eye(9)
        p[[i, j]] = p[[j, i]]
        out.append(A @ p @ pinv)
    return np.stack(out).astype(np.float32)                 # (8, 8, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--alarm", type=float, default=0.05)
    ap.add_argument("--raw_only", action="store_true")
    ap.add_argument("--balanced", action="store_true",
                    help="draw training records with probability 1/sqrt(group size); groups LBBB, RBBB, AF, other")
    args = ap.parse_args()
    tag = ("_raw" if args.raw_only else "") + ("_bal" if args.balanced else "")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    t0 = time.time()

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    wf, dp, _ = fit_whitening(covariance(arr, fit))
    y_fit, y_thr, y_val = load(fit, arr), load(thr_idx, arr), load(val, arr)
    m = swap_matrices()
    weights = None
    if args.balanced:
        from isolation_mondrian import group_of
        g = group_of(meta.iloc[np.sort(fit)])
        size = pd.Series(g).map(pd.Series(g).value_counts()).values
        weights = 1 / np.sqrt(size)
        weights /= weights.sum()

    model = Decoder(wf, dp, args.raw_only)
    steps = args.epochs * int(np.ceil(len(y_fit) / 128))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        order, total = rng.permutation(len(y_fit)), 0.0
        if weights is not None:
            order = rng.choice(len(y_fit), len(y_fit), p=weights)
        for i in range(0, len(order), 128):
            y = y_fit[order[i:i + 128]]
            n = len(y)
            c = rng.integers(0, len(PAIRS), n)
            faulty = rng.random(n) < 0.5
            y = np.where(faulty[:, None, None], np.einsum("nlm,nmt->nlt", m[c], y), y).astype(np.float32)
            loss = loss_fn(model(torch.from_numpy(y)), torch.from_numpy(np.where(faulty, c + 1, 0)))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * n
        print(f"epoch {epoch + 1:2d}  loss {total / len(order):.4f}  {time.time() - t0:.0f} s", flush=True)
    torch.save(model.state_dict(), RESULTS / "experiments" / f"isolation_swap{tag}.pt")

    thr = np.quantile(1 - predict(model, y_thr)[:, 0], 1 - args.alarm)
    fa = 1 - predict(model, y_val)[:, 0] > thr
    labels = meta.iloc[np.sort(val)][classes].values
    alarm_rows = [{"method": "cnn" + tag, "class": "all", "n": len(fa), "false_alarm": fa.mean()}]
    for j, c in enumerate(classes):
        sel = labels[:, j] == 1
        if sel.sum() >= 30:
            alarm_rows.append({"method": "cnn" + tag, "class": c, "n": int(sel.sum()), "false_alarm": fa[sel].mean()})
    rows = []
    for c, name in enumerate(NAMES):
        prob = predict(model, np.einsum("lm,nmt->nlt", m[c], y_val).astype(np.float32))
        det, hit = 1 - prob[:, 0] > thr, prob[:, 1:len(PAIRS) + 1].argmax(axis=1) == c
        rows.append({"method": "cnn" + tag, "interchange": name, "detected": det.mean(), "isolated": hit.mean(),
                     "detected_and_isolated": (det & hit).mean()})
    df_, fa_ = pd.DataFrame(rows), pd.DataFrame(alarm_rows)
    df_.to_csv(RESULTS / f"isolation_swap{tag}.csv", index=False)
    fa_.to_csv(RESULTS / f"isolation_swap_false_alarm{tag}.csv", index=False)
    fmt = lambda v: f"{v:.3f}"
    print(df_.to_string(index=False, float_format=fmt))
    print("mean", fmt(df_.detected_and_isolated.mean()))
    print(fa_.sort_values("false_alarm", ascending=False)[["class", "n", "false_alarm"]].to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
