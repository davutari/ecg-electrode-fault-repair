"""The network of the study trained with electrodes removed at random: half of the training recordings of folds 1 to 7 are replaced by one of the 45 views of geometry.py, one electrode or two at equal odds. Everything else
as in code/src/classifier_headroom.py: 15 epochs, batches of 128, AdamW, one cycle. A common way to make a classifier robust; it serves as a comparator without a level and as another classifier under the certificate.
Usage: removal.py --seed 0 [--threads 8]       writes results/experiments/classifier_removal.pt
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from geometry import VIEWS, view_matrix
from models import LABELS, RESULTS, build, suffix
from study import COV

from classifier_headroom import PROCESSED, TRAIN_SOURCE, load, macro_auc, predict  # noqa: E402, found through models.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="number of training recordings, for a trial")
    a = ap.parse_args()
    path = RESULTS / "experiments" / f"classifier_removal{suffix(a.seed)}.pt"
    assert a.limit or not path.exists(), path
    rng, t0 = np.random.default_rng(a.seed), time.time()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    meta, arr = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet"), np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes, fold = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1]), meta.strat_fold.values
    fit = np.flatnonzero(fold <= 7)[: a.limit or None]
    y_fit, l_fit = load(fit, arr), meta.iloc[fit][classes].values.astype(np.float32)
    assert len(classes) == LABELS
    cov = np.load(COV)
    m = np.stack([view_matrix(v, cov) for v in VIEWS]).astype(np.float32)
    model, steps = build("cnn", LABELS), a.epochs * int(np.ceil(len(y_fit) / 128))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched, loss_fn = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps), torch.nn.BCEWithLogitsLoss()
    for epoch in range(a.epochs):
        model.train()
        order, total = rng.permutation(len(y_fit)), 0.0
        for i in range(0, len(order), 128):
            b = np.sort(order[i:i + 128])
            y, u = y_fit[b], rng.random(len(b))
            out = np.flatnonzero(u < 0.5)
            v = np.where(u[out] < 0.25, rng.integers(0, 9, len(out)), rng.integers(9, len(VIEWS), len(out)))
            y = y - y.mean(axis=2, keepdims=True)
            y[out] = np.einsum("nlm,nmt->nlt", m[v], y[out])
            loss = loss_fn(model(torch.from_numpy(y.astype(np.float32))), torch.from_numpy(l_fit[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        print(f"epoch {epoch + 1:2d}  loss {total / len(order):.4f}  {time.time() - t0:.0f} s", flush=True)
    if not a.limit:
        torch.save(model.state_dict(), path)
        val = np.flatnonzero(fold == 9)
        y, lab = load(val, arr), meta.iloc[val][classes].values.astype(int)
        y -= y.mean(axis=2, keepdims=True)
        auc = [macro_auc(lab, predict(model, np.einsum("lm,nmt->nlt", q, y).astype(np.float32)))[0] for q in m]
        print(f"macro AUC on fold 9: complete {macro_auc(lab, predict(model, y))[0]:.4f}, one electrode removed {np.mean(auc[:9]):.4f}, two removed {np.mean(auc[9:]):.4f}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
