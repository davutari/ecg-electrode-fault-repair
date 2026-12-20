"""Step 24: multi-label fault decoder for one or more faulty electrodes (multilabel.py).

The wide decoder of isolation_wide.py (same architecture, same inputs) with nine sigmoid outputs, one per electrode,
trained with binary cross-entropy on batches with several faulty electrodes. Fitted on PTB-XL folds 1-7 without a
signal quality note, 12 epochs, AdamW with a one-cycle schedule, batch 128, as the wide decoder.

Batches: 30% of the records stay clean; the others get 1, 2 or 3 distinct faulty electrodes (equal shares), each with
its own unit-RMS noise (slow or white synthetic noise, or the first halves of the recorded NSTDB em / ma noise; 20%
transients, half of them spikes, as in faults.py) at its own SNR, uniform on -12 to 18 dB. Weak independent noise on
all electrodes (20-35 dB) in half of the records, as in faults.py. The threshold on the nine outputs is set on fold 8
by tune_multilabel.py. Writes results/experiments/isolation_multilabel[_s<seed>].pt (--out: another folder).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from faults import add, transient, unit_noise
from isolation_cnn import Decoder
from isolation_learned import fit_whitening
from isolation_linear import covariance, load, noise
from isolation_real_noise import noise_bank
from residual import DB, NOTES


def multi_batch(y, rng, banks, p_clean=0.3, max_f=3):
    """y: (n, 8, t) clean records. Returns a faulty copy and (n, 9) binary targets."""
    n, t = y.shape[0], y.shape[2]
    y = y.copy()
    rms = np.sqrt(np.mean(y ** 2, axis=(1, 2)))
    target = np.zeros((n, 9), dtype=np.float32)
    count = np.where(rng.random(n) < p_clean, 0, rng.integers(1, max_f + 1, n))
    order = np.argsort(rng.random((n, 9)), axis=1)              # distinct electrodes per record
    for c in range(max_f):
        idx = np.flatnonzero(count > c)
        if not len(idx):
            continue
        k = order[idx, c]
        mode = rng.random(len(idx))
        e = unit_noise(len(idx), t, rng, banks)
        tr = mode > 0.8
        if tr.any():
            e[tr] = transient(int(tr.sum()), t, rng, spikes=False)
        sp = mode > 0.9
        if sp.any():
            e[sp] = transient(int(sp.sum()), t, rng, spikes=True)
        y[idx] = add(y[idx], k, e, rng.uniform(-12, 18, len(idx)), rms[idx])
        target[idx, k] = 1
    weak = np.flatnonzero(rng.random(n) < 0.5)
    for k in range(9):
        if len(weak):
            y[weak] = add(y[weak], np.full(len(weak), k), noise("white", len(weak), t, rng),
                          rng.uniform(20, 35, len(weak)), rms[weak])
    return y.astype(np.float32), target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", default=str(RESULTS / "experiments"))
    args = ap.parse_args()
    out = Path(args.out)
    torch.set_num_threads(8)
    t0 = time.time()
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    noted = pd.read_csv(DB).set_index("ecg_id").loc[meta.record.astype(int).values][NOTES].notna().any(axis=1).values
    wf, dp, _ = fit_whitening(covariance(arr, np.flatnonzero(fold <= 7)))
    y_fit = load(np.flatnonzero((fold <= 7) & ~noted), arr)
    train_banks = [b[:, :b.shape[1] // 2] for b in (noise_bank("em"), noise_bank("ma"))]
    print(f"fit records {len(y_fit)}  {time.time() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        sfx = "" if seed == 0 else f"_s{seed}"
        path = out / f"isolation_multilabel{sfx}.pt"
        if path.exists():
            print(f"seed {seed}: {path.name} exists, skipped", flush=True)
            continue
        rng = np.random.default_rng([52, seed])
        torch.manual_seed(seed)
        model = Decoder(wf, dp, n_out=9)
        steps = args.epochs * int(np.ceil(len(y_fit) / 128))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        loss_fn = nn.BCEWithLogitsLoss()
        for epoch in range(args.epochs):
            model.train()
            order, total = rng.permutation(len(y_fit)), 0.0
            for i in range(0, len(order), 128):
                y, target = multi_batch(y_fit[np.sort(order[i:i + 128])], rng, train_banks)
                loss = loss_fn(model(torch.from_numpy(y)), torch.from_numpy(target))
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                total += loss.item() * len(y)
            print(f"seed {seed}  epoch {epoch + 1:2d}  loss {total / len(order):.4f}  {time.time() - t0:.0f} s",
                  flush=True)
        torch.save(model.state_dict(), path)
        print(f"seed {seed}: saved {path.name}", flush=True)


if __name__ == "__main__":
    main()
