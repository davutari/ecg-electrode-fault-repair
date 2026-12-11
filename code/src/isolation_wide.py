"""Step 16: decoder trained with the wide fault family of faults.py (11 classes), tested where the others failed.

Fitted on PTB-XL folds 1-7 without a signal quality note; threshold 5 % false alarms on fold 8 without a note.
Tests, nothing refitted:
  a) PhysioNet/CinC 2011 set A: AUC unacceptable against acceptable, alarm rates at the PTB-XL threshold;
  b) PTB-XL fold 9: false alarms on records without a note, alarm rate on annotated records;
  c) PTB-XL fold 9: recorded noise (second half of the em / ma records) on one electrode, -6 / 0 / 6 / 12 dB.
Writes results/isolation_wide[_raw].csv and results/experiments/isolation_wide[_raw].pt.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from cinc2011 import read_set
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from faults import make_batch
from isolation_cnn import Decoder, predict
from isolation_learned import A32, fit_whitening
from isolation_linear import load
from isolation_real_noise import noise_bank, segments
from residual import Residual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--raw_only", action="store_true")
    args = ap.parse_args()
    tag = "_raw" if args.raw_only else ""
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    t0 = time.time()

    res = Residual()
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    wf, dp, _ = fit_whitening(res.cov)
    y_fit = load(np.flatnonzero((fold <= 7) & ~res.noted), arr)
    y_thr = load(np.flatnonzero((fold == 8) & ~res.noted), arr)
    y_val = load(np.flatnonzero(fold == 9), arr)
    noted9 = res.noted[fold == 9]
    banks = [noise_bank("em"), noise_bank("ma")]
    train_banks = [b[:, :b.shape[1] // 2] for b in banks]
    test_banks = {"em": banks[0][:, banks[0].shape[1] // 2:], "ma": banks[1][:, banks[1].shape[1] // 2:]}

    model = Decoder(wf, dp, args.raw_only, n_out=11)
    sfx = "" if args.seed == 0 else f"_s{args.seed}"
    path = RESULTS / "experiments" / f"isolation_wide{tag}{sfx}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path))
    else:
        steps = args.epochs * int(np.ceil(len(y_fit) / 128))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(args.epochs):
            model.train()
            order, total = rng.permutation(len(y_fit)), 0.0
            for i in range(0, len(order), 128):
                y, target = make_batch(y_fit[np.sort(order[i:i + 128])], rng, train_banks)
                loss = loss_fn(model(torch.from_numpy(y)), torch.from_numpy(target))
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                total += loss.item() * len(y)
            print(f"epoch {epoch + 1:2d}  loss {total / len(order):.4f}  {time.time() - t0:.0f} s", flush=True)
        torch.save(model.state_dict(), path)

    def score(y):
        p = predict(model, y)
        return 1 - p[:, 0], p[:, 1:10].argmax(axis=1), p[:, 10]

    thr = np.quantile(score(y_thr)[0], 0.95)
    rows = []
    info, y_c = read_set()
    lab = info.unacceptable.values
    s = score(y_c)[0]
    rows.append({"test": "CinC 2011: AUC unacceptable vs acceptable", "value": roc_auc_score(lab, s)})
    rows.append({"test": "CinC 2011: alarm, acceptable", "value": (s[lab == 0] > thr).mean()})
    rows.append({"test": "CinC 2011: alarm, unacceptable", "value": (s[lab == 1] > thr).mean()})
    thr_dev = np.quantile(s[lab == 0], 0.95)
    rows.append({"test": "CinC 2011: alarm, unacceptable, threshold at 5 % of its acceptable records", "value": (s[lab == 1] > thr_dev).mean()})
    s9 = score(y_val)[0]
    rows.append({"test": "PTB-XL fold 9: alarm, no note", "value": (s9[~noted9] > thr).mean()})
    rows.append({"test": "PTB-XL fold 9: alarm, any note", "value": (s9[noted9] > thr).mean()})
    n, t = len(y_val), y_val.shape[2]
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    for ki, kind in enumerate(("em", "ma")):
        for snr in (-6, 0, 6, 12):
            r2 = np.random.default_rng([31, ki, snr + 6])
            k = r2.integers(0, 9, n)
            e = segments(test_banks[kind], n, t, r2) * (scale * 10 ** (-snr / 20))[:, None]
            sc, top, _ = score((y_val + A32[:, k].T[:, :, None] * e[:, None, :]).astype(np.float32))
            rows.append({"test": f"injected {kind} {snr} dB: detected", "value": (sc > thr).mean()})
            rows.append({"test": f"injected {kind} {snr} dB: detected and named", "value": ((sc > thr) & (top == k)).mean()})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / f"isolation_wide{tag}{sfx}.csv", index=False)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
