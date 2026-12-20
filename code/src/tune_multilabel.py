"""Step 25: threshold of the multi-label decoder on PTB-XL fold 8 (multilabel.py).

Faulty copies: every fold 8 record twice, with 1, 2 or 3 faulty electrodes (uniform), recorded electrode motion or
muscle artefact from the first halves of the NSTDB records (uniform), an SNR of the record uniform on -6 to 12 dB and
its own segment for every faulty electrode (generator 8008). For each seed, theta on 0.01, 0.02, ..., 0.99 maximises
the share of faulty copies whose set is named exactly, subject to at most 5% non-empty sets on the clean fold 8
records; ties go to the largest theta. Writes results/multilabel_thresholds.csv.
"""
import time

import numpy as np
import pandas as pd
import torch

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder
from isolation_learned import A32, fit_whitening
from isolation_linear import covariance, load
from isolation_real_noise import noise_bank, segments
from multilabel import predict_sigmoid, select

EXP = RESULTS / "experiments"
SEEDS = (0, 1, 2)
THETA_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def faulty_copies(y8, banks, rng, copies=2):
    """Each fold 8 record copies times: f uniform on 1-3, noise type uniform, record SNR uniform on -6..12 dB."""
    n, t = len(y8), y8.shape[2]
    scale = np.sqrt(np.mean(y8 ** 2, axis=(1, 2)))
    ys, sets = [], []
    for _ in range(copies):
        f = rng.integers(1, 4, n)
        kind = rng.integers(0, 2, n)
        snr = rng.uniform(-6, 12, n)
        order = np.argsort(rng.random((n, 9)), axis=1)
        e = np.zeros((n, 3, t), np.float32)
        for j in range(3):
            for kd in (0, 1):
                idx = np.flatnonzero((f > j) & (kind == kd))
                if len(idx):
                    e[idx, j] = segments(banks[kd], len(idx), t, rng) * (scale[idx] * 10 ** (-snr[idx] / 20))[:, None]
        y = y8.copy()
        for j in range(3):
            y = y + A32[:, order[:, j]].T[:, :, None] * e[:, j][:, None, :]
        ys.append(y.astype(np.float32))
        sets += [tuple(int(k) for k in order[i, :f[i]]) for i in range(n)]
    return np.concatenate(ys), sets


def choose(exact, fa, limit=0.05):
    """Index of the grid value with the largest exact share among those with at most limit false sets (last on ties)."""
    ok = np.flatnonzero(fa <= limit)
    if not len(ok):
        return int(np.argmin(fa))
    return int(ok[exact[ok] >= exact[ok].max() - 1e-12][-1])


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    wf, dp, _ = fit_whitening(covariance(arr, np.flatnonzero(fold <= 7)))
    y8 = load(np.flatnonzero(fold == 8), arr)
    banks = [b[:, :b.shape[1] // 2] for b in (noise_bank("em"), noise_bank("ma"))]
    yc, sets = faulty_copies(y8, banks, np.random.default_rng(8008))
    true = np.zeros((len(sets), 9), bool)
    for i, s in enumerate(sets):
        true[i, list(s)] = True
    size = true.sum(axis=1)
    print(f"fold 8: {len(y8)} clean records, {len(yc)} faulty copies  {time.time() - t0:.0f} s", flush=True)
    rows = []
    for s in SEEDS:
        model = Decoder(wf, dp, n_out=9)
        model.load_state_dict(torch.load(EXP / f"isolation_multilabel{'' if s == 0 else f'_s{s}'}.pt"))
        p8, pc = predict_sigmoid(model, y8), predict_sigmoid(model, yc)
        exact = np.array([np.mean((select(pc, th) == true).all(axis=1)) for th in THETA_GRID])
        false = np.array([np.mean(select(p8, th).any(axis=1)) for th in THETA_GRID])
        i = choose(exact, false)
        hit = (select(pc, THETA_GRID[i]) == true).all(axis=1)
        rows.append({"seed": s, "theta": float(THETA_GRID[i]), "exact_faulty": float(exact[i]),
                     "nonempty_clean": float(false[i]), **{f"exact_f{k}": float(hit[size == k].mean()) for k in (1, 2, 3)}})
        print(rows[-1], f"{time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "multilabel_thresholds.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
