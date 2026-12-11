"""Week 1, step 7: is the gain of the syndrome input on unseen muscle noise stable over training seeds?

For every seed the two decoders of isolation_cnn.py (syndrome input, 8 raw leads) are trained with synthetic noise
and tested on recorded noise of the MIT-BIH Noise Stress Test Database (em, ma) at 0 / 6 / 12 dB.
The test faults are identical for all models and seeds (their random generator depends only on the condition),
so the differences come from training alone. Seed 0 uses the weights saved by isolation_cnn.py when they exist.
Thresholds: 5 % false alarms on clean fold 8. Evaluation: fold 9.
Writes results/isolation_seeds.csv (one row per seed, model, noise, SNR, electrode) after every seed.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict, train
from isolation_learned import A32, fit_whitening
from isolation_linear import ELECTRODES, covariance, load
from isolation_real_noise import noise_bank, segments

OUT = RESULTS / "isolation_seeds.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--alarm", type=float, default=0.05)
    args = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    wf, dp, _ = fit_whitening(covariance(arr, fit))
    y_fit, y_thr, y_val = load(fit, arr), load(thr_idx, arr), load(val, arr)
    banks = {kind: noise_bank(kind) for kind in ("em", "ma")}
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    n, t = len(y_val), y_val.shape[2]

    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    for seed in args.seeds:
        if len(done) and seed in set(done.seed):
            continue
        models = {}
        for name, raw in (("cnn", False), ("cnn_raw", True)):
            tag = "_raw" if raw else ""
            path = RESULTS / "experiments" / (f"isolation_cnn{tag}.pt" if seed == 0 else f"isolation_cnn{tag}_s{seed}.pt")
            model = Decoder(wf, dp, raw)
            if path.exists():
                model.load_state_dict(torch.load(path))
            else:
                torch.manual_seed(seed)
                train(model, y_fit, args.epochs, np.random.default_rng(seed), t0, verbose=False)
                torch.save(model.state_dict(), path)
            thr = np.quantile(1 - predict(model, y_thr)[:, 0], 1 - args.alarm)
            fa = (1 - predict(model, y_val)[:, 0] > thr).mean()
            models[name] = (model, thr, fa)
            print(f"seed {seed} {name} ready, false alarms {fa:.3f}, {time.time() - t0:.0f} s", flush=True)
        for ki, kind in enumerate(("em", "ma")):
            for snr in (0, 6, 12):
                for k, electrode in enumerate(ELECTRODES):
                    rng = np.random.default_rng([ki, snr, k])            # same test faults for every model
                    e = segments(banks[kind], n, t, rng) * (scale * 10 ** (-snr / 20))[:, None]
                    yf = (y_val + A32[:, k][None, :, None] * e[:, None, :]).astype(np.float32)
                    for name, (model, thr, fa) in models.items():
                        p = predict(model, yf)
                        det, hit = 1 - p[:, 0] > thr, p[:, 1:].argmax(axis=1) == k
                        rows.append({"seed": seed, "method": name, "noise": kind, "snr_db": snr, "electrode": electrode,
                                     "false_alarm": fa, "detected": det.mean(), "isolated": hit.mean(),
                                     "detected_and_isolated": (det & hit).mean()})
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"seed {seed} evaluated, {time.time() - t0:.0f} s", flush=True)

    d = pd.DataFrame(rows)
    per_seed = d.groupby(["noise", "snr_db", "method", "seed"])["detected_and_isolated"].mean().unstack("method")
    per_seed["gain"] = per_seed["cnn"] - per_seed["cnn_raw"]
    fmt = lambda v: f"{v:.3f}"
    print("\ndetected and isolated, mean over 9 electrodes, per seed")
    print(per_seed.to_string(float_format=fmt))
    print("\nmean and standard deviation over seeds")
    print(per_seed.groupby(["noise", "snr_db"]).agg(["mean", "std", "min", "max"]).to_string(float_format=fmt))


if __name__ == "__main__":
    main()
