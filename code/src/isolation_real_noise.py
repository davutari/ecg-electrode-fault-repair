"""Week 1, step 6: recorded noise that the decoders have not seen.

The decoders of isolation_learned.py and isolation_cnn.py were trained with synthetic Gaussian noise. Here the
fault potential of one electrode is a 10 s segment of the MIT-BIH Noise Stress Test Database: electrode motion
(em) or muscle artefact (ma), resampled to 100 Hz and band-passed to 0.5-40 Hz like the signals.
No decoder is refitted. Thresholds: 5 % false alarms on clean fold 8. Evaluation: fold 9, 0 / 6 / 12 dB.
Writes results/isolation_real_noise.csv.
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import resample_poly, sosfiltfilt

from config import PROCESSED, RESULTS, ROOT, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, features, fit_whitening, matrix
from isolation_linear import ELECTRODES, NOISE_SOS, covariance, load

NSTDB = ROOT / "data" / "raw" / "nstdb" / "mit-bih-noise-stress-test-database-1.0.0"


def noise_bank(name):
    sig = wfdb.rdrecord(str(NSTDB / name)).p_signal.T            # (2, samples) at 360 Hz
    sig = resample_poly(sig, 5, 18, axis=1)                     # 100 Hz
    return sosfiltfilt(NOISE_SOS, sig, axis=1).astype(np.float32)


def segments(bank, n, t, rng):
    """n windows of t samples with unit RMS; windows with very little noise are not used."""
    out = np.empty((n, t), dtype=np.float32)
    floor = 0.2 * np.sqrt(np.mean(bank ** 2))
    i = 0
    while i < n:
        c, s = rng.integers(0, bank.shape[0]), rng.integers(0, bank.shape[1] - t)
        w = bank[c, s:s + t] - bank[c, s:s + t].mean()
        r = np.sqrt(np.mean(w ** 2))
        if r > floor:
            out[i] = w / r
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alarm", type=float, default=0.05)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(8)

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    wf, dp, df = fit_whitening(covariance(arr, fit))
    y_thr, y_val = load(thr_idx, arr), load(val, arr)

    booster = lgb.Booster(model_file=str(RESULTS / "experiments" / "isolation_lgbm.txt"))
    cnn, cnn_raw = Decoder(wf, dp), Decoder(wf, dp, raw_only=True)
    cnn.load_state_dict(torch.load(RESULTS / "experiments" / "isolation_cnn.pt"))
    cnn_raw.load_state_dict(torch.load(RESULTS / "experiments" / "isolation_cnn_raw.pt"))

    def scores(y):
        f = features(y, wf, dp, df)
        prob = booster.predict(matrix(f))
        out = {"glr_median": (f["q50"].max(axis=1), f["q50"].argmax(axis=1)),
               "cfar": (f["ratio"].max(axis=1), f["ratio"].argmax(axis=1)),
               "lgbm": (1 - prob[:, 0], prob[:, 1:].argmax(axis=1))}
        for name, model in (("cnn", cnn), ("cnn_raw", cnn_raw)):
            p = predict(model, y.astype(np.float32))
            out[name] = (1 - p[:, 0], p[:, 1:].argmax(axis=1))
        return out

    thr = {m: np.quantile(v[0], 1 - args.alarm) for m, v in scores(y_thr).items()}
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    rows, n = [], len(y_val)
    for kind in ("em", "ma"):
        bank = noise_bank(kind)
        for snr in (0, 6, 12):
            for k, name in enumerate(ELECTRODES):
                e = segments(bank, n, y_val.shape[2], rng) * (scale * 10 ** (-snr / 20))[:, None]
                yf = y_val + A32[:, k][None, :, None] * e[:, None, :]
                for m, (stat, arg) in scores(yf).items():
                    det, hit = stat > thr[m], arg == k
                    rows.append({"method": m, "noise": kind, "snr_db": snr, "electrode": name, "detected": det.mean(),
                                 "isolated": hit.mean(), "detected_and_isolated": (det & hit).mean()})
        print(kind, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "isolation_real_noise.csv", index=False)
    fmt = lambda v: f"{v:.3f}"
    print("detected and isolated, mean over 9 electrodes")
    print(d.groupby(["noise", "method", "snr_db"])["detected_and_isolated"].mean().unstack().to_string(float_format=fmt))
    print("\ndetected (any electrode), mean over 9 electrodes")
    print(d.groupby(["noise", "method", "snr_db"])["detected"].mean().unstack().to_string(float_format=fmt))
    print("\nper electrode, em, 6 dB: detected and isolated")
    print(d[(d.noise == "em") & (d.snr_db == 6)].pivot(index="electrode", columns="method", values="detected_and_isolated")
          .reindex(ELECTRODES).to_string(float_format=fmt))


if __name__ == "__main__":
    main()
