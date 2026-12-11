"""Week 1, step 2: linear parity checks W from PTB-XL folds 1-8 and isolation of one faulty electrode on fold 9.

W: the p minor principal directions of the covariance of the 8 independent leads (clean training records).
Decoder: generalised likelihood ratio along the whitened signature of every electrode,
    GLR_k = mean_t (d_k^T C_S^(-1/2) W y_t)^2 ,   d_k = C_S^(-1/2) W a_k / ||.|| ,
detection if max_k GLR_k exceeds the 95th percentile of clean training records, isolation by argmax_k.

Options: --stat median (robust to the QRS, where the clean syndrome is large) and --norm (per-record amplitude).
Writes results/isolation_linear_<stat>[_norm].csv, ..._false_alarm_<stat>[_norm].csv, ..._W_<stat>[_norm].npz.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from config import INDEPENDENT, PROCESSED, RESULTS, TRAIN_SOURCE

NOISE_SOS = butter(2, [0.5, 40], btype="band", fs=100, output="sos")
ELECTRODES = ["RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6"]
# Rows: I, II, V1-V6. Columns: electrodes. I = LA - RA, II = LL - RA, Vi = vi - (RA + LA + LL) / 3.
A = np.zeros((8, 9), dtype=np.float64)
A[0, [0, 1]] = [-1, 1]
A[1, [0, 2]] = [-1, 1]
A[2:, :3] = -1 / 3
A[2:, 3:] = np.eye(6)


def load(idx, arr):
    return np.asarray(arr[np.sort(idx)][:, INDEPENDENT], dtype=np.float32)


def covariance(arr, idx, chunk=2000):
    c, n = np.zeros((8, 8)), 0
    for i in range(0, len(idx), chunk):
        y = load(idx[i:i + chunk], arr).astype(np.float64)
        y -= y.mean(axis=2, keepdims=True)
        c += np.einsum("nlt,nmt->lm", y, y)
        n += y.shape[0] * y.shape[2]
    return c / n


def decoder(cov, p):
    """Whitened parity matrix (p x 8) and unit signatures (9 x p)."""
    val, vec = np.linalg.eigh(cov)                       # ascending
    w = vec[:, :p].T / np.sqrt(val[:p])[:, None]
    d = (w @ A).T
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    return w.astype(np.float32), (d / norm).astype(np.float32), norm.ravel(), val


STAT, NORM = "mean", False          # set from the command line


def glr(y, w, d):
    y = y - y.mean(axis=2, keepdims=True)
    if NORM:                                             # relative to the record's own amplitude (median absolute value)
        y = y / (np.median(np.abs(y), axis=(1, 2), keepdims=True) + 1e-6)
    s = np.einsum("pl,nlt->npt", w, y)
    g = np.einsum("kp,npt->nkt", d, s) ** 2
    return np.median(g, axis=2) if STAT == "median" else np.mean(g, axis=2)      # (n, 9)


def noise(kind, n, t, rng):
    if kind == "white":
        e = rng.standard_normal((n, t))
    else:                                                # slow, electrode-motion like: 10-sample moving average
        e = rng.standard_normal((n, t + 9))
        e = np.stack([np.convolve(v, np.ones(10) / 10, mode="valid") for v in e])
    # Same 0.5-40 Hz band-pass as the stored signals. Without it the noise has energy below 0.5 Hz and above 40 Hz,
    # where the clean records have none, and a learned decoder can find the fault from that alone.
    e = sosfiltfilt(NOISE_SOS, e, axis=1)
    return (e / np.sqrt(np.mean(e ** 2, axis=1, keepdims=True))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alarm", type=float, default=0.05, help="false-alarm rate fixed on clean training records")
    ap.add_argument("--stat", choices=["mean", "median"], default="mean", help="aggregation of the squared projection over time")
    ap.add_argument("--norm", action="store_true", help="divide each record by its median absolute amplitude")
    args = ap.parse_args()
    global STAT, NORM
    STAT, NORM = args.stat, args.norm
    tag = f"_{STAT}" + ("_norm" if NORM else "")
    rng = np.random.default_rng(args.seed)

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    train = np.flatnonzero(meta.strat_fold.values <= 8)
    val = np.flatnonzero(meta.strat_fold.values == 9)

    cov = covariance(arr, train)
    y_thr = load(rng.choice(train, 4000, replace=False), arr)
    y_val = load(val, arr)
    labels = meta.iloc[np.sort(val)][classes].values
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))     # RMS of the record over the 8 leads

    rows, alarm_rows, store = [], [], {"A": A, "cov": cov}
    for p in (3, 4, 5):
        w, d, gain, val_eig = decoder(cov, p)
        store[f"W{p}"], store[f"D{p}"] = w, d
        thr = np.quantile(glr(y_thr, w, d).max(axis=1), 1 - args.alarm)
        clean = glr(y_val, w, d).max(axis=1) > thr
        alarm_rows.append({"p": p, "class": "all", "n": len(clean), "false_alarm": clean.mean()})
        for j, c in enumerate(classes):
            m = labels[:, j] == 1
            if m.sum() >= 30:
                alarm_rows.append({"p": p, "class": c, "n": int(m.sum()), "false_alarm": clean[m].mean()})
        for kind in ("slow", "white"):
            for snr in (0, 6, 12):
                e = noise(kind, len(y_val), y_val.shape[2], rng) * (scale * 10 ** (-snr / 20))[:, None]
                for k, name in enumerate(ELECTRODES):
                    g = glr(y_val + A[:, k].astype(np.float32)[None, :, None] * e[:, None, :], w, d)
                    det, hit = g.max(axis=1) > thr, g.argmax(axis=1) == k
                    rows.append({"p": p, "noise": kind, "snr_db": snr, "electrode": name,
                                 "detected": det.mean(), "isolated": hit.mean(), "detected_and_isolated": (det & hit).mean()})
        if p == 5:
            print("signature gain ||C_S^(-1/2) W a_k|| (p = 5):", dict(zip(ELECTRODES, np.round(gain, 1))))
            print("largest |cosine| between signatures (p = 5):")
            print(pd.DataFrame(np.abs(d @ d.T), index=ELECTRODES, columns=ELECTRODES).round(2).to_string())
            print("eigenvalue share of the covariance, ascending:", np.round(val_eig / val_eig.sum(), 4))

    df, fa = pd.DataFrame(rows), pd.DataFrame(alarm_rows)
    df.to_csv(RESULTS / f"isolation_linear{tag}.csv", index=False)
    fa.to_csv(RESULTS / f"isolation_linear_false_alarm{tag}.csv", index=False)
    np.savez(RESULTS / f"isolation_linear_W{tag}.npz", **store)

    fmt = lambda v: f"{v:.3f}"
    print("\nmean over 9 electrodes")
    print(df.groupby(["p", "noise", "snr_db"])[["detected", "isolated", "detected_and_isolated"]].mean().to_string(float_format=fmt))
    print("\nper electrode, p = 5, slow noise: detected and isolated")
    print(df[(df.p == 5) & (df.noise == "slow")].pivot(index="electrode", columns="snr_db", values="detected_and_isolated")
          .reindex(ELECTRODES).to_string(float_format=fmt))
    print("\nfalse alarms on clean fold 9")
    print(fa.pivot(index="class", columns="p", values="false_alarm").assign(n=fa[fa.p == 5].set_index("class").n)
          .sort_values(5, ascending=False).to_string(float_format=fmt))


if __name__ == "__main__":
    main()
