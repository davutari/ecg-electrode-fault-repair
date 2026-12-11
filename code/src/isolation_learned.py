"""Week 1, step 3: better decoders for one faulty electrode, on the same test as isolation_linear.py.

Protocol: W and the decoders are fitted on PTB-XL folds 1-7, the detection threshold (5 % false alarms) on clean
records of fold 8, the evaluation is on fold 9 (every record, every electrode, 0 / 6 / 12 dB, slow and white noise).

Decoders
  glr_median : median over time of the squared projection on the electrode signature (reference, linear W).
  cfar       : same projection divided by the median energy of the rest of the parity space (self-normalised).
  lgbm       : gradient-boosted trees on syndrome features (quantiles, ratios, kurtosis of the projections),
               trained on injected faults; 10 classes (no fault + 9 electrodes).

Writes results/isolation_learned.csv and results/isolation_learned_false_alarm.csv.
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_linear import A, ELECTRODES, covariance, load, noise

P = 5
A32 = A.astype(np.float32)


def fit_whitening(cov):
    val, vec = np.linalg.eigh(cov)
    wf = (vec.T / np.sqrt(val)[:, None]).astype(np.float32)          # 8 x 8, rows ascending in variance
    def unit(m):
        d = (m @ A).T
        return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
    return wf, unit(wf[:P]), unit(wf)


def features(y, wf, dp, df):
    """y: (n, 8, T) -> dict of per-record statistics of the syndrome."""
    y = y - y.mean(axis=2, keepdims=True)
    sf = np.einsum("pl,nlt->npt", wf, y)                              # whitened leads, (n, 8, T)
    s = sf[:, :P]
    proj = np.einsum("kp,npt->nkt", dp, s)                            # (n, 9, T)
    g = proj ** 2
    tot = (s ** 2).sum(axis=1)                                        # (n, T)
    q25, q50, q75 = np.quantile(g, [0.25, 0.5, 0.75], axis=2)
    rest = np.median(tot[:, None, :] - g, axis=2) / (P - 1)
    kurt = (proj ** 4).mean(axis=2) / (g.mean(axis=2) ** 2 + 1e-12)
    lag1 = (proj[:, :, 1:] * proj[:, :, :-1]).mean(axis=2) / (g.mean(axis=2) + 1e-12)
    gf = np.einsum("kp,npt->nkt", df, sf) ** 2
    out = {"q25": q25, "q50": q50, "q75": q75, "mean": g.mean(axis=2), "ratio": q50 / (rest + 1e-9),
           "kurt": kurt, "lag1": lag1, "full_q50": np.median(gf, axis=2),
           "tot": np.stack([np.median(tot, axis=1), tot.mean(axis=1),
                            np.median((sf ** 2).sum(axis=1), axis=1), np.sqrt((y ** 2).mean(axis=(1, 2)))], axis=1)}
    return out


def matrix(f):
    x = np.concatenate([np.log(f[k] + 1e-9) if k not in ("lag1",) else f[k] for k in f], axis=1)
    return x.astype(np.float32)


def inject(y, electrode, snr, kind, rng):
    """Add a fault to every record. electrode, snr: arrays of length n."""
    scale = np.sqrt(np.mean(y ** 2, axis=(1, 2))) * 10 ** (-snr / 20)
    e = np.empty((len(y), y.shape[2]), dtype=np.float32)
    for kd in ("slow", "white"):
        m = kind == kd
        if m.any():
            e[m] = noise(kd, int(m.sum()), y.shape[2], rng)
    return y + A32[:, electrode].T[:, :, None] * (e * scale[:, None])[:, None, :]


def chunks(idx, size=1500):
    for i in range(0, len(idx), size):
        yield idx[i:i + size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alarm", type=float, default=0.05)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)

    wf, dp, df = fit_whitening(covariance(arr, fit))

    # ---- training table for the tree decoder: every fitting record once clean and once with a random fault
    xs, ys = [], []
    for c in chunks(fit):
        y = load(c, arr)
        xs.append(matrix(features(y, wf, dp, df))); ys.append(np.zeros(len(y), dtype=int))
        k = rng.integers(0, 9, len(y))
        yf = inject(y, k, rng.uniform(0, 18, len(y)), rng.choice(["slow", "white"], len(y)), rng)
        xs.append(matrix(features(yf, wf, dp, df))); ys.append(k + 1)
    xtr, ytr = np.concatenate(xs), np.concatenate(ys)
    print(f"training table {xtr.shape}, {time.time() - t0:.0f} s")
    model = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, verbose=-1, random_state=args.seed, n_jobs=8)
    model.fit(xtr, ytr)

    def scores(y):
        f = features(y, wf, dp, df)
        prob = model.predict_proba(matrix(f))
        return {"glr_median": (f["q50"].max(axis=1), f["q50"].argmax(axis=1)),
                "cfar": (f["ratio"].max(axis=1), f["ratio"].argmax(axis=1)),
                "lgbm": (1 - prob[:, 0], prob[:, 1:].argmax(axis=1))}

    y_thr = load(thr_idx, arr)
    thr = {m: np.quantile(v[0], 1 - args.alarm) for m, v in scores(y_thr).items()}

    y_val = load(val, arr)
    labels = meta.iloc[np.sort(val)][classes].values
    clean = scores(y_val)
    alarm_rows = []
    for m, (stat, _) in clean.items():
        fa = stat > thr[m]
        alarm_rows.append({"method": m, "class": "all", "n": len(fa), "false_alarm": fa.mean()})
        for j, c in enumerate(classes):
            sel = labels[:, j] == 1
            if sel.sum() >= 30:
                alarm_rows.append({"method": m, "class": c, "n": int(sel.sum()), "false_alarm": fa[sel].mean()})

    rows = []
    n = len(y_val)
    for kind in ("slow", "white"):
        for snr in (0, 6, 12):
            for k, name in enumerate(ELECTRODES):
                yf = inject(y_val, np.full(n, k), np.full(n, float(snr)), np.full(n, kind), rng)
                for m, (stat, arg) in scores(yf).items():
                    det, hit = stat > thr[m], arg == k
                    rows.append({"method": m, "noise": kind, "snr_db": snr, "electrode": name, "detected": det.mean(),
                                 "isolated": hit.mean(), "detected_and_isolated": (det & hit).mean()})
        print(f"{kind} done, {time.time() - t0:.0f} s")

    df_, fa_ = pd.DataFrame(rows), pd.DataFrame(alarm_rows)
    df_.to_csv(RESULTS / "isolation_learned.csv", index=False)
    fa_.to_csv(RESULTS / "isolation_learned_false_alarm.csv", index=False)
    model.booster_.save_model(str(RESULTS / "experiments" / "isolation_lgbm.txt"))

    fmt = lambda v: f"{v:.3f}"
    print("\nmean over 9 electrodes")
    print(df_.groupby(["method", "noise", "snr_db"])[["detected", "isolated", "detected_and_isolated"]].mean().to_string(float_format=fmt))
    print("\nper electrode, slow noise, 6 dB: detected and isolated")
    print(df_[(df_.noise == "slow") & (df_.snr_db == 6)].pivot(index="electrode", columns="method", values="detected_and_isolated")
          .reindex(ELECTRODES).to_string(float_format=fmt))
    print("\nfalse alarms on clean fold 9")
    print(fa_.pivot(index="class", columns="method", values="false_alarm").sort_values("lgbm", ascending=False).to_string(float_format=fmt))
    imp = pd.Series(model.booster_.feature_importance("gain"))
    names = [f"{k}_{i}" for k, w in (("q25", 9), ("q50", 9), ("q75", 9), ("mean", 9), ("ratio", 9), ("kurt", 9), ("lag1", 9), ("full_q50", 9), ("tot", 4)) for i in range(w)]
    imp.index = names
    print("\ngain by feature group (share)")
    print((imp.groupby(lambda s: s.rsplit("_", 1)[0]).sum() / imp.sum()).sort_values(ascending=False).to_string(float_format=fmt))


if __name__ == "__main__":
    main()
