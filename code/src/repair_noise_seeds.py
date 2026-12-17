"""Step 12: soft repair in front of the augmented classifier against the augmented classifier alone, 3 seeds.

Seed s pairs the noise decoder and the classifiers trained with seed s. Test faults (fold 9, recorded noise) are
the same for all seeds and methods: one electrode at -6 / 0 / 6 / 12 dB, and two different electrodes at 0 dB.
--test_fold 10 evaluates the frozen models on PTB-XL fold 10, held out until the configuration was fixed (nothing
is refitted; fold 9 remains the development fold of all other analyses).
Repair runs the decoder up to two times (detect, repair, detect again). Difference in macro AUC with a paired
bootstrap over records (1000 resamples, mean over seeds).
Writes results/repair_noise_seeds.csv.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from classifier_headroom import build, predict as classify
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, fit_whitening
from isolation_linear import A, covariance, load
from isolation_real_noise import noise_bank, segments
from repair_noise import repair_matrices

SEEDS = (0, 1, 2)


def macro_auc(labels, prob):
    """labels (n, c) 0/1, prob (n, c); labels without both classes are skipped."""
    n1 = labels.sum(axis=0)
    n0 = len(labels) - n1
    r = rankdata(prob, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((r * labels).sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.nanmean(auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--baseline", default="aug", help="aug, or augwide (augmentation noise down to -9 dB)")
    ap.add_argument("--source", default=TRAIN_SOURCE,
                    help="test database; other than PTB-XL: all records (at most --max_records), nothing is refitted")
    ap.add_argument("--max_records", type=int, default=6000)
    ap.add_argument("--test_fold", type=int, choices=[9, 10], default=9,
                    help="PTB-XL test fold: 9 (development) or 10 (held out); models and thresholds are unchanged")
    ap.add_argument("--arch", choices=["cnn", "resnet"], default="cnn", help="backbone of the classifiers")
    ap.add_argument("--repair_other", action="store_true",
                    help="wide decoder: also repair the most likely electrode when the fault is called not confined, "
                         "always with two passes")
    ap.add_argument("--decoder", choices=["cnn", "wide"], default="cnn",
                    help="wide: decoder of isolation_wide.py (11 classes); no repair when it calls the fault not "
                         "confined to one electrode")
    ap.add_argument("--noise_half", choices=["all", "second"], default="all",
                    help="second: test noise from the second half of the noise records only (the first half may be "
                         "used for augmentation)")
    args = ap.parse_args()
    seeds, base = args.seeds, args.baseline
    out = "repair_noise_seeds.csv" if base == "aug" else f"repair_noise_{base}.csv"
    if args.source != TRAIN_SOURCE:
        out = out.replace(".csv", f"_{args.source}.csv")
        if args.test_fold != 9:
            ap.error("--test_fold applies to PTB-XL only")
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == args.test_fold)
    cov = covariance(arr, fit)
    wf, dp, _ = fit_whitening(cov)
    y_thr, y_val = load(thr_idx, arr), load(val, arr)
    val_meta = meta.iloc[np.sort(val)]
    if args.source != TRAIN_SOURCE:
        ext = pd.read_parquet(PROCESSED / f"{args.source}_meta.parquet")
        idx = np.arange(len(ext))
        if len(idx) > args.max_records:
            idx = np.sort(np.random.default_rng(0).choice(idx, args.max_records, replace=False))
        y_val = load(idx, np.load(PROCESSED / f"{args.source}_X.npy", mmap_mode="r"))
        val_meta = ext.iloc[idx]
    keep = val_meta[classes].values.sum(axis=0) >= 10
    labels = val_meta[classes].values.astype(int)[:, keep]
    r = repair_matrices(cov)
    u = (A / (A ** 2).sum(axis=0)).T.astype(np.float32)
    v = np.array([u[k] @ (np.eye(8) - r[k]) @ cov @ (np.eye(8) - r[k]).T @ u[k] for k in range(9)])
    exp = RESULTS / "experiments"

    def soft_repair(decoder, thr, y, passes):
        y = y.copy()
        for _ in range(passes):
            p = predict(decoder, y)
            k = np.where(1 - p[:, 0] > thr, p[:, 1:10].argmax(axis=1), -1)
            if p.shape[1] == 11 and not args.repair_other:
                k[p[:, 10] > p[:, 1:10].max(axis=1)] = -1
            mean = y.mean(axis=2, keepdims=True)
            for j in range(9):
                if not (k == j).any():
                    continue
                yc = (y - mean)[k == j]
                e = np.einsum("l,nlt->nt", u[j], yc - np.einsum("lm,nmt->nlt", r[j], yc))
                s2 = np.maximum(e.var(axis=1) - v[j], 0)
                y[k == j] = yc - A32[:, j][None, :, None] * (s2 / (s2 + v[j]))[:, None, None] * e[:, None, :] + mean[k == j]
        return y.astype(np.float32)

    n, t = len(y_val), y_val.shape[2]
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    banks = {kind: noise_bank(kind) for kind in ("em", "ma")}
    if args.decoder == "wide":
        out = out.replace(".csv", "_wide.csv")
    if args.repair_other:
        out = out.replace(".csv", "_other.csv")
    if args.arch == "resnet":
        out = out.replace(".csv", "_resnet.csv")
    if args.noise_half == "second":
        banks = {kind: b[:, b.shape[1] // 2:] for kind, b in banks.items()}
        out = out.replace(".csv", "_second_half.csv")
    if args.test_fold != 9:
        out = out.replace(".csv", f"_fold{args.test_fold}.csv")
    conditions = [("clean", None, 0)] + [(kind, snr, 1) for kind in ("em", "ma") for snr in (-6, 0, 6, 12)] \
        + [("em", 0, 2), ("ma", 0, 2)]
    if args.source != TRAIN_SOURCE:
        conditions = [("clean", None, 0), ("em", -6, 1), ("em", 0, 1), ("em", 6, 1), ("ma", -6, 1), ("ma", 0, 1)]

    def faulty(kind, snr, count):
        if kind == "clean":
            return y_val
        rng = np.random.default_rng([11, kind == "ma", snr + 6, count])
        y = y_val.copy()
        k = rng.integers(0, 9, n)
        for c in range(count):
            kc = (k + c * rng.integers(1, 9, n)) % 9             # a second, different electrode
            e = segments(banks[kind], n, t, rng) * (scale * 10 ** (-snr / 20))[:, None]
            y = y + A32[:, kc].T[:, :, None] * e[:, None, :]
        return y.astype(np.float32)

    models = {}
    for s in seeds:
        sfx = "" if s == 0 else f"_s{s}"
        dec = Decoder(wf, dp, n_out=11 if args.decoder == "wide" else 10)
        dec.load_state_dict(torch.load(exp / (f"isolation_wide{sfx}.pt" if args.decoder == "wide" else f"isolation_cnn{sfx}.pt")))
        clf = {}
        for name in ("plain", base):
            path = exp / f"classifier_{name}{'_resnet' if args.arch == 'resnet' else ''}{sfx}.pt"
            if name == "plain" and not path.exists():
                continue                                     # no plain model for this backbone: column repeats the baseline
            clf[name] = build(args.arch, len(classes))
            clf[name].load_state_dict(torch.load(path))
        models[s] = (dec, np.quantile(1 - predict(dec, y_thr)[:, 0], 0.95), clf)

    boot = np.random.default_rng(0).integers(0, n, (1000, n))
    rows = []
    for kind, snr, count in conditions:
        y = faulty(kind, snr, count)
        prob = {m: [] for m in ("plain", "aug", "repair+aug")}
        for s in seeds:
            dec, thr, clf = models[s]
            prob["plain"].append(classify(clf.get("plain", clf[base]), y)[:, keep])
            prob["aug"].append(classify(clf[base], y)[:, keep])
            prob["repair+aug"].append(classify(clf[base], soft_repair(dec, thr, y, 2 if (count == 2 or args.repair_other) else 1))[:, keep])
        res = {"source": args.source, "n": n, "labels": int(keep.sum()), "condition": kind, "snr_db": snr,
               "faulty_electrodes": count}
        for m, plist in prob.items():
            a = [macro_auc(labels, p) for p in plist]
            res[m], res[m + "_sd"] = np.mean(a), (np.std(a, ddof=1) if len(a) > 1 else np.nan)
        diff = np.array([np.mean([macro_auc(labels[b], pr[b]) - macro_auc(labels[b], pa[b])
                                  for pr, pa in zip(prob["repair+aug"], prob["aug"])]) for b in boot])
        res["gain"] = res["repair+aug"] - res["aug"]
        res["gain_lo"], res["gain_hi"] = np.quantile(diff, [0.025, 0.975])
        rows.append(res)
        print(res, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / out, index=False)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
