"""Raw outputs for the pilot of the certificate, whose criterion was written before this script was run on fold 9.

For a set of recordings without quality notes and one kind of artefact on one random electrode per recording, the
script saves the outputs of the unchanged classifier for the clean recording, the corrupted recording, the corrupted
recording after the repair of the earlier front end, and the nine electrode-null views, and the class probabilities
of the wide decoder on the nine null views. Nothing is thresholded or calibrated here.

Usage: integrity_pilot.py --fold 9 --kinds em_-6 step_-6        one npz per kind in results/novelty/integrity_pilot/
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifier_headroom import build, predict as classify  # noqa: E402
from config import PROCESSED, PTBXL_DIR, RESULTS, TRAIN_SOURCE  # noqa: E402
from integrity_views import NOTES, outputs, view_matrix  # noqa: E402
from isolation_cnn import Decoder, predict as decode  # noqa: E402
from isolation_learned import A32, fit_whitening  # noqa: E402
from isolation_linear import A, load  # noqa: E402
from isolation_real_noise import NOISE_SOS, noise_bank, segments  # noqa: E402
from repair_noise import repair_matrices  # noqa: E402

OUT = RESULTS / "novelty" / "integrity_pilot"


def unit(w):
    w = w - w.mean(axis=1, keepdims=True)
    return (w / np.sqrt(np.mean(w ** 2, axis=1, keepdims=True))).astype(np.float32)


def waveform(kind, x, half, rng):
    """Artefact of unit RMS per recording, (n, T); the kinds step, other, tremor and white need no recorded noise."""
    n, t = len(x), x.shape[2]
    if kind in ("em", "ma"):
        bank = noise_bank(kind)
        m = bank.shape[1] // 2
        return segments(bank[:, :m] if half == "first" else bank[:, m:], n, t, rng)
    if kind == "step":                                              # random telegraph signal, mean holding time 1 s
        flips = rng.random((n, t)) < 0.01
        w = np.where(np.cumsum(flips, axis=1) % 2 == 0, 1.0, -1.0) * np.exp(rng.normal(0, 0.3, (n, 1)))
        return unit(sosfiltfilt(NOISE_SOS, w, axis=1))
    if kind == "other":                                             # lead II of another recording, circular shift
        j = (np.arange(n) + rng.integers(1, n, n)) % n
        return unit(np.stack([np.roll(x[a, 1], rng.integers(0, t)) for a in j]))
    if kind == "tremor":
        s = np.arange(t) / 100
        f = rng.uniform(4, 6, (n, 1))
        ph = rng.uniform(0, 2 * np.pi, (n, 2))
        env = 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 0.4, (n, 1)) * s + ph[:, 1:])
        return unit(env * (np.sin(2 * np.pi * f * s + ph[:, :1]) + 0.4 * np.sin(4 * np.pi * f * s + ph[:, :1])))
    if kind == "white":
        return unit(sosfiltfilt(NOISE_SOS, rng.normal(size=(n, t)), axis=1))
    raise ValueError(kind)


def corrupt(x, kind, snr, k, half, rng):
    if kind == "clean":
        return x.copy()
    if kind == "moved":                                             # misplaced electrode (added 2026-12-22 for gate 2b)
        i1, i2, v = x[:, 0], x[:, 1], x[:, 2:]
        e = np.empty((len(x), x.shape[2]), np.float32)
        side = rng.integers(0, 2, len(x))
        for i, q in enumerate(k):
            if q >= 3:                                              # precordial electrode one position too far
                j = int(q) - 3
                j2 = {0: 1, 5: 4}.get(j, j + 1 if side[i] else j - 1)
                e[i] = v[i, j2] - v[i, j]
            else:                                                   # limb electrode moved 30 % of the way to the chest
                to, own = {0: (v[i, 0], -(i1[i] + i2[i]) / 3), 1: (v[i, 4], (2 * i1[i] - i2[i]) / 3),
                           2: (v[i, 5], (2 * i2[i] - i1[i]) / 3)}[int(q)]
                e[i] = 0.3 * (to - own)
    elif kind == "flat":                                            # the lead of the electrode reads zero
        e = np.stack([{0: x[i, 0], 1: -x[i, 0], 2: -x[i, 1]}.get(int(q), -x[i, int(q) - 1]) for i, q in enumerate(k)])
    else:
        e = waveform(kind, x, half, rng) * (np.sqrt(np.mean(x ** 2, axis=(1, 2))) * 10 ** (-snr / 20))[:, None]
    return (x + A32[:, k].T[:, :, None] * e[:, None, :]).astype(np.float32)


def soft_repair(y, dec, thr, r, u, v, passes=2):
    """Repair of the earlier front end: wide decoder, soft removal of the named electrode, two passes."""
    for _ in range(passes):
        p = decode(dec, y)
        k = np.where(1 - p[:, 0] > thr, p[:, 1:10].argmax(axis=1), -1)
        y = y.copy()
        mean = y.mean(axis=2, keepdims=True)
        for j in range(9):
            sel = k == j
            if sel.any():
                yc = (y - mean)[sel]
                e = np.einsum("l,nlt->nt", u[j], yc - np.einsum("lm,nmt->nlt", r[j], yc))
                s2 = np.maximum(e.var(axis=1) - v[j], 0)
                y[sel] = yc - A32[:, j][None, :, None] * (s2 / (s2 + v[j]))[:, None, None] * e[:, None, :] + mean[sel]
        y = y.astype(np.float32)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--kinds", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--half", choices=["first", "second"], default="second")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    assert args.fold in (8, 9), "development folds only"
    torch.set_num_threads(args.threads)
    OUT.mkdir(exist_ok=True)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    db = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv").set_index("ecg_id").loc[meta.record.astype(int).values]
    ok = (meta.strat_fold.values == args.fold) & ~db[NOTES].notna().any(axis=1).values
    idx = np.flatnonzero(ok)
    if args.n and args.n < len(idx):
        idx = np.sort(np.random.default_rng(100 + args.fold).choice(idx, args.n, replace=False))
    x = load(idx, arr)
    cov = np.load(RESULTS / "novelty" / "integrity_cov.npy")
    wf, dp, _ = fit_whitening(cov)
    sfx = "" if args.seed == 0 else f"_s{args.seed}"
    dec = Decoder(wf, dp, n_out=11)
    dec.load_state_dict(torch.load(RESULTS / "experiments" / f"isolation_wide{sfx}.pt"))
    clf = build("cnn", len(classes))
    clf.load_state_dict(torch.load(RESULTS / "experiments" / f"classifier_augreal{sfx}.pt"))
    thr_file = OUT / f"decoder_threshold_s{args.seed}.npy"
    if not thr_file.exists():                                       # 5 % alarms on all records of fold 8, as in the manuscript
        f8 = np.flatnonzero(meta.strat_fold.values == 8)
        np.save(thr_file, np.quantile(1 - decode(dec, load(f8, arr))[:, 0], 0.95))
    thr = float(np.load(thr_file))
    r = repair_matrices(cov)
    u = (A / (A ** 2).sum(axis=0)).T.astype(np.float32)
    v = np.array([u[k] @ (np.eye(8) - r[k]) @ cov @ (np.eye(8) - r[k]).T @ u[k] for k in range(9)])
    mats = [view_matrix((k,), cov) for k in range(9)]
    p_x = classify(clf, x)
    for name in args.kinds:
        t0 = time.time()
        kind, _, snr = name.partition("_")
        rng = np.random.default_rng([31, args.fold, sum(map(ord, kind)), int(snr or 0) + 20])
        k = rng.integers(0, 9, len(x))
        y = corrupt(x, kind, float(snr or 0), k, args.half, rng)
        p_null = outputs(clf, y, mats)
        mean = y.mean(axis=2, keepdims=True)
        d_null = np.stack([decode(dec, (np.einsum("lm,nmt->nlt", m.astype(np.float32), y - mean) + mean).astype(np.float32))
                           for m in mats])
        p_y, p_rep = classify(clf, y), classify(clf, soft_repair(y, dec, thr, r, u, v))
        # the null view of the faulty electrode must not depend on the artefact
        own = np.concatenate([outputs(clf, x[k == j], [mats[j]])[0] for j in range(9)])
        same = np.concatenate([p_null[j][k == j] for j in range(9)])
        gap = float(np.abs(own - same).max())
        assert gap < 1e-3, gap
        np.savez_compressed(OUT / f"f{args.fold}_s{args.seed}_{name}{'_first' if args.half == 'first' else ''}.npz",
                            p_x=p_x, p_y=p_y, p_rep=p_rep, p_null=p_null.astype(np.float32), d_null=d_null.astype(np.float32),
                            k=k, idx=idx, labels=meta.iloc[idx][classes].values.astype(np.int8), classes=np.array(classes))
        print(f"fold {args.fold} seed {args.seed} {name}: {len(x)} records, invariance gap {gap:.1e}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
