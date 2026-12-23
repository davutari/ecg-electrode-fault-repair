"""Level and price of the calibration, from clean recordings alone: repeated random splits of the clean recordings that took no part in fitting or scaling.

Theorem 1 holds for the average over calibration sets. The recordings of a random split of a finite pool are exchangeable, so the average over splits stays at or below alpha whatever the data are.
For the disturbed electrode S the statistic of H(S,l) is that of the clean recording under every artefact: the shares of recordings with a wrong certificate below are suprema over all artefacts on S.

validity.csv       one row per number of calibration recordings; `expected` is the exact mean of the level without ties, k / (n + 1)
calibrations.csv   100 calibration samples of the size of the study from the same pool: certified shares and errors under every artefact on the other recordings of fold 9
Usage: validity.py --arch cnn --seed 0
"""
import argparse
import time

import numpy as np
import pandas as pd

from artefacts import KINDS
from certificate import HIGH, LOW, critical, evidence, needed, statistic
from geometry import OTHER, PAIR
from models import MODELS
from reader import Reader
from recordings import PTBXL
from study import folder


def calibrations(f, reader, h, lam, dec, first, n, alpha, draws=100):
    """h, lam, dec: pool of clean recordings, fold 9 from position `first` on. For the certificate and one view per electrode."""
    N, tests = len(dec), {q: np.load(f / "arrays" / f"test_{q}.npz") for q in KINDS if (f / "arrays" / f"test_{q}.npz").exists()}
    cases = {"clean": (h[:, first:], lam[:, first:])} | {q: (reader(z["H"]).astype(np.float32), evidence(z["views"])) for q, z in tests.items()}
    make = {"certificate": lambda h, lam, s: statistic(h, lam, s).astype(np.float32), "one view per electrode": lambda h, lam, s: s * h[:9]}
    d, rows = dec[first:], []
    for rule, t in make.items():
        pool, case = {s: needed(t(h, lam, s), ~dec if s > 0 else dec) for s in (1, -1)}, {q: {s: t(*v, s) for s in (1, -1)} for q, v in cases.items()}
        for turn in range(draws):
            c = np.random.default_rng([7, turn]).permutation(N)[:n]
            left = np.setdiff1d(np.arange(first, N), c) - first
            cuts = {s: np.array([critical(q, alpha * (n + 1) - 1) for q in pool[s][:, c]])[:, None, None] for s in (1, -1)}
            for q, v in case.items():
                p, m = [(v[s][:, left] >= cuts[s]).all(axis=0) for s in (1, -1)]
                p, m, e = p & ~m, m & ~p, d[left]
                rows.append(dict(rule=rule, draw=turn, artefact=q, certified_positive=(p & e).sum() / e.sum(), certified_negative=(m & ~e).sum() / (~e).sum(), wrong_positive=(p & ~e).any(axis=1).mean(), wrong_negative=(m & e).any(axis=1).mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400, 800, 1600])
    ap.add_argument("--splits", type=int, default=2000, help="for the level")
    ap.add_argument("--some", type=int, default=40, help="splits for the guaranteed share")
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    t0, d, f = time.time(), PTBXL(), folder(a.arch, a.seed)
    tau, reader = np.load(f / "thresholds.npy"), Reader.load(f / "reader.npz")
    use, h, lam, dec = np.isfinite(tau), [], [], []
    for name, rows in (("fold8", ~d.in_a), ("test_clean", slice(None))):
        z = np.load(f / "arrays" / f"{name}.npz")
        h.append(reader(z["H"][:, rows]).astype(np.float32)), lam.append(evidence(z["views"][:, rows])), dec.append(z["margin"][rows][:, use] - tau[use] > 0)
    h, lam, dec = np.concatenate(h, axis=1), np.concatenate(lam, axis=1), np.concatenate(dec)
    N, rows = len(dec), []
    t = {s: statistic(h, lam, s).astype(np.float32) for s in (1, -1)}
    worst = {1: needed(t[1], ~dec), -1: needed(t[-1], dec)}         # (9, N)
    kind = {1: "positive", -1: "negative"}
    print(f"{a.arch} seed {a.seed}: pool of {N} clean recordings, {int(dec.sum())} positive decisions, alpha {a.alpha}; {time.time() - t0:.0f} s", flush=True)
    for n in a.sizes:
        out, allowed = {1: [], -1: []}, a.alpha * (n + 1) - 1
        g = {1: [], -1: []}
        for split in range(a.splits):
            order = np.random.default_rng(split).permutation(N)
            c, e = order[:n], order[n:]
            for sign in (1, -1):
                crit = np.array([critical(q, allowed) for q in worst[sign][:, c]])
                out[sign].append((worst[sign][:, e] >= crit[:, None]).mean(axis=1))
                if split < a.some:
                    ok = dec[e] if sign > 0 else ~dec[e]
                    p = [((t[sign][s][e] >= crit[s]) & (sign * h[[PAIR[s, j] for j in OTHER[s]]][:, e] - LOW >= crit[OTHER[s]][:, None, None]).all(axis=0) & ok).sum() for s in range(9)]
                    g[sign].append(np.mean(p) / ok.sum())
        line = dict(recordings=n, expected=(int(np.floor(allowed + 1e-9)) + 1) / (n + 1))
        for sign in (1, -1):
            q = np.array(out[sign])                                 # (splits, 9 electrodes)
            line |= {f"wrong_{kind[sign]}": q.mean(), f"wrong_{kind[sign]}_largest": q.mean(axis=0).max(), f"wrong_{kind[sign]}_error": q.std(axis=0).max() / np.sqrt(a.splits),
                     f"wrong_{kind[sign]}_p05": np.quantile(q, 0.05), f"wrong_{kind[sign]}_p95": np.quantile(q, 0.95), f"guaranteed_{kind[sign]}": np.mean(g[sign]), f"guaranteed_{kind[sign]}_sd": np.std(g[sign])}
        rows.append(line)
    r = pd.DataFrame(rows)
    r.to_csv(f / "validity.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for k in kind.values():
        print(r[["recordings", "expected", *[q for q in r if f"_{k}" in q]]].round(4).to_string(index=False))
        assert (r[f"wrong_{k}_largest"] < a.alpha + 3 * r[f"wrong_{k}_error"]).all(), "Theorem 1 violated"
    print(f"in the average over {a.splits} splits no electrode is above alpha; {time.time() - t0:.0f} s")
    c = calibrations(f, reader, h, lam, dec, int((~d.in_a).sum()), int((~d.in_a).sum()), a.alpha)
    c.to_csv(f / "calibrations.csv", index=False)
    s = c[c.artefact != "clean"].groupby(["rule", "draw"]).agg(certified_positive=("certified_positive", "mean"), certified_negative=("certified_negative", "mean"), largest_wrong_positive=("wrong_positive", "max"), largest_wrong_negative=("wrong_negative", "max")).groupby("rule")
    print("100 calibration samples, mean and standard deviation\n" + s.mean().round(3).to_string() + "\n" + s.std().round(3).to_string() + f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
