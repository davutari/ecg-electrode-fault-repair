"""Development on half A of fold 8 only: ridge penalty and number of fitting recordings of the reader. The recordings that give the critical values, half B, take no part in the choice.
Critical values from one half of A, guaranteed share on the other half, repeated.
"""
import argparse
import time

import numpy as np

from certificate import Certificate, evidence
from reader import CLIP, Reader
from recordings import PTBXL
from study import folder, thresholds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[2000, 4000, 8000, 0])
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.03, 0.1, 0.25, 0.6, 1.5], help="per fitting recording")
    ap.add_argument("--reps", type=int, default=6)
    a = ap.parse_args()
    t0, d, f = time.time(), PTBXL(), folder(a.arch, a.seed) / "arrays"
    z, q = np.load(f / "fold8.npz"), np.load(f / "fit.npz")
    A = np.flatnonzero(d.in_a)
    tau = thresholds(z["margin"][A], d.labels[d.parts["fold8"]][A], d.frequent)
    use = np.isfinite(tau)
    cut = lambda m: m[:, use] - tau[use]
    H, g, lam, Hf, target = z["H"][:, A], cut(z["margin"])[A], evidence(z["views"][:, A]), q["H"], np.clip(cut(q["margin"]), -CLIP, CLIP)
    order, dec = np.random.default_rng(3).permutation(len(target)), g > 0
    print(f"{a.arch} seed {a.seed}: half A, {len(A)} recordings, {int(dec.sum())} positive decisions")
    for size in a.sizes:
        rows = np.sort(order[: size or len(order)])
        some = Hf[:, rows[::4]].astype(np.float32)
        mu, sd = some.mean(axis=(0, 1)).astype(np.float64), some.std(axis=(0, 1)).astype(np.float64) + 1e-3
        W = np.empty((len(a.penalties), 45, len(mu) + 1, use.sum()))
        for v in range(45):
            x = Reader._design(Hf[v, rows], mu, sd)
            G, y = x.T @ x, x.T @ target[rows]
            for i, pen in enumerate(a.penalties):
                P = pen * len(rows) * np.eye(len(G))
                P[-1, -1] = 0
                W[i, v] = np.linalg.solve(G + P, y)
        for i, pen in enumerate(a.penalties):
            h, out = Reader(mu, sd, W[i], None, None, None).scaled(H, g), []
            sd_left, h = np.median(h.s[9:]), h(H)
            for rep in range(a.reps):
                half = np.random.default_rng(rep).permutation(len(A))
                for c, e in ((half[: len(A) // 2], half[len(A) // 2:]), (half[len(A) // 2:], half[: len(A) // 2])):
                    C = Certificate(h[:, c], lam[:, c], dec[c])
                    gp, gn = C.guaranteed(h[:, e], lam[:, e])
                    out.append((np.mean([(k & dec[e]).sum() for k in gp]) / dec[e].sum(), np.mean([(k & ~dec[e]).sum() for k in gn]) / (~dec[e]).sum()))
            print(f"recordings {len(rows):>6}, penalty {pen:>5g}: residual SD {sd_left:.3f}, guaranteed positive {np.mean(out, axis=0)[0]:.3f}, negative {np.mean(out, axis=0)[1]:.3f}", flush=True)
        print(f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
