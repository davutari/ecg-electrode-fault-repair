"""Certified share against error: every rule at levels from 0.01 to 0.20, on the same stored outputs and calibration recordings, fifteen artefacts. A reading of the frozen configuration; the level in use stays 0.05.
Usage: levels.py test|held [--seeds 0 1 2] [--protocol <file>]      writes results/certificate/levels_<part>_<arch>.csv
test: fold 9, development. held: fold 10 and the five hospitals.
"""
import argparse

import numpy as np
import pandas as pd

from artefacts import KINDS, UNSEEN
from certificate import evidence
from methods import Methods, row
from models import MODELS
from reader import Reader
from recordings import OUT, PTBXL
from sites import SITES, Local
from study import Fitted, folder, sealed

LEVELS = (0.01, 0.02, 0.05, 0.10, 0.20)
SHOW = ["certified_positive", "certified_negative", "wrong_positive", "wrong_negative"]


def again(h, lam, d, M, alpha):
    """The rules of M with critical values of another level from the same recordings."""
    (obs, obs_a), (fix, fix_a) = M.margins["output margin"], M.margins["repaired margin"]
    return Methods(h, lam, d, obs, fix, M.d_a, obs_a, fix_a, alpha)


def curve(h, lam, d, M, read):
    """read: artefact -> (h, lam, decisions, margins without and with repair)."""
    rows = []
    for alpha in LEVELS:
        N = again(h, lam, d, M, alpha)
        for name in [*KINDS, *UNSEEN]:
            u, v, e, obs, fix = read(name)
            rows += [dict(alpha=alpha, artefact=name, method=q, **{c: r[c] for c in SHOW}) for q, (p, s) in N(u, v, obs, fix)[0].items() if "unseen" not in q for r in [row(p, s, e)]]
    t = pd.DataFrame(rows)
    new = t.artefact.isin(UNSEEN)
    g = lambda q, f: q.groupby(["alpha", "method"], sort=False)[SHOW].agg(f)
    return g(t, "mean").join(g(t, "max")[SHOW[2:]].add_suffix("_largest")).join(g(t[new], "max")[SHOW[2:]].add_suffix("_largest_unseen")).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["test", "held"])
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed(a.part, a.protocol)
    out, d = [], PTBXL()
    for s in a.seeds:
        f = folder(a.arch, s)
        F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
        take = lambda name: (lambda q: q[:5])(F.test(f / "arrays", name, a.part))
        out.append(curve(F.h, F.lam, F.d, F.methods, take).assign(site="ptbxl", seed=s))
        for site in SITES if a.part == "held" else ():
            L = Local(site, a.arch, s)
            r, M = L.ways()["reader of the site"]

            def take(name):
                z = np.load(L.f / f"{name}_{L.tag}.npz")
                return r(z["H"]), evidence(z["views"]), L.d[L.ref], L.cut(z["observed"]), L.cut(z["fixed"])

            out.append(curve(r(L.H[:, L.crit]), L.lam[:, L.crit], L.d[L.crit], M, take).assign(site=site, seed=s))
    t = pd.concat(out)
    t.to_csv(OUT / f"levels_{a.part}_{a.arch}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print(t.groupby(["method", "alpha"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
