"""Size of the real disturbances whose electrode the cart does not name, measured without the fault decoder. Added after the reading of N1 and N2, post hoc; nothing is chosen here.

size     RMS of the potential at an electrode that the other electrodes do not explain, disturbed ECG over repeat (agreement.unexplained); the largest of the nine electrodes, since the disturbed one is not known
strong   size above the 95 % point of the same number in pairs of clean ECGs, reference pairs of at most 10 min and pairs of 11 to 60 min together
Usage: unknown_size.py <folder of MIMIC-IV-ECG> --protocol <file> [--roles warning several develop] [--seeds 0 1 2]      writes results/certificate/natural/unknown_size_<arch>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agreement import quality, unexplained
from methods import difference
from models import MODELS
from natural import OUT, Site, home, pairs, sealed
from study import COV

SHOWN = ("certificate", "one view per electrode", "output margin", "repaired margin", "no protection")


def size(folder, role, rows=None):
    s, X, cov = pairs(folder, role, quiet=True), np.load(home(folder, role) / "X.npy", mmap_mode="r"), np.load(COV)
    s = s if rows is None else s.iloc[rows]
    own = lambda i: np.stack([unexplained(X[i], np.full(len(i), e), cov) for e in range(9)])
    q = own(s.i.values) / np.maximum(own(s.j.values), 1e-6)
    return q.max(axis=0), q.argmax(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--roles", nargs="+", default=["warning", "several", "develop"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    for r in a.roles:
        sealed(r, a.protocol)
    rows, sites = [], [Site(a.folder, a.arch, s) for s in a.seeds[:1]]
    clean = np.concatenate([size(a.folder, "clean", sites[0].ref)[0], size(a.folder, "apart")[0]])
    limit, sizes = float(np.quantile(clean, 0.95)), {r: size(a.folder, r)[0] for r in a.roles}
    for r, q in sizes.items():
        print(f"{r}: {len(q)} pairs, median size {np.median(q):.2f}, quartiles {np.quantile(q, 0.25):.2f} and {np.quantile(q, 0.75):.2f}; clean pairs median {np.median(clean):.2f}, 95 % point {limit:.2f}; strong {(q > limit).sum()} ({(q > limit).mean():.3f})")
    for s in a.seeds:
        site = sites[0] if s == a.seeds[0] else Site(a.folder, a.arch, s)
        for r in a.roles:
            _, h, lam, d, obs, fix, seen = site.role(r)
            res = site.methods(h, lam, obs, fix, alarm=seen)[0]
            for g, w in (("all", np.ones(len(d), bool)), ("strong", sizes[r] > limit), ("not strong", sizes[r] <= limit)):
                own = quality(*(v[w] for v in res["certificate"]), d[w])
                for m in SHOWN:
                    b = quality(*(v[w] for v in res[m]), d[w])
                    x = {f"{c}_{e}": v for c in b for e, v in difference(own[c], b[c]).items() if e in ("difference", "low", "up")} if m != "certificate" else {}
                    rows.append(dict(role=r, seed=s, group=g, method=m, pairs=int(w.sum()), findings=int(d[w].sum()), size_limit=limit, size_median=float(np.median(sizes[r][w])), alarms=float(seen[w].mean()), **{c: v[0] for c, v in b.items()}, **x))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "natural" / f"unknown_size_{a.arch}.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200)
    print(t.groupby(["role", "group", "method"], sort=False).mean(numeric_only=True).drop(columns=["seed", "size_limit"]).round(3)[["pairs", "findings", "size_median", "alarms", "certified_positive", "certified_negative", "not_confirmed", "missed", "certified_positive_difference", "certified_negative_difference", "not_confirmed_difference", "missed_difference"]].to_string())
    q = t[t.method == "one view per electrode"]
    print("certificate minus one view per electrode, stated positive, widest interval of the seeds\n", q.groupby(["role", "group"], sort=False).agg(difference=("certified_positive_difference", "mean"), low=("certified_positive_low", "min"), up=("certified_positive_up", "max")).round(3).to_string())


if __name__ == "__main__":
    main()
