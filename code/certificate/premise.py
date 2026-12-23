"""Really disturbed ECGs: does the part that the named electrode does not reach behave like an undisturbed ECG of the same patient?

The hypothesis H(F,l) of the electrode F that the cart names uses only views without F. If F alone is disturbed and the patient changes between two ECGs as much as others do, it is refuted against the
decision on the repeat as often as on clean pairs with the same time gap. More refutations mean that something else was disturbed as well, or that these patients changed more; the data cannot tell which.
Asked for in the second round of the internal review: the earlier reading compared the development pairs, 11 to 60 min apart, with clean pairs of at most 10 min. Descriptive, chooses nothing.

Reference: clean ECGs of the parts that no calibration used (at most 10 min apart) and the clean pairs of the second set (11 to 60 min apart), weighted to the time gaps and with the electrode drawn as in the group.
Groups: all pairs; strong disturbances (agreement.py); ECGs that the test of the assumption lets pass (assumption.py), the clean pairs treated alike; precordial electrodes.
Usage: premise.py <folder> --protocol <file> [--seeds 0 1 2]     writes results/certificate/natural/premise_<arch>.csv: every seed, and the mean over the seeds with limits over patients
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from agreement import unexplained
from assumption import OneElectrode
from geometry import ELECTRODES
from methods import ratio
from models import MODELS
from natural import OUT, Site, home, pairs, part, sealed
from study import COV
from unknown import Variation

ROLES = {"develop": ["develop"], "confirm": ["confirm"], "both sets": ["develop", "confirm"]}


def signals(folder, role, which="i", rows=slice(None)):
    s = pairs(folder, role, quiet=True)
    return np.asarray(np.load(home(folder, role) / "X.npy", mmap_mode="r")[s[which].values[rows]], np.float32), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed("apart", a.protocol)
    cov, X, kept = np.load(COV), {}, {}
    n = len(pairs(a.folder, "clean", quiet=True))
    crit, ref = part(n, "critical"), part(n, "reference")
    x_cal, s = signals(a.folder, "clean", rows=crit)
    X["near"], gap = signals(a.folder, "clean", rows=ref)[0], {"near": s.gap.values[ref]}
    for q in ("apart", "develop", "confirm"):
        X[q], s = signals(a.folder, q)
        gap[q] = s.gap.values
        if q != "apart":
            named = s.electrode.map(ELECTRODES.index).values
            size = unexplained(X[q], named, cov) / unexplained(signals(a.folder, q, "j")[0], named, cov)
            limit = pd.read_csv(OUT / "natural" / f"agreement_{q}_{a.arch}_info.csv").size_limit.iloc[0]
            kept[q] = dict(k=named, strong=size > limit)
    for seed in a.seeds:
        site = Site(a.folder, a.arch, seed)
        C, clean = site.methods.C, np.load(a.folder / f"clean_{site.tag}.npz")
        test = OneElectrode(clean["views"][:, crit], x_cal, cov)
        parts = {"near": (site.h, site.lam, site.again, clean["views"][:, ref])}
        for q in ("apart", "develop", "confirm"):
            z, h, lam, d = site.role(q)[:4]
            parts[q] = h, lam, d, z["views"]
        for q, (h, lam, d, v) in parts.items():
            rp, rn = C.refuted(h, lam)
            kept.setdefault(q, {})[seed] = dict(positive=(rp & ~d).any(axis=2), negative=(rn & d).any(axis=2), passed=~test.withheld(v, X[q]))
    far = np.r_[gap["near"], gap["apart"]]
    rows = []
    for name, roles in ROLES.items():
        k, g, strong = [np.concatenate([v[q] if isinstance(v, dict) else v for v in w]) for q, w in (("k", [kept[r] for r in roles]), ("gap", [gap[r] for r in roles]), ("strong", [kept[r] for r in roles]))]
        i = np.arange(len(k))
        for group in ("all pairs", "strong disturbances", "other disturbances", "the test lets the ECG pass", "precordial electrodes"):
            for kind in ("positive", "negative"):
                here, there = [], []
                for seed in a.seeds:
                    hit = np.concatenate([kept[r][seed][kind] for r in roles], axis=1)[k, i].astype(float)
                    passed = np.concatenate([kept[r][seed]["passed"] for r in roles])
                    base, ok = np.concatenate([kept[r][seed][kind] for r in ("near", "apart")], axis=1).astype(float), np.concatenate([kept[r][seed]["passed"] for r in ("near", "apart")])
                    w = {"all pairs": i >= 0, "strong disturbances": strong, "other disturbances": ~strong, "the test lets the ECG pass": passed, "precordial electrodes": k >= 3}[group]
                    use = ok if group == "the test lets the ECG pass" else np.ones(len(ok), bool)
                    share = np.bincount(k[w], minlength=9) / w.sum()
                    u = ratio(np.where(w, hit, 0), w.astype(float))
                    v = ratio(np.einsum("f,fn->n", share, base) * use, use.astype(float), np.where(use, Variation.weight(far, g[w]), 0))
                    here.append(u), there.append(v)
                    rows.append(line(name, group, kind, seed, int(w.sum()), u, v))
                mean = lambda q: (np.mean([e[0] for e in q]), np.mean([e[1] for e in q], axis=0))
                rows.append(line(name, group, kind, "mean", int(w.sum()), mean(here), mean(there)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "natural" / f"premise_{a.arch}.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 400)
    print(t[t.group == "all pairs"].round(3).to_string(index=False)), print(t[t.seed == "mean"].round(3).to_string(index=False))


def line(name, group, kind, seed, n, u, v):
    d, se = u[0] - v[0], np.sqrt((u[1] ** 2).sum() + (v[1] ** 2).sum())
    return dict(pairs=name, group=group, kind=kind, seed=seed, ecgs=n, disturbed=u[0], clean_pairs=v[0], difference=d, low=d - 1.96 * se, up=d + 1.96 * se, p=2 * norm.sf(abs(d) / se))


if __name__ == "__main__":
    main()
