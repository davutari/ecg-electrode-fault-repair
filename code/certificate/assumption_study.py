"""Test of the assumption (assumption.py) on both data sets: level for one disturbed electrode, power for two, effect on every method, electrodes that remain possible.

Added after the frozen evaluation on natural repeats, prompted by the recordings of the role `whole`. Level 0.05 as for the certificate. The energy score was added to the score of the decoder because the latter alone
rarely saw a second disturbed electrode at the hospital; chosen on PTB-XL and on injected artefacts, not on the natural repeats.
PTB-XL: fold 9 with the artefacts of study.py and two_electrodes.py. MIMIC-IV-ECG: clean reference ECGs with injected artefacts on one and on two electrodes, and the roles with a repeat.
assumption*.csv           one row per condition: recordings withheld, electrodes left
assumption*_methods.csv   one row per condition and method, without and with the test
assumption*_share.csv     recordings with a wrong negative and a wrong positive certificate if a share of the disturbed recordings has two disturbed electrodes, means over the kinds of artefact
Usage: assumption_study.py ptbxl --seed 0; assumption_study.py mimic <folder> --seed 0 [--protocol <file>]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from artefacts import KINDS, inject
from assumption import OneElectrode, flat_leads
from certificate import evidence
from geometry import ELECTRODES, VIEWS
from methods import row
from models import MODELS
from natural import Site, home, pairs, part, sealed, system
from reader import Reader
from recordings import OUT, PTBXL
from study import COV, Fitted, save
from two_electrodes import disturb

TWO = ["em_-6", "step_-6", "other_-6", "flat"]
METHODS = ["certificate", "without evidence term", "one view per electrode", "output margin", "repaired margin", "no protection"]
COLUMNS = ["certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "contradicted", "missed"]
SHARES = [0, 0.05, 0.1, 0.2, 0.3, 0.43, 0.6, 1]                    # 0.43: ECGs of MIMIC-IV-ECG with a quality statement that one electrode does not explain


def line(name, kind, test, views, x, res, d, k=None):
    """One condition: recordings withheld by the scores and by the flat leads, electrodes left; every method without and with the test. res: method -> (p, n)."""
    out = test.excluded(views, x)
    e, f = out.all(axis=0), flat_leads(x) > 1
    keep = ~(e | f)[:, None]
    r = dict(condition=name, disturbed=kind, recordings=len(d), withheld_scores=e.mean(), withheld_flat=f.mean(), withheld=(e | f).mean(), left=(~out).sum(axis=0)[~e].mean() if (~e).any() else np.nan)
    if k is not None:
        r["contains_disturbed"] = (~out)[k, np.arange(len(k))].mean()
    q = [dict(condition=name, disturbed=kind, method=m, **{c: v[c] for c in COLUMNS}, **{f"{c}_tested": w[c] for c in COLUMNS}) for m in METHODS for v, w in [(row(*res[m], d), row(res[m][0] & keep, res[m][1] & keep, d))]]
    return r, q


def mixture(q):
    """Errors if a share of the disturbed recordings has two disturbed electrodes; the same four kinds of artefact on one and on two."""
    q, rows = q[q.condition.isin(TWO)], []
    if set(q.disturbed) < {"one", "two"}:
        return pd.DataFrame()
    m = q.groupby(["method", "disturbed"], sort=False)[[f"{c}{t}" for c in COLUMNS[:4] for t in ("", "_tested")]].mean()
    return pd.DataFrame([dict(share_two=s, method=e, **((1 - s) * m.loc[(e, "one")] + s * m.loc[(e, "two")]).to_dict()) for s in SHARES for e in METHODS])


def guaranteed(name, test, C, h, lam, views, x, d):
    """Share certified for every waveform on one electrode, without and with the test; mean over electrodes. Views of clean recordings."""
    (gp, gn), keep = C.guaranteed(h, lam), ~test.excluded(views, x)[:, :, None]                 # the view without F is the same for every artefact on F
    share = lambda q, e: float((q & e).sum() / (9 * e.sum()))
    return dict(condition=name, positive=share(gp, d), negative=share(gn, ~d), positive_tested=share(gp & keep, d), negative_tested=share(gn & keep, ~d))


def ptbxl(arch, seed):
    d, f = PTBXL(), OUT / f"{arch}_s{seed}"
    F, x, rows, each = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz")), d.signals("test"), [], []
    test = OneElectrode(np.load(f / "arrays" / "fold8.npz")["views"][:, ~d.in_a], d.signals("fold8")[~d.in_a], np.load(COV))
    dec = F.cut(np.load(f / "arrays" / "test_clean.npz")["margin"]) > 0
    for kind, prefix, names in (("none", "test_", ["clean"]), ("one", "test_", KINDS), ("two", "two_", TWO)):
        for name in names:
            path = f / "arrays" / f"{prefix}{name}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            y = x if kind == "none" else inject(x, name, 9)[0] if kind == "one" else disturb(x, name)[0]
            h, lam = F.reader(z["H"]), evidence(z["views"])
            res = F.methods(h, lam, F.cut(z["observed"]), F.cut(z["fixed"]))[0]
            r, q = line(name, kind, test, z["views"], y, res, dec, z["k"] if kind == "one" else None)
            rows.append(r), each.extend(q)
            if kind == "none":
                g = guaranteed("PTB-XL", test, F.methods.C, h, lam, z["views"], x, dec)
    return pd.DataFrame(rows), pd.DataFrame(each), g, f / "assumption.csv"


def two_injected(folder, arch, seed, names=TWO):
    """Two disturbed electrodes injected into the clean reference ECGs."""
    s = pairs(folder, "clean", quiet=True)
    r = part(len(s), "reference")
    x = np.asarray(np.load(folder / "X.npy", mmap_mode="r")[s.i.values[r]], np.float32)
    z, S = np.load(folder / f"clean_{arch}_s{seed}.npz"), None
    for name in names:
        path, t0 = folder / f"reference-two-{name}_{arch}_s{seed}.npz", time.time()
        old = dict(np.load(path)) if path.exists() else {}
        if "observed" in old:
            continue
        S = S or system(arch, seed)
        y, k, q = disturb(x, name)
        if old:                                                     # written before the comparators were read here: add their margins
            assert (old["k"] == k).all() and (old["q"] == q).all()
            save(path, **old, observed=S.margin(y), fixed=S.margin(S.repair(y)), alarm=S.alarm(y)[1])
            continue
        H = S.features(y, [np.flatnonzero(~(np.isin(k, v) & np.isin(q, v))) for v in VIEWS], z["H"][:, r])
        save(path, H=H, views=S.decoder_views(y), margin=z["observed"][r], observed=S.margin(y), fixed=S.margin(S.repair(y)), alarm=S.alarm(y)[1], k=k, q=q)
        print(f"two electrodes, {name}: {len(x)} ECGs, {time.time() - t0:.0f} s", flush=True)


def mimic(folder, arch, seed, roles):
    site, rows, each, X = Site(folder, arch, seed), [], [], np.load(folder / "X.npy", mmap_mode="r")
    clean, s = np.load(folder / f"clean_{arch}_s{seed}.npz"), pairs(folder, "clean", quiet=True)
    n = int(clean["n"])
    crit, ref = part(n, "critical"), part(n, "reference")
    test, C, x = OneElectrode(clean["views"][:, crit], X[s.i.values[crit]], np.load(COV)), site.methods.C, np.asarray(X[s.i.values[ref]], np.float32)
    add = lambda r, q: (rows.append(r), each.extend(q))
    add(*line("clean", "none", test, clean["views"][:, ref], x, site.methods(site.h, site.lam, site.observed, site.fixed)[0], site.d))
    g = guaranteed("MIMIC-IV-ECG", test, C, site.h, site.lam, clean["views"][:, ref], x, site.d)
    for kind, prefix, names in (("one", "reference-", KINDS), ("two", "reference-two-", TWO)):
        for name in names:
            path = folder / f"{prefix}{name}_{site.tag}.npz"
            if path.exists():
                z = np.load(path)
                y = inject(x, name, 99)[0] if kind == "one" else disturb(x, name)[0]
                res = site.methods(site.reader(z["H"]), evidence(z["views"]), site.cut(z["observed"]), site.cut(z["fixed"]))[0]
                add(*line(name, kind, test, z["views"], y, res, site.d, z["k"] if kind == "one" else None))
    for role in roles:                                              # against the decision on the repeat
        z, h, lam, d, obs, fix, _ = site.role(role)
        q = pairs(folder, role, quiet=True)
        named, X = (q.electrode != "").all(), np.load(home(folder, role) / "X.npy", mmap_mode="r")
        add(*line(role, "natural", test, z["views"], np.asarray(X[q.i.values], np.float32), site.methods(h, lam, obs, fix)[0], d, q.electrode.map(ELECTRODES.index).values if named else None))
    return pd.DataFrame(rows), pd.DataFrame(each), g, OUT / "natural" / f"assumption_{site.tag}.csv"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=["ptbxl", "mimic"])
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--roles", nargs="*", default=["develop", "confirm", "reversal", "whole"])
    ap.add_argument("--protocol")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    if a.data == "ptbxl":
        t, q, g, path = ptbxl(a.arch, a.seed)
    else:
        for r in a.roles:
            sealed(r, a.protocol)
        two_injected(a.folder, a.arch, a.seed)
        t, q, g, path = mimic(a.folder, a.arch, a.seed, a.roles)
    s = mixture(q)
    for e, v in (("", t), ("_methods", q), ("_share", s)):
        v.to_csv(path.with_name(path.stem + e + ".csv"), index=False)
    pd.DataFrame([g]).to_csv(path.with_name(path.stem + "_guaranteed.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t[["condition", "disturbed", "recordings", "withheld_scores", "withheld_flat", "withheld", "left", "contains_disturbed"]].round(3).to_string(index=False))
    for c in ("wrong_negative", "wrong_negative_tested", "certified_positive", "certified_positive_tested"):
        print(f"\n{c}\n" + q.assign(at=q.disturbed + " " + q.condition).pivot(index="method", columns="at", values=c).loc[METHODS, list(dict.fromkeys(q.disturbed + " " + q.condition))].round(3).to_string())
    if len(s):
        print("\nwrong negative against the share of recordings with two disturbed electrodes\n" + s.pivot(index="method", columns="share_two", values="wrong_negative").loc[METHODS].round(3).to_string() + "\nwith the test\n" + s.pivot(index="method", columns="share_two", values="wrong_negative_tested").loc[METHODS].round(3).to_string())
    print({k: v if isinstance(v, str) else round(v, 3) for k, v in g.items()}, f"{time.time() - t0:.0f} s")
