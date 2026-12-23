"""The margins with the level per artefact when two electrodes are disturbed, beside the joint calibration of assumption_study.py. Asked for in the third round of the internal review; only stored outputs are read.

Written: results/certificate/two_margins_<arch>.csv, one row per data set, seed, kind of artefact, number of disturbed electrodes, margin and calibration, without and with the test of the assumption.
The rows with the joint calibration are compared with the stored ones of assumption_study.py.
"""
import argparse

import numpy as np
import pandas as pd

from artefacts import KINDS, inject
from assumption import OneElectrode, flat_leads
from assumption_study import COLUMNS, TWO
from library import HOSPITAL, MARGINS, WAYS, Data
from methods import row
from models import MODELS
from natural import pairs, part
from recordings import OUT, PTBXL
from study import COV
from two_electrodes import disturb


def places(data, arch, seed):
    """Test of the assumption, undisturbed recordings that are read, path of the outputs by number of electrodes and kind, seed of the artefacts, stored table."""
    f = OUT / f"{arch}_s{seed}"
    if data == "fold 9":
        d = PTBXL()
        test = OneElectrode(np.load(f / "arrays" / "fold8.npz")["views"][:, ~d.in_a], d.signals("fold8")[~d.in_a], np.load(COV))
        return test, d.signals("test"), lambda n, k: f / "arrays" / f"{'two' if n == 'two' else 'test'}_{k}.npz", 9, f / "assumption_methods.csv"
    clean, s, X = np.load(HOSPITAL / f"clean_{arch}_s{seed}.npz"), pairs(HOSPITAL, "clean", quiet=True), np.load(HOSPITAL / "X.npy", mmap_mode="r")
    crit, ref = part(int(clean["n"]), "critical"), part(int(clean["n"]), "reference")
    test = OneElectrode(clean["views"][:, crit], X[s.i.values[crit]], np.load(COV))
    return test, np.asarray(X[s.i.values[ref]], np.float32), lambda n, k: HOSPITAL / f"reference-{'two-' if n == 'two' else ''}{k}_{arch}_s{seed}.npz", 99, OUT / "natural" / f"assumption_{arch}_s{seed}_methods.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    rows = []
    for data in ("fold 9", "hospital"):
        for seed in a.seeds:
            D, (test, x, path, fold, stored) = Data(data, a.arch, seed), places(data, a.arch, seed)
            tau = np.load(OUT / f"{a.arch}_s{seed}" / "thresholds.npy")
            use, old = np.isfinite(tau), pd.read_csv(stored).set_index(["disturbed", "condition", "method"])
            rule = {(m, w): D.rule(m, KINDS, w) for m in MARGINS for w in WAYS}
            for n in ("one", "two"):
                for kind in TWO:
                    z = np.load(path(n, kind))
                    y = disturb(x, kind)[0] if n == "two" else inject(x, kind, fold)[0]
                    keep = ~(test.excluded(z["views"], y).all(axis=0) | (flat_leads(y) > 1))[:, None]
                    for (m, w), f in rule.items():
                        p, q = f(z[MARGINS[m]][:, use] - tau[use])
                        u, v = row(p, q, D.d), row(p & keep, q & keep, D.d)
                        r = {**{c: u[c] for c in COLUMNS}, **{f"{c}_tested": v[c] for c in COLUMNS}}
                        if w == "joint":
                            assert np.allclose([r[c] for c in r], old.loc[(n, kind, m), list(r)].astype(float), atol=1e-9, equal_nan=True), (data, seed, n, kind, m)
                        rows.append(dict(data=data, seed=seed, disturbed=n, condition=kind, method=m, calibration=w, **r))
            print(data, seed, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"two_margins_{a.arch}.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.groupby(["data", "disturbed", "method", "calibration"], sort=False)[[c for c in t if c.startswith(("certified", "wrong"))]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
