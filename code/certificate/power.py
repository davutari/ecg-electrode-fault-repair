"""Power of the hypotheses on natural repeats at the size, electrodes and time gaps of the role `confirm`; from the metadata of that role only, no output of a model on it is read.

Population 1: the development pairs, real disturbances, 11 to 60 min apart.   Population 2: clean reference ECGs with an injected artefact, repeat at most 10 min apart, i.e. the assumptions hold.
Usage: power.py <folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from artefacts import KINDS
from geometry import ELECTRODES
from natural import clean_side, hypotheses, read

folder, rng, runs = Path(sys.argv[1]), np.random.default_rng(3), 400
s = pd.read_csv(folder / "selection.csv", dtype={"subject": str}, keep_default_na=False)
s = s[s.role == "confirm"]
gap, weight = s.gap.values, np.bincount(s.electrode.map(ELECTRODES.index), minlength=9) / len(s)
o = read(folder, "develop", quiet=True)[-1]
site, rows = o["site"], []
like, side = site.like(gap)[site.ref], clean_side(site, gap, weight)


def power(name, res, d, k, seen, w):
    w = w * (weight / np.maximum(np.bincount(k, w, minlength=9) / w.sum(), 1e-12))[k]               # electrodes as in `confirm`
    out = []
    for _ in range(runs):
        i = rng.choice(len(d), len(s), p=w / w.sum())
        out.append(hypotheses({q: (a[i], b[i]) for q, (a, b) in res.items()}, d[i], seen[i], side))
    t = out[0][["hypothesis", "certificates"]].copy()
    t["difference"], t["power"] = np.mean([q.difference.values for q in out], axis=0), np.mean([q.holds.values for q in out], axis=0)
    rows.append(t.assign(population=name))


power("development pairs", o["res"], o["d"], o["k"], o["seen"], np.ones(len(o["d"])))
for name in KINDS:
    if (folder / f"reference-{name}_{site.tag}.npz").exists():
        z, h, lam, _, obs, fix, seen = site.role(f"reference-{name}")
        power(name, site.methods(h, lam, obs, fix, z["k"])[0], site.again, z["k"], seen, like)
t = pd.concat(rows)
order = list(dict.fromkeys(t.population))
for q in ("difference", "power"):
    print(q + "\n" + t.pivot(index=["hypothesis", "certificates"], columns="population", values=q)[order].round(3).to_string())
