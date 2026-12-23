"""Critical values within age groups. The level is an average over the recordings that the calibration stands for and fails for the oldest patients; a rank rule applied within each group restores it there, at the price of
fewer calibration recordings per group. Everything else is the frozen rule. Development data: PTB-XL, fold 9, critical values from half of fold 8. Closed data (post hoc, after the second protocol): the six sets.
Usage: by_age.py test [--seeds 0 1 2]; by_age.py held --protocol <file>      writes results/certificate/by_age_<part>_<arch>.csv
"""
import argparse

import numpy as np
import pandas as pd

from certificate import Certificate, evidence
from models import MODELS
from reader import Reader
from recordings import OUT, PROCESSED, PTBXL, PTBXL_DIR, TRAIN_SOURCE
from sites import SITES, Local, selection
from study import Fitted, bound, folder, sealed

GROUPS = {"below 50": (0, 50), "50 to 64": (50, 65), "65 to 79": (65, 80), "80 and above": (80, 301)}
SHOW = ["guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"]
LEAST = 40                                                          # calibration recordings and recordings read per group


def ages(d, index):
    ids = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet", columns=["record"]).record.astype(int).values[index]
    return pd.read_csv(PTBXL_DIR / "ptbxl_database.csv").set_index("ecg_id").loc[ids].age.values.astype(float)


def ptbxl(arch, seed, d, part):
    f = folder(arch, seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    return (F.h, F.lam, F.d), F.test(f / "arrays", "clean", part)[:3], F.methods.C, ages(d, d.parts["fold8"][~d.in_a]), ages(d, d.parts[part])


def site(name, arch, seed):
    L, s = Local(name, arch, seed), selection(name)
    r, M = L.ways()["reader of the site"]
    take, age = lambda q: (r(L.H[:, q]), L.lam[:, q], L.d[q]), pd.to_numeric(s.age, errors="coerce").values
    assert len(s) == L.ref.stop
    return take(L.crit), take(L.ref), M.C, age[L.crit], age[L.ref]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["test", "held"])
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    if a.part == "held":
        sealed("held", a.protocol)
    d, rows = PTBXL(), []
    for s in a.seeds:
        for name in ("ptbxl", *(SITES if a.part == "held" else ())):
            cal, ref, C, u, v = ptbxl(a.arch, s, d, a.part) if name == "ptbxl" else site(name, a.arch, s)
            assert len(u) == cal[0].shape[1] and len(v) == ref[0].shape[1]
            kept = []
            for g, (lo, hi) in GROUPS.items():
                p, q = (u >= lo) & (u < hi), (v >= lo) & (v < hi)
                if min(p.sum(), q.sum()) < LEAST:
                    continue
                own = Certificate(*(x[:, p] if x.ndim == 3 else x[p] for x in cal))
                for way, D in (("one set of critical values", C), ("critical values of the age group", own)):
                    b = bound(D, ref[0][:, q], ref[1][:, q], ref[2][q])
                    rows.append(dict(site=name, seed=s, group=g, calibration=int(p.sum()), recordings=int(q.sum()), way=way, **b[b.electrode == "all"][SHOW].iloc[0].to_dict()))
                kept.append(int(q.sum()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"by_age_{a.part}_{a.arch}.csv", index=False)
    pd.set_option("display.width", 220)
    m = t.groupby(["group", "way", "site"], sort=False).mean(numeric_only=True).drop(columns="seed")
    print(m.round(3).to_string(), "\n", m.groupby(["group", "way"], sort=False).mean().round(3).to_string())


if __name__ == "__main__":
    main()
