"""Further readings of the PTB-XL study from the stored outputs, minutes: sex and age groups, decisions against the diagnoses of the cardiologists, level that holds for 95 % of the calibration samples.

groups.csv      certified shares and wrong certificates per group, all artefacts of study.py together, limits over recordings
diagnoses.csv   stated decisions against the diagnosis, clean recording, unprotected and certified: precision, diagnoses stated as present and as absent
strict.csv      certificate with the rank that keeps the level at alpha for 95 % of the calibration samples instead of on average
reference.csv   reference value per disturbed electrode: power of the reader when only two suspects remain, per label at the level of Theorem 3 and with one critical value for all labels. The reader stands in for the
                unknown density ratio, a better one would raise the value: it is no limit for other procedures
Usage: further.py --arch cnn --seed 0
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import beta

from artefacts import KINDS
from certificate import Certificate, critical, needed
from geometry import ELECTRODES, OTHER, PAIR
from methods import share
from models import MODELS
from reader import Reader
from recordings import PROCESSED, PTBXL, PTBXL_DIR, TRAIN_SOURCE
from study import Fitted, folder


def strict_rank(n, alpha=0.05, confidence=0.95):
    """Largest number of calibration recordings above the critical value, the new one counted, for which the level Beta(k, n + 1 - k) stays below alpha with the given confidence."""
    k = np.arange(1, int(alpha * (n + 1)) + 1)
    return int(k[beta.cdf(alpha, k, n + 1 - k) >= confidence].max())


def reference(F, h0, d0, allowed):
    """Two suspects left, disturbed electrode F: smallest power over S of the test on the view without S and F. A positive certificate for label l may be wrong in a share alpha of all recordings, hence the level
    alpha / P(D_l = 0) of the theorem; the same count is allowed among the calibration recordings. theorem: critical value and worst S for each label; one: a single critical value for all labels."""
    rows = []
    for q, e in enumerate(ELECTRODES):
        r = dict(electrode=e)
        for name, sign, d, c in (("positive", 1, d0, F.d), ("negative", -1, ~d0, ~F.d)):
            power, one = [], []
            for s in OTHER[q]:
                t, u = sign * h0[PAIR[s, q]], sign * F.h[PAIR[s, q]]
                power.append([((t[:, l] >= critical(u[~c[:, l], l], allowed)) & d[:, l]).sum() for l in range(d.shape[1])])
                one.append(((t >= critical(needed(u, ~c), allowed)) & d).sum())
            r[f"per_label_{name}"], r[f"one_{name}"] = np.min(power, axis=0).sum() / d.sum(), min(one) / d.sum()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0, d, f = time.time(), PTBXL(), folder(a.arch, a.seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    found = [q for q in KINDS if (f / "arrays" / f"test_{q}.npz").exists()]
    lab, n = d.labels[d.parts["test"]][:, F.use], len(d.parts["test"])
    ids = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet", columns=["record"]).record.astype(int).values[d.parts["test"]]
    who = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv").set_index("ecg_id").loc[ids]
    age, sex = who.age.values, who.sex.values
    groups = {"all": np.ones(n, bool), "men": sex == 0, "women": sex == 1, "below 50 years": age < 50, "50 to 64 years": (age >= 50) & (age < 65), "65 to 79 years": (age >= 65) & (age < 80), "80 years and above": age >= 80}

    z = {q: F.test(f / "arrays", q) for q in ["clean", *found]}
    res = {q: F.methods(*z[q][:2], z[q][3], z[q][4], None if q == "clean" else z[q][5], F.alarm(f / "arrays", q))[0] for q in z}
    d0, unit = z["clean"][2], np.tile(np.arange(n), len(found))
    pool = lambda m, i: np.concatenate([res[q][m][i] for q in found])
    dd, rows = np.tile(d0, (len(found), 1)), []
    for g, keep in groups.items():
        k = np.tile(keep, len(found))
        for m in ("certificate", "one view per electrode", "repaired margin", "no protection"):
            p, s = pool(m, 0)[k], pool(m, 1)[k]
            r = dict(group=g, recordings=int(keep.sum()), findings=int(d0[keep].sum()), method=m)
            some = lambda q: q.any(axis=1, keepdims=True)
            for name, u, v in (("certified_positive", p & dd[k], dd[k]), ("certified_negative", s & ~dd[k], ~dd[k]), ("wrong_positive", some(p & ~dd[k]), np.ones((k.sum(), 1))), ("wrong_negative", some(s & dd[k]), np.ones((k.sum(), 1)))):
                r[name], r[name + "_low"], r[name + "_up"] = share(u, v, unit[k])
            rows.append(r)
    g = pd.DataFrame(rows)
    g.to_csv(f / "groups.csv", index=False)

    rows = []
    for name, m, which in (("clean recording, unchanged classifier", "no protection", ["clean"]), ("disturbed, unchanged classifier", "no protection", found), ("disturbed, certificate", "certificate", found), ("disturbed, one view per electrode", "one view per electrode", found), ("disturbed, output margin", "output margin", found), ("disturbed, margin after repair", "repaired margin", found)):
        p, s = (np.concatenate([res[q][m][i] for q in which]) for i in (0, 1))
        y, u = np.tile(lab, (len(which), 1)), np.tile(np.arange(n), len(which))
        r = dict(decisions=name)
        for c, num, den in (("precision", p & y, p), ("negative_predictive_value", s & ~y, s), ("diagnoses_stated_present", p & y, y), ("diagnoses_stated_absent", s & y, y), ("stated", p | s, np.ones(p.shape))):
            r[c], r[c + "_low"], r[c + "_up"] = share(num, den, u)
        rows.append(r)
    y = pd.DataFrame(rows)
    y.to_csv(f / "diagnoses.csv", index=False)

    k, rows = strict_rank(len(F.d)), []
    for name, alpha in (("average over calibration samples", 0.05), ("95 % of the calibration samples", k / (len(F.d) + 1))):
        C = Certificate(F.h, F.lam, F.d, alpha=alpha)
        gp, gn = C.guaranteed(*z["clean"][:2])
        rp, rn = C.refuted(*z["clean"][:2])
        c = {q: C.issue(*z[q][:2]) for q in found}
        rows.append(dict(level=name, rank=int(round(alpha * (len(F.d) + 1))) if name[0] == "9" else int(alpha * (len(F.d) + 1)), guaranteed_positive=np.mean([(q & d0).sum() for q in gp]) / d0.sum(), guaranteed_negative=np.mean([(q & ~d0).sum() for q in gn]) / (~d0).sum(),
                         certified_positive=np.mean([(p & d0).sum() for p, _ in c.values()]) / d0.sum(), certified_negative=np.mean([(s & ~d0).sum() for _, s in c.values()]) / (~d0).sum(),
                         largest_wrong_positive=np.mean([(q & ~d0).any(axis=1).mean() for q in rp]), largest_wrong_negative=np.mean([(q & d0).any(axis=1).mean() for q in rn])))
    s = pd.DataFrame(rows)
    s.to_csv(f / "strict.csv", index=False)
    b = reference(F, z["clean"][0], d0, F.methods.C.allowed)
    b.to_csv(f / "reference.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 40)
    print(b.round(3).to_string(index=False), "\n", b.drop(columns="electrode").mean().round(3).to_string())
    print(g.round(3).to_string(index=False), "\n", y.round(3).to_string(index=False), "\n", s.round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    assert strict_rank(764) == 29 and strict_rank(786) == 30
    main()
