"""Second protocol: hypotheses on six data sets that chose nothing, fold 10 of PTB-XL (calibrated on fold 8) and five databases of other hospitals (each calibrated on ECGs of its own).

A value of a data set is the mean over the training seeds; the six values are the sample, limits from the t distribution with five degrees of freedom. So the spread between hospitals and between calibration samples is in the limits.

H1  level          error of the disturbed electrode, any waveform: upper limits of both kinds below 0.065
H2  guarantee      share of the decisions certified whatever one electrode records: lower limits above 0.33 for positive and 0.50 for negative decisions
H3  use            positive decisions certified under the artefacts, all kinds together: more than one view per electrode; more than the output margin that was calibrated on nine of the kinds;
                   at most 0.10 less than the margin after repair that was calibrated on nine of the kinds
H4  new artefacts  under the kinds that no calibration has seen the certificate keeps the level, upper limits below 0.065 for each kind and sign; what the margin after repair does there is reported beside it
Order H1 to H4, each is tested only if the ones before hold.
Usage: second.py --protocol <file> [--arch cnn]      writes second_<arch>.csv, second_sites_<arch>.csv, second_unseen_<arch>.csv and a .json with the SHA-256 of the protocol
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from artefacts import KINDS, UNSEEN
from models import MODELS
from recordings import OUT
from sites import SITES

LEVEL, SHARES, PRICE = 0.065, dict(positive=0.33, negative=0.50), 0.10
SETS = {"ptbxl": "PTB-XL, fold 10"} | {q: q for q in SITES}


def tables(arch, seeds, home=None):
    """level: guaranteed shares and errors over all waveforms; cases: every artefact and method. One row per data set, seed and rule."""
    home, level, cases = home or OUT, [], []
    for s in seeds:
        f = home / f"{arch}_s{s}"
        b, a = pd.read_csv(f / "held_bound.csv"), pd.read_csv(f / "held_artefacts.csv")
        level.append(b[b.electrode == "all"].assign(site="ptbxl", seed=s, calibration="own"))
        cases.append(a.assign(site="ptbxl", seed=s, calibration="own"))
        for q in SITES:
            f = home / "sites" / q
            b, a = pd.read_csv(f / f"level_{arch}_s{s}.csv"), pd.read_csv(f / f"artefacts_{arch}_s{s}.csv")
            level.append(b[b.electrode == "all"].assign(calibration=b.calibration.replace("reader of the site", "own")))
            cases.append(a.assign(calibration=a.calibration.replace("reader of the site", "own")))
    return pd.concat(level), pd.concat(cases)


def limits(v, level=0.95):
    """Mean of the data sets with one-sided lower and upper limits."""
    v = np.asarray(v, float)
    w = student.ppf(level, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - w, v.mean() + w


def hypotheses(level, cases):
    own, c = level[(level.calibration == "own") & (level.rule == "certificate")], cases[cases.calibration == "own"]
    per = own.groupby("site")[["guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"]].mean().loc[list(SETS)]
    mean = lambda kinds, col: c[c.artefact.isin(kinds)].groupby(["site", "method", "artefact"])[col].mean().groupby(["site", "method"]).mean().unstack("method").loc[list(SETS)]
    rows = []

    def add(h, what, v, low=None, up=None):
        m, a, b = limits(v)
        rows.append(dict(hypothesis=h, quantity=what, mean=m, lower=a, upper=b, limit=low if up is None else up, holds=bool(a > low) if up is None else bool(b < up), **{q: x for q, x in zip(SETS, v)}))

    for k in ("positive", "negative"):
        add("H1", f"error, {k} certificates", per[f"wrong_{k}"], up=LEVEL)
    for k in ("positive", "negative"):
        add("H2", f"guaranteed share, {k} decisions", per[f"guaranteed_{k}"], low=SHARES[k])
    p = mean([*KINDS, *UNSEEN], "certified_positive")
    add("H3", "certificate minus one view per electrode", p["certificate"] - p["one view per electrode"], low=0.0)
    add("H3", "certificate minus output margin, nine kinds", p["certificate"] - p["output margin"], low=0.0)
    add("H3", "certificate minus margin after repair, nine kinds", p["certificate"] - p["repaired margin"], low=-PRICE)
    for q in UNSEEN:
        for k in ("positive", "negative"):
            w = c[c.artefact == q].groupby(["site", "method"])[f"wrong_{k}"].mean().unstack("method").loc[list(SETS)]
            add("H4", f"{q}, wrong {k}, certificate", w["certificate"], up=LEVEL)
            for m in ("repaired margin", "output margin", "no protection"):
                a, b, e = limits(w[m])
                rows.append(dict(hypothesis="beside H4", quantity=f"{q}, wrong {k}, {m}", mean=a, lower=b, upper=e, **{x: y for x, y in zip(SETS, w[m])}))
    return pd.DataFrame(rows), per


def _test():
    """Made-up tables with known answers."""
    rng, rows, lev = np.random.default_rng(0), [], []
    for s in range(3):
        for q in SETS:
            lev.append(dict(site=q, seed=s, calibration="own", rule="certificate", guaranteed_positive=0.5 + rng.normal(0, 0.02), guaranteed_negative=0.8, wrong_positive=0.05 + rng.normal(0, 0.003), wrong_negative=0.09))
            rows += [dict(site=q, seed=s, calibration="own", artefact=k, method=m, certified_positive=v, wrong_positive=0.01, wrong_negative=0.02) for k in [*KINDS, *UNSEEN]
                     for m, v in (("certificate", 0.7), ("one view per electrode", 0.4), ("output margin", 0.69 + rng.normal(0, 0.05)), ("repaired margin", 0.75), ("no protection", 0.9))]
    t, _ = hypotheses(pd.DataFrame(lev), pd.DataFrame(rows))
    h = t[t.hypothesis.isin(["H1", "H2", "H3"])].holds.tolist()
    assert h == [True, False, True, True, True, h[5], True] and t[t.hypothesis == "H4"].holds.all() and abs(limits([1, 2, 3])[2] - (2 + 2.919986 / np.sqrt(3))) < 1e-5
    print("test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol")
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        return _test()
    level, cases = tables(a.arch, a.seeds)
    t, per = hypotheses(level, cases)
    t.to_csv(OUT / f"second_{a.arch}.csv", index=False)
    show = ["guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative", "wrong_any"]
    s = level.groupby(["site", "calibration", "rule"], sort=False)[show].mean()
    s.to_csv(OUT / f"second_sites_{a.arch}.csv")
    u = cases[cases.calibration == "own"].groupby(["artefact", "method"], sort=False)[["certified_positive", "certified_negative", "wrong_positive", "wrong_negative"]].mean()
    u.to_csv(OUT / f"second_artefacts_{a.arch}.csv")
    digest = hashlib.sha256(Path(a.protocol).read_bytes()).hexdigest() if a.protocol else None
    (OUT / f"second_{a.arch}.json").write_text(json.dumps(dict(protocol_sha256=digest, read=time.strftime("%Y-%m-%d %H:%M:%S"), seeds=a.seeds), indent=1), encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 400, "display.max_colwidth", 70)
    print("protocol", digest)
    print(t.round(3).to_string(index=False), "\n", s.round(3).to_string(), "\n", u.round(3).to_string())


if __name__ == "__main__":
    main()
