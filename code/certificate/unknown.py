"""Second set of natural repeats, patients that are not in the first set: disturbances whose electrode is not known.

warning   the cart warns about the quality of the ECG and names no lead; clean ECG of the same patient at most 60 min apart
several   the leads that the cart names need more than one electrode: outside the assumption of the certificate
apart     two clean ECGs 11 to 60 min apart; together with the clean pairs of the first set, at most 10 min apart, they give the natural variation at every time gap

Everything is calibrated on the clean ECGs of the first set, natural.Site. Hypotheses on `warning`, positive and negative certificates, both have to hold; the second is tested only if the first holds:
N1  certified statements agree with the repeat as well as the decisions of an undisturbed ECG do: upper one-sided 95 % limits of the excess of "not confirmed" and "missed" below 0.05
N2  they agree better than the decisions of the unprotected classifier: upper limits of both differences below 0
Usage: unknown.py <folder> --seeds 0 1 2 --protocol <file>          unknown.py <folder> --test: the same steps with the development pairs in place of the closed roles
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agreement import count, quality
from methods import compare, difference
from models import MODELS
from natural import MARGIN, OUT, Site, pairs, sealed, store

BINS = [-1, 1, 3, 10, 20, 30, 60]


class Variation:
    """Undisturbed ECGs against their repeats, weighted to the time gaps of the pairs in question."""

    def __init__(self, folder, site, far):
        near, r = pairs(folder, "clean", quiet=True).gap.values, site.ref
        z, h, lam, d, obs, fix, seen = site.role(far)
        distance = pairs(folder, far, quiet=True).gap.values
        self.gap, self.first, self.second = np.r_[near, distance], np.r_[site.first, obs > 0], np.r_[site.second, d]
        a = site.methods(site.h, site.lam, site.observed, site.fixed, alarm=site.seen)[0]
        b = site.methods(h, lam, obs, fix, alarm=seen)[0]
        self.rule = {m: [np.r_[u, v] for u, v in zip(a[m], b[m])] for m in a}
        self.rule_gap, self.rule_repeat = np.r_[near[r], distance], np.r_[site.again, d]

    @staticmethod
    def weight(have, want):
        cut = lambda g: np.clip(np.digitize(g, BINS, right=True), 1, len(BINS) - 1)
        share = lambda g: np.bincount(cut(g), minlength=len(BINS)) / len(g)
        a, b = share(have), share(want)
        assert (a[b > 0] > 0).all(), "time gap without a clean pair"
        return (b / np.maximum(a, 1e-12))[cut(have)]


def reading(folder, role, site, V):
    """One row per method and group of pairs; hypotheses for the certificate on all pairs."""
    z, h, lam, d, obs, fix, seen = site.role(role)
    s = pairs(folder, role, quiet=True)
    assert (s["pair"].values == z["pair"]).all()
    res, gap, rows, tests = site.methods(h, lam, obs, fix, alarm=seen)[0], s.gap.values, [], []
    groups = {"all": np.ones(len(d), bool), "at most 10 min": gap <= 10, "11 to 60 min": gap > 10, "alarm of the fault decoder": seen, "no alarm": ~seen, "repeat afterwards": s.after.values.astype(bool)}
    if "needed" in s:
        groups |= {f"{q} electrodes": s.needed.values == q for q in np.unique(s.needed) if q > 1}
    for g, w in groups.items():
        if w.sum() < 20:
            continue
        natural = quality(V.first, ~V.first, V.second, V.weight(V.gap, gap[w]))
        own, bare = V.weight(V.rule_gap, gap[w]), quality(res["no protection"][0][w], res["no protection"][1][w], d[w])
        rows.append(dict(role=role, group=g, method="undisturbed ECG, every decision stated", pairs=int(w.sum()), findings=int(d[w].sum()), **{q: v[0] for q, v in natural.items()}))
        for m, (p, n) in res.items():
            p, n, e = p[w], n[w], d[w]
            q, same, line = quality(p, n, e), quality(*V.rule[m], V.rule_repeat, own), dict(role=role, group=g, method=m, pairs=int(w.sum()), findings=int(e.sum()))
            for name, v in q.items():
                line[name], line[name + "_error"] = v[0], 1.96 * np.sqrt((v[1] ** 2).sum())
            for name in ("not_confirmed", "missed"):
                line[f"up_{name}_undisturbed"], line[f"up_{name}_unprotected"] = compare(q[name], natural[name])[3], compare(q[name], bare[name], paired=True)[3]
                line[f"clean_{name}"], line[f"up_{name}_same_rule"] = same[name][0], compare(q[name], same[name])[3]
                if g == "all" and m == "certificate":
                    for h_, (a, b, paired, limit) in {"N1": (q[name], natural[name], False, MARGIN), "N2": (q[name], bare[name], True, 0.0)}.items():
                        x = compare(a, b, paired=paired, limit=limit)
                        tests.append(dict(role=role, hypothesis=h_, quantity=name, certificate=x[0], reference=x[1], difference=x[2], upper=x[3], limit=x[4], holds=x[3] < x[4]))
            still = ~p & ~n
            line |= dict(open_per_ecg=still.sum() / len(e), complete=(~still.any(axis=1)).mean(), stated_per_ecg=(p | n).sum() / len(e), contradicted_per_ecg=((p & ~e) | (n & e)).sum() / len(e))
            rows.append(line)
    a, extra = quality(*res["certificate"], d), []
    for m in ("one view per electrode", "output margin", "repaired margin"):
        b = quality(*res[m], d)
        extra += [dict(role=role, quantity=q, against=m, certificate=a[q][0], other=b[q][0], **difference(a[q], b[q])) for q in a]
    return pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    roles, far = (["develop"], "develop") if a.test else (["warning", "several"], "apart")
    for r in roles:
        sealed(r, a.protocol)
    parts = {}
    for seed in a.seeds:
        site = Site(a.folder, a.arch, seed)
        V = Variation(a.folder, site, far)
        for r in roles:
            for q, t in zip(("table", "hypotheses", "paired"), reading(a.folder, r, site, V)):
                parts.setdefault(q, []).append(t.assign(seed=seed))
    parts = {q: pd.concat(t) for q, t in parts.items()}
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400)
    if not a.test:
        store(f"unknown_{a.arch}", a.protocol, dict(seeds=a.seeds), **parts)
    print(parts["hypotheses"].round(4).to_string(index=False))
    t = parts["table"]
    print(t[["role", "group", "method", "pairs", "findings", "certified_positive", "certified_negative", "not_confirmed", "clean_not_confirmed", "up_not_confirmed_same_rule", "missed", "clean_missed", "up_missed_same_rule", "open_per_ecg", "complete", "contradicted_per_ecg"]]
          .groupby(["role", "group", "method"], sort=False).mean().round(3).to_string())
    print(parts["paired"].groupby(["role", "quantity", "against"], sort=False).mean(numeric_only=True).drop(columns="seed").round(4).to_string())


if __name__ == "__main__":
    main()
