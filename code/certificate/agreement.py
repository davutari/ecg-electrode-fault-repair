"""Natural repeats, all methods side by side. Everything here is computed after the frozen reading and selects nothing.

table      certified shares, agreement with the repeat, H1 to H3 of the protocol for every method, and the same rule applied to the clean pairs: the fair reference of a rule that abstains
           per 100 ECGs: statements that the repeat confirms and contradicts, decisions left open. break_even: open decisions that one contradicted statement must be worth before the method costs less than no protection
equal      not confirmed and missed at equal certified shares: every other method is shifted until it certifies as much as the certificate; limits from a bootstrap over pairs that repeats the shift
curves     agreement against certified share, every method calibrated at levels from 0.005 to 0.4
strata     by the size of the disturbance, measured without the fault decoder, by its alarm, time gap, electrode group and lost samples
paired     certificate minus the other methods on the same pairs, limits over patients, p-values after Holm
premise    the hypothesis of the named electrode on the disturbed patients and on the clean pairs, and its error on the clean repeats of the disturbed patients
suspects   electrodes that could not be excluded, against chance and the first guesses of the fault decoder

Size of the disturbance: RMS of the potential at the named electrode that the other electrodes do not explain linearly, disturbed ECG over repeat. "strong": above the 95 % point of the clean pairs.
Usage: agreement.py <folder> --role develop --seeds 0 1 2 [--first] [--protocol <file>]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from certificate import evidence
from geometry import A, ELECTRODES
from methods import compare, difference, holm, ratio, row
from models import MODELS
from natural import GAPS, OUT, pairs, part, read, sealed
from repair_noise import repair_matrices
from study import COV, RIVALS, bound, suspects

LEVELS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
count = lambda q: q.sum(axis=1)


def unexplained(x, k, cov):
    """RMS of the potential at electrode k that the other electrodes do not explain linearly, (n,); x (n, 8, T) in mV."""
    r, out = repair_matrices(cov), np.empty(len(x))
    for e in range(9):
        i = np.flatnonzero(k == e)
        if len(i):
            y = np.asarray(x[i], np.float64)
            y = y - y.mean(axis=2, keepdims=True)
            w = A[:, e] / (A[:, e] ** 2).sum()
            out[i] = np.einsum("l,nlt->nt", w @ (np.eye(8) - r[e]), y).std(axis=1)
    return out


def quality(p, n, d, w=1.0):
    """Shares with influence values: findings of the repeat certified, absences certified, statements the repeat does not confirm, findings of the repeat that were excluded."""
    return dict(certified_positive=ratio(count(p & d), count(d), w), certified_negative=ratio(count(n & ~d), count(~d), w), not_confirmed=ratio(count(p & ~d), count(p), w), missed=ratio(count(n & d), count(d), w))


def table(o, gap, weight):
    """One row per method. up_*: upper one-sided 95 % limits."""
    site, d, res, rows = o["site"], o["d"], o["res"], []
    w = site.like(gap)
    r = w[site.ref]
    clean = site.methods(site.h, site.lam, site.observed, site.fixed, alarm=site.seen)[0]
    natural = quality(site.first, ~site.first, site.second, w)      # an undisturbed ECG against its repeat, every decision stated
    for m, (p, n) in res.items():
        q, line = quality(p, n, d), dict(method=m)
        same = quality(*clean[m], site.again, r) if m in clean else None
        for name, v in q.items():
            line[name], line[name + "_error"] = v[0], 1.96 * np.sqrt((v[1] ** 2).sum())
        for name in ("not_confirmed", "missed"):
            line[f"H1_up_{name}"] = compare(q[name], natural[name])[3]
            line[f"H3_up_{name}"] = compare(q[name], quality(*res["no protection"], d)[name], paired=True)[3]
            if same:
                x = compare(q[name], same[name])
                line[f"clean_{name}"], line[f"excess_{name}"], line[f"up_{name}"] = x[1], x[2], x[3]
        still = ~p & ~n
        n100 = 100 / len(d)
        line |= dict(present_confirmed=(p & d).sum() * n100, present_contradicted=(p & ~d).sum() * n100, absent_confirmed=(n & ~d).sum() * n100, absent_contradicted=(n & d).sum() * n100, open=still.sum() * n100,
                     complete=100 * (~still.any(axis=1)).mean())
        u, v = res["no protection"]
        avoided = ((u & ~d).sum() + (v & d).sum() - (p & ~d).sum() - (n & d).sum()) * n100
        line["break_even"] = line["open"] / avoided if avoided > 0 else np.nan
        rows.append(line)
    a, b = site.first, site.second
    rows.append(dict(method="undisturbed ECG, every decision stated", **{k: v[0] for k, v in natural.items()}, present_confirmed=100 * np.average(count(a & b), weights=w), present_contradicted=100 * np.average(count(a & ~b), weights=w),
                     absent_confirmed=100 * np.average(count(~a & ~b), weights=w), absent_contradicted=100 * np.average(count(~a & b), weights=w), open=0.0, complete=100.0))
    return pd.DataFrame(rows)


def scores(o):
    """Method -> distance of every decision from its critical value, positive and negative statements; a statement is made at 0."""
    M, z = o["site"].methods, o["z"]
    h, lam = o["site"].reader(z["H"]), evidence(z["views"])
    out = {q: [(t - c[:, None]).min(axis=0) for t, c in zip(C.statistics(h, lam), (C.c_positive, C.c_negative))] for q, C in M.rules.items() if q in ("certificate", *RIVALS)}
    for name, key, kinds in (("output margin", "observed", M.kinds), ("repaired margin", "fixed", M.kinds), ("output margin, one artefact", "observed", ["em_-6"]), ("repaired margin, one artefact", "fixed", ["em_-6"])):
        off, slope, cp, cn = M.margin(name.split(",")[0], kinds)
        x = off + slope * o["site"].cut(z[key])
        out[name] = [x - cp, -x - cn]
    return out


def equal(o, draws=1000):
    """Agreement with the repeat at the certified share of the certificate. Positive statements: share of the repeat's findings that is certified, statements not confirmed. Negative: absences certified, findings excluded."""
    d, all_scores, rng, rows = o["d"], scores(o), np.random.default_rng(11), []
    n, L = d.shape
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)])
    for side, right in ((0, d), (1, ~d)):
        def at(score, want):
            """Statements in order of their score, weighted sums up to the wanted share of right ones; want: (draws + 1,)."""
            i = np.argsort(-score, axis=None, kind="stable")
            rec, good, out = i // L, right.ravel()[i], np.empty(len(w))
            for b, v in enumerate(w):
                g, e = np.cumsum(v[rec] * good), np.cumsum(v[rec] * ~good)
                k = min(np.searchsorted(g, want[b] * g[-1] - 1e-9), len(g) - 1)
                out[b] = e[k] / max(g[k] + e[k], 1e-9) if side == 0 else e[k] / max((v[:, None] * d).sum(), 1e-9)
            return out
        mine = all_scores["certificate"][side]
        want = np.array([(v[:, None] * ((mine >= 0) & right)).sum() / (v[:, None] * right).sum() for v in w])
        base = at(mine, want)
        for m, q in all_scores.items():
            if m != "certificate":
                x = at(q[side], want)
                diff = base - x
                rows.append(dict(quantity=("not_confirmed", "missed")[side], against=m, certified_share=want[0], certificate=base[0], other=x[0], difference=diff[0], low=np.quantile(diff[1:], 0.025), up=np.quantile(diff[1:], 0.975)))
    return pd.DataFrame(rows)


def label_matched(site, p, gap):
    """Findings of an undisturbed ECG that its repeat does not confirm, with the labels of the certified findings p."""
    g = site.like(gap)[:, None]
    lost = (g * (site.first & ~site.second)).sum(axis=0) / np.maximum((g * site.first).sum(axis=0), 1e-9)
    return float((lost * p.sum(axis=0)).sum() / p.sum())


def paired(o, name):
    d, res = o["d"], o["res"]
    mine, rows = quality(*res["certificate"], d), []
    for m in [*RIVALS, "output margin, one artefact", "repaired margin, one artefact"]:
        other = quality(*res[m], d)
        rows += [dict(pairs=name, quantity=q, against=m, certificate=mine[q][0], other=other[q][0], **difference(mine[q], other[q])) for q in mine]
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def strata(o, size, limit, meta):
    d, res, k, gap = o["d"], o["res"], o["k"], o["pairs"].gap.values
    groups = [("all", np.ones(len(d), bool)), ("strong", size > limit), ("not strong", size <= limit), ("alarm of the fault decoder", o["seen"]), ("no alarm", ~o["seen"])]
    groups += [(f"gap {lo} to {hi} min", (gap >= lo) & (gap <= hi)) for lo, hi in ((0, 1), (2, 10), (11, 60)) if ((gap >= lo) & (gap <= hi)).sum() >= 20]
    groups += [("limb electrode", k < 3), ("limb electrode, lead I, II or III named alone", (k < 3) & o["pairs"].leads.isin(["I", "II", "III"]).values), ("limb electrode, unambiguous", (k < 3) & ~o["pairs"].leads.isin(["I", "II", "III"]).values), ("precordial electrode", k >= 3)]
    groups += [("samples lost", meta.lost.values > 0), ("no sample lost", meta.lost.values == 0), ("repeat recorded first", ~o["pairs"].after.values.astype(bool))]
    rows = []
    for g, w in groups:
        for m in ("certificate", *RIVALS, "no protection") if w.sum() >= 15 else ():
            q = quality(res[m][0][w], res[m][1][w], d[w])
            rows.append(dict(group=g, method=m, pairs=int(w.sum()), findings=int(d[w].sum()), **{a: v[0] for a, v in q.items()}, **{a + "_error": 1.96 * np.sqrt((v[1] ** 2).sum()) for a, v in q.items()}))
    t = pd.DataFrame(rows)
    extra = []
    for g in ("strong", "not strong", "alarm of the fault decoder", "no alarm"):
        w = dict(groups)[g]
        a, b = quality(res["certificate"][0][w], res["certificate"][1][w], d[w]), quality(res["one view per electrode"][0][w], res["one view per electrode"][1][w], d[w])
        extra += [dict(group=g, quantity=q, against="one view per electrode", **difference(a[q], b[q])) for q in a]
    return t, pd.DataFrame(extra)


def premise(o, folder, role, tag):
    """The hypothesis of the named electrode uses only what the artefact does not reach."""
    site, d, k, i = o["site"], o["d"], o["k"], np.arange(len(o["d"]))
    weight, C = np.bincount(k, minlength=9) / len(k), site.methods.C
    (cp, cn), _ = site.limits(weight)
    w, rows = site.like(o["pairs"].gap.values)[site.ref], []
    for kind, r, wrong, clean in (("positive", o["rp"], ~d, cp), ("negative", o["rn"], d, cn)):
        a, b = ratio((r[k, i] & wrong).any(axis=1)), ratio(clean, None, w)
        rows.append(dict(kind=kind, reading="refuted against the repeat, disturbed ECGs and clean pairs", here=a[0], clean=b[0], **difference(a, b, paired=False)))
    f = folder / f"repeat-{role}_{tag}.npz"
    if f.exists():                                                  # the clean repeats of the disturbed patients, target the decision on the same ECG: exact for every artefact
        z = np.load(f)
        assert (z["pair"] == o["pairs"]["pair"].values).all()
        h, lam, e = site.reader(z["H"]), evidence(z["views"]), site.cut(z["margin"]) > 0
        (rp, rn), (qp, qn) = C.refuted(h, lam), C.refuted(site.h, site.lam)
        named, over = lambda q: q[k, i], lambda q: np.einsum("f,fn->n", weight, q)
        for kind, r, q, x, y in (("positive", rp, qp, ~e, ~site.d), ("negative", rn, qn, e, site.d)):
            a, b = ratio(named((r & x).any(axis=2))), ratio(over((q & y).any(axis=2)))
            rows.append(dict(kind=kind, reading="error of the named electrode, clean repeats of the disturbed patients and reference ECGs", here=a[0], clean=b[0], **difference(a, b, paired=False)))
            a, b = ratio((r & x).any(axis=2).any(axis=0)), ratio((q & y).any(axis=2).any(axis=0))
            rows.append(dict(kind=kind, reading="error if the electrode may be chosen with knowledge of the recording", here=a[0], clean=b[0], **difference(a, b, paired=False)))
        g = bound(C, h, lam, e)
        for kind in ("positive", "negative"):
            for q in ("guaranteed", "wrong"):
                v = g[g.electrode == "all"][[f"{q}_{kind}", f"{q}_{kind}_low", f"{q}_{kind}_up"]].values[0]
                rows.append(dict(kind=kind, reading=f"{q}, electrode drawn at random, clean repeats of the disturbed patients", here=v[0], low=v[1], up=v[2]))
    return pd.DataFrame(rows)


def curves(o, levels=LEVELS):
    site, z, rows = o["site"], o["z"], []
    h, lam, obs, fix = site.reader(z["H"]), evidence(z["views"]), site.cut(z["observed"]), site.cut(z["fixed"])
    for a in levels:
        res = site.at(a)(h, lam, obs, fix)[0]
        rows += [dict(alpha=a, method=m, **{q: v[0] for q, v in quality(*res[m], o["d"]).items()}) for m in ("certificate", *RIVALS)]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--role", default="develop")
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--first", action="store_true", help="statistic of the first protocol")
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed(a.role, a.protocol)
    kw, cov, parts = dict(m=2.0, M=2.0, nothing=False) if a.first else {}, np.load(COV), {}
    X, meta = np.load(a.folder / "X.npy", mmap_mode="r"), pd.read_csv(a.folder / "meta.csv")
    for seed in a.seeds:
        o = read(a.folder, a.role, a.arch, seed, quiet=True, **kw)[-1]
        s, k, site, n = o["pairs"], o["k"], o["site"], len(o["d"])
        gap, weight = s.gap.values, np.bincount(k, minlength=9) / n
        size = unexplained(X[s.i.values], k, cov) / unexplained(X[s.j.values], k, cov)
        c = pairs(a.folder, "clean", quiet=True).iloc[part(len(pairs(a.folder, "clean", quiet=True)), "reference")]
        e = np.random.default_rng(5).choice(9, len(c), p=weight)
        limit = float(np.quantile(unexplained(X[c.i.values], e, cov) / unexplained(X[c.j.values], e, cov), 0.95))
        groups, extra = strata(o, size, limit, meta.iloc[s.i.values])
        g = pd.DataFrame([dict(suspects(*o["res"]["certificate"], o["rp"], o["rn"], o["d"], k, o["z"]["alarm"]))])
        info = pd.DataFrame([dict(pairs=n, findings=int(o["d"].sum()), strong=int((size > limit).sum()), size_limit=limit, size_median=float(np.median(size)), size_q1=float(np.quantile(size, 0.25)), size_q3=float(np.quantile(size, 0.75)),
                                  alarms=o["seen"].mean(), alarms_strong=o["seen"][size > limit].mean(), label_matched=label_matched(site, o["res"]["certificate"][0], gap))])
        new = dict(table=table(o, gap, weight), equal=equal(o), curves=curves(o), strata=groups, strata_paired=extra, paired=paired(o, a.role), premise=premise(o, a.folder, a.role, site.tag), suspects=g, info=info)
        for q, t in new.items():
            parts.setdefault(q, []).append(t.assign(seed=seed))
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 400)
    f = OUT / "natural"
    f.mkdir(parents=True, exist_ok=True)
    for q, t in parts.items():
        t = pd.concat(t)
        t.to_csv(f / f"agreement_{a.role}_{a.arch}{'_first' if a.first else ''}_{q}.csv", index=False)
        key = [c for c in ("alpha", "group", "quantity", "against", "kind", "reading", "method") if c in t]
        if key:
            t = t.groupby(key, sort=False, dropna=False).mean(numeric_only=True).drop(columns="seed").reset_index()
        print(f"\n{q}, mean of seeds {a.seeds}\n" + t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
