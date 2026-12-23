"""The readings of the second protocol label by label: what sinus rhythm contributes to the shares and what holds for the other findings.

Asked for in the second round of the internal review, after all data had been read: descriptive, nothing is chosen and no verdict of the protocol changes. Rules, calibration and arrays are those of the protocol.
counts  <data> --seed 0 --protocol <file>    results/certificate/by_label/<data>_<arch>_s<seed>.csv: statements per artefact, rule and label, and the guaranteed ones; data: fold9, ptbxl (fold 10) or a site
tables  --seeds 0 1 2                        second_by_label_<arch>.csv: H2 and H3 for all labels together, without sinus rhythm and as mean over the labels, limits of the protocol
                                             labels_sites_<arch>.csv: label by label, the five databases of other hospitals
pairs   --folder <folder> --protocol <file>  natural/by_label_pairs_<arch>.csv: statements against the repeat, with and without sinus rhythm; means over the seeds with limits over patients
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from artefacts import KINDS, UNSEEN
from certificate import evidence
from library import MARGINS, each_kind
from methods import compare, ratio
from models import MODELS
from reader import Reader
from recordings import OUT, PTBXL
from second import limits
from sites import SITES, Local
from study import Fitted, sealed

EACH = {f"{m}, each kind": m for m in MARGINS}                     # the margins calibrated for each kind, library.py
RULES = ["certificate", "without evidence term", "one view per electrode", "output margin", "repaired margin", *EACH, "no protection"]
ALL, RHYTHM, FEW, HOME = [*KINDS, *UNSEEN], "NSR", 20, OUT / "by_label"


def counts(data, arch, seed):
    t0, D = time.time(), PTBXL()
    classes = np.array(D.classes)[np.isfinite(np.load(OUT / f"{arch}_s{seed}" / "thresholds.npy"))]
    if data in SITES:
        L = Local(data, arch, seed)
        (r, M), f = L.ways()["reader of the site"], L.f
        h, lam, d = r(L.H[:, L.ref]), L.lam[:, L.ref], L.d[L.ref]

        def one(name):
            z = np.load(f / f"{name}_{L.tag}.npz")
            return r(z["H"]), evidence(z["views"]), L.cut(z["observed"]), L.cut(z["fixed"])
    else:
        f, part = OUT / f"{arch}_s{seed}", "test" if data == "fold9" else "held"
        F = Fitted(f / "arrays", D, reader=Reader.load(f / "reader.npz"))
        M, (h, lam, d) = F.methods, F.test(f / "arrays", "clean", part)[:3]

        def one(name):
            a, b, _, obs, fix, _ = F.test(f / "arrays", name, part)
            return a, b, obs, fix
    rows, rest = [], classes != RHYTHM
    gp, gn = M.C.guaranteed(h, lam)
    rp, rn = M.C.refuted(h, lam)
    base = dict(data=data, seed=seed, recordings=len(d))
    for j, c in enumerate(classes):
        rows.append(dict(**base, artefact="any waveform", rule="certificate", label=c, positive=int(d[:, j].sum()), right_positive=(gp & d)[:, :, j].sum() / 9, right_negative=(gn & ~d)[:, :, j].sum() / 9,
                         wrong_positive=(rp & ~d)[:, :, j].sum() / 9, wrong_negative=(rn & d)[:, :, j].sum() / 9))
    for name in ALL:
        x = one(name)
        out = M(*x)[0] | {q: each_kind(M, m, x[2 if m == "output margin" else 3]) for q, m in EACH.items()}
        for m in RULES:
            p, n = out[m]
            for j, c in enumerate(classes):
                rows.append(dict(**base, artefact=name, rule=m, label=c, positive=int(d[:, j].sum()), right_positive=int((p & d)[:, j].sum()), right_negative=int((n & ~d)[:, j].sum()), wrong_positive=int((p & ~d)[:, j].sum()), wrong_negative=int((n & d)[:, j].sum())))
            for c, w in (("recordings, any label", np.ones(len(classes), bool)), ("recordings, any label but sinus rhythm", rest)):
                rows.append(dict(**base, artefact=name, rule=m, label=c, wrong_positive=int((p & ~d)[:, w].any(axis=1).sum()), wrong_negative=int((n & d)[:, w].any(axis=1).sum())))
    HOME.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HOME / f"{data}_{arch}_s{seed}.csv", index=False)
    print(f"{data}, {arch} seed {seed}: {len(d)} recordings, {int(d.sum())} positive decisions, {int(d[:, ~rest].sum())} of them sinus rhythm; {time.time() - t0:.0f} s")


def shares(t):
    """Positive and negative decisions stated correctly, for three sets of labels. t: one row per label."""
    pool = lambda q: (q.right_positive.sum() / q.positive.sum(), q.right_negative.sum() / (q.recordings - q.positive).sum())
    often = t[t.positive >= FEW]
    return {"all labels together": pool(t), "without sinus rhythm": pool(t[t.label != RHYTHM]), f"mean of the labels with {FEW} or more positive decisions": (np.mean(often.right_positive / often.positive), np.mean(often.right_negative / (often.recordings - often.positive)))}


def tables(arch, seeds):
    sets = ["ptbxl", *SITES]
    t = pd.concat(pd.read_csv(HOME / f"{q}_{arch}_s{s}.csv") for q in ["fold9", *sets] for s in seeds)
    t = t[~t.label.str.startswith("recordings")]
    rows = [dict(data=q, seed=s, artefact=a, rule=m, labels=w, positive=v[0], negative=v[1]) for (q, s, a, m), g in t.groupby(["data", "seed", "artefact", "rule"], sort=False) for w, v in shares(g).items()]
    u = pd.DataFrame(rows)
    each = u.assign(what=np.where(u.artefact == "any waveform", "guaranteed", "stated")).groupby(["data", "what", "rule", "labels"], sort=False)[["positive", "negative"]].mean().reset_index()
    out, six = [], each[each.data.isin(sets)]
    for (what, m, w), g in six.groupby(["what", "rule", "labels"], sort=False):
        g = g.set_index("data").loc[sets]
        for k in ("positive", "negative"):
            a, b, c = limits(g[k])
            out.append(dict(quantity=f"{what}, {m}", labels=w, kind=k, mean=a, lower=b, upper=c, **g[k].to_dict()))
    s = six[six.what == "stated"].set_index(["data", "rule", "labels"])
    for w in dict.fromkeys(six.labels):
        for m in ("one view per electrode", "output margin", "repaired margin", *EACH):
            for k in ("positive", "negative"):
                v = pd.Series({q: s.loc[(q, "certificate", w), k] - s.loc[(q, m, w), k] for q in sets})
                a, b, c = limits(v)
                out.append(dict(quantity=f"certificate minus {m}", labels=w, kind=k, mean=a, lower=b, upper=c, **v.to_dict()))
    out = pd.DataFrame(out)
    old = pd.read_csv(OUT / f"second_{arch}.csv").set_index("quantity")["mean"]
    now = out[out.labels == "all labels together"].set_index(["quantity", "kind"])["mean"]
    for a, b in (("guaranteed share, positive decisions", ("guaranteed, certificate", "positive")), ("guaranteed share, negative decisions", ("guaranteed, certificate", "negative")), ("certificate minus one view per electrode", ("certificate minus one view per electrode", "positive")),
                 ("certificate minus output margin, nine kinds", ("certificate minus output margin", "positive")), ("certificate minus margin after repair, nine kinds", ("certificate minus repaired margin", "positive"))):
        assert abs(old[a] - now[b]) < 1e-9, (a, old[a], now[b])    # the frozen reading, computed again from the counts
    out.to_csv(OUT / f"second_by_label_{arch}.csv", index=False)
    v, rows = t[t.data.isin(SITES)], []
    for c, g in v.groupby("label", sort=False):
        q = g[g.artefact == "any waveform"]
        line = dict(label=c, positive_decisions=q[q.seed == seeds[0]].positive.sum(), guaranteed_positive=q.right_positive.sum() / max(q.positive.sum(), 1), guaranteed_negative=q.right_negative.sum() / (q.recordings - q.positive).sum())
        for m in ("certificate", "one view per electrode", "output margin", "repaired margin", *EACH):
            w = g[(g.artefact != "any waveform") & (g.rule == m)]
            line |= {f"stated_positive, {m}": w.right_positive.sum() / max(w.positive.sum(), 1), f"stated_negative, {m}": w.right_negative.sum() / (w.recordings - w.positive).sum()}
        w = g[(g.artefact != "any waveform") & (g.rule == "certificate")]
        rows.append(line | dict(missed=w.wrong_negative.sum() / max(w.positive.sum(), 1), false=w.wrong_positive.sum() / max(w.positive.sum(), 1)))
    pd.DataFrame(rows).to_csv(OUT / f"labels_sites_{arch}.csv", index=False)
    each.to_csv(OUT / f"by_label_{arch}.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 30)
    print(out.round(3).to_string(index=False)), print(pd.DataFrame(rows).round(3).to_string(index=False)), print(each[each.data == "fold9"].round(3).to_string(index=False))


def pairs_(folder, arch, seeds, roles):
    from agreement import quality
    from natural import Site, pairs
    from unknown import Variation
    parts, classes = {}, np.array(PTBXL().classes)
    for s in seeds:
        site = Site(folder, arch, s)
        V, names, M = Variation(folder, site, "apart"), classes[site.use], site.methods
        far = site.role("apart")
        for q, m in EACH.items():
            V.rule[q] = [np.r_[u, v] for u, v in zip(each_kind(M, m, site.observed if m == "output margin" else site.fixed), each_kind(M, m, far[4] if m == "output margin" else far[5]))]
        for role in roles:
            _, h, lam, d, obs, fix, seen = site.role(role)
            res, gap = M(h, lam, obs, fix, alarm=seen)[0] | {q: each_kind(M, m, obs if m == "output margin" else fix) for q, m in EACH.items()}, pairs(folder, role, quiet=True).gap.values
            for w, o in (("all labels", np.ones(len(names), bool)), ("without sinus rhythm", names != RHYTHM)):
                keep = parts.setdefault((role, w), {})
                keep.setdefault("undisturbed ECG, every decision stated", []).append((quality(V.first[:, o], ~V.first[:, o], V.second[:, o], V.weight(V.gap, gap)), None))
                for m in RULES:
                    p, n = res[m]
                    same = quality(*[q[:, o] for q in V.rule[m]], V.rule_repeat[:, o], V.weight(V.rule_gap, gap))
                    keep.setdefault(m, []).append((quality(p[:, o], n[:, o], d[:, o]), same))
        print(f"seed {s} read", flush=True)
    mean = lambda v: (np.mean([q[0] for q in v]), np.mean([q[1] for q in v], axis=0))                # the same patients under every seed: influence values are averaged
    rows = []
    for (role, w), keep in parts.items():
        natural = {q: mean([a[q] for a, _ in keep["undisturbed ECG, every decision stated"]]) for q in ("not_confirmed", "missed")}
        for m, v in keep.items():
            line = dict(role=role, labels=w, method=m)
            for q in ("certified_positive", "certified_negative", "not_confirmed", "missed"):
                x = mean([a[q] for a, _ in v])
                line[q], line[q + "_error"] = x[0], 1.96 * np.sqrt((x[1] ** 2).sum())
                if q in natural and v[0][1] is not None:
                    line[f"up_{q}_undisturbed"] = compare(x, natural[q])[3]
                    y = mean([b[q] for _, b in v])
                    line[f"clean_{q}"], line[f"up_{q}_same_rule"] = y[0], compare(x, y)[3]
            rows.append(line)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "natural" / f"by_label_pairs_{arch}.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 30)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["counts", "tables", "pairs"])
    ap.add_argument("data", nargs="?", choices=["fold9", "ptbxl", *SITES])
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--roles", nargs="+", default=["develop", "confirm", "warning"])
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    if a.step == "tables":
        tables(a.arch, a.seeds)
    else:
        if a.data != "fold9":
            sealed("held", a.protocol)
        counts(a.data, a.arch, a.seed) if a.step == "counts" else pairs_(a.folder, a.arch, a.seeds, a.roles)
