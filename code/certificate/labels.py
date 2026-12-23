"""Label by label at both sites: how good the decisions are before anything is certified, how often they are certified and how often the certificate is wrong; reliability of the reader; which certificates are wrong.

labels.csv        one row per site and label, means over the labels and pooled shares at the end. auc, sensitivity, precision: classifier on clean recordings against the diagnosis (PTB-XL: cardiologists, MIMIC-IV-ECG: cart)
                  certified_*: nine artefacts together; guaranteed_*, missed_any, false_any: whatever one electrode drawn at random records, per positive decision (false_any, missed_any) or decision of the sign
reliability.csv   log-odds of the reader against the decision on clean recordings that took no part in the fit: Brier score, its value for the plain frequency, and ten bins
errors.csv        wrong certificates under the nine artefacts by label, electrode and artefact, and the distance of the decision from its threshold on the clean recording
Usage: labels.py <folder of MIMIC-IV-ECG> --arch cnn --seed 0 [--part held --protocol <file>] [--thresholds site]
--thresholds site: decision thresholds of the hospital with the largest F1 against the statements of the cart, from the reader and scale parts of the clean pairs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from artefacts import KINDS
from certificate import evidence
from geometry import ELECTRODES
from methods import share
from models import MODELS
from natural import Site, pairs, part as piece
from reader import Reader
from recordings import OUT, PTBXL
from study import Fitted, best_f1, folder, sealed

MIN = 20                                                            # positive decisions or diagnoses that a label needs for a value of its own


def cart(folder, rows):
    """Statements of the cart for the given records: labels as columns, NaN where the cart does not speak of the label; False rows for ECGs that the cart did not analyse."""
    t = pd.read_parquet(folder / "cart_labels.parquet").loc[rows.str.rsplit("/", n=1).str[1].values]
    return t.drop(columns=t.columns[-1]), t.analysed.values.astype(bool)


def cart_thresholds(folder, arch, seed, tau, classes, least=30):
    """Largest F1 against the cart on the clean pairs of the reader and scale parts; labels without a statement or with fewer than `least` of them keep the threshold of PTB-XL."""
    z, s = np.load(folder / f"clean_{arch}_s{seed}.npz"), pairs(folder, "clean", quiet=True)
    i = np.arange(piece(len(s), "scale").stop)
    lab, ok = cart(folder, s.record.iloc[i])
    m, out = z["observed"][i][ok], tau.copy()
    for q in lab.columns:
        j = classes.index(q) if q in classes else -1
        if j >= 0 and np.isfinite(tau[j]) and lab[q].values[ok].sum() >= least:
            out[j] = best_f1(m[:, j], lab[q].values[ok])
    return out


def one_site(site, names, C, clean, cases, g, truth, k_of):
    """clean: h, lam, decisions; cases: artefact -> (p, n) of the certificate; g: distance from the threshold on the clean recording; truth: label -> diagnosis or None; k_of: artefact -> disturbed electrode."""
    h, lam, d = clean
    (rp, rn), (gp, gn), n = C.refuted(h, lam), C.guaranteed(h, lam), len(d)
    p, s, dd = np.concatenate([cases[q][0] for q in cases]), np.concatenate([cases[q][1] for q in cases]), np.tile(d, (len(cases), 1))
    unit, mean, rows = np.tile(np.arange(n), len(cases)), lambda q: q.mean(axis=0), []
    for j, name in enumerate(names):
        r, y = dict(site=site, label=name, recordings=n, positive_decisions=int(d[:, j].sum())), truth.get(name)
        if y is not None and y[1].sum() >= 10:
            use, y = y
            r |= dict(diagnoses=int(y.sum()), auc=roc_auc_score(y[use], g[use, j]), sensitivity=(d[use, j] & y[use]).sum() / y[use].sum(), precision=(d[use, j] & y[use]).sum() / max(d[use, j].sum(), 1))
        a, one = d[:, j].astype(float), unit
        for c, u, v, w in (("certified_positive", p[:, j] & dd[:, j], dd[:, j], one), ("certified_negative", s[:, j] & ~dd[:, j], ~dd[:, j], one), ("missed", s[:, j] & dd[:, j], dd[:, j], one), ("false", p[:, j] & ~dd[:, j], dd[:, j], one),
                           ("guaranteed_positive", mean(gp[:, :, j] & d[:, j]), a, None), ("guaranteed_negative", mean(gn[:, :, j] & ~d[:, j]), 1 - a, None), ("missed_any", mean(rn[:, :, j] & d[:, j]), a, None), ("false_any", mean(rp[:, :, j] & ~d[:, j]), a, None)):
            r[c], r[c + "_low"], r[c + "_up"] = share(u, v, w)
        rows.append(r)
    t = pd.DataFrame(rows)
    some = t[t.positive_decisions >= MIN]
    t = pd.concat([t, pd.DataFrame([dict(site=site, label=f"mean of {len(some)} labels with at least {MIN} positive decisions", **some.mean(numeric_only=True).drop(["recordings", "positive_decisions"]).to_dict()),
                                    dict(site=site, label="pooled", recordings=n, positive_decisions=int(d.sum()), certified_positive=(p & dd).sum() / dd.sum(), certified_negative=(s & ~dd).sum() / (~dd).sum(), missed=(s & dd).sum() / dd.sum(), false=(p & ~dd).sum() / dd.sum(),
                                         guaranteed_positive=(gp & d).sum() / (9 * d.sum()), guaranteed_negative=(gn & ~d).sum() / (9 * (~d).sum()), missed_any=(rn & d).sum() / (9 * d.sum()), false_any=(rp & ~d).sum() / (9 * d.sum()))])])
    prob, rel = 1 / (1 + np.exp(-np.clip(h, -30, 30))), []
    for views, q in (("without one electrode", prob[:9]), ("without two electrodes", prob[9:])):
        y = np.broadcast_to(d, q.shape)
        cut = np.quantile(q, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(cut, q, side="right") - 1, 0, 9)
        base = d.mean(axis=0)
        rel += [dict(site=site, views=views, bin=e, predicted=q[b == e].mean(), observed=y[b == e].mean(), brier=((q - y) ** 2).mean(), brier_of_the_frequency=(base * (1 - base)).mean()) for e in range(10)]
    wrong = []
    for q, (a, c) in cases.items():
        for kind, w in (("positive", a & ~d), ("negative", c & d)):
            i, j = np.nonzero(w)
            wrong += [dict(site=site, artefact=q, kind=kind, label=names[y], electrode=ELECTRODES[k_of[q][x]], distance=abs(g[x, y]), recording=x) for x, y in zip(i, j)]
    e = pd.DataFrame(wrong)
    e["median_distance_of_all"] = e.kind.map({"positive": np.median(np.abs(g[~d])), "negative": np.median(np.abs(g[d]))})
    return t, pd.DataFrame(rel), e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", choices=["test", "held"], default="test")
    ap.add_argument("--thresholds", choices=["ptbxl", "site"], default="ptbxl")
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed(a.part, a.protocol)
    d, f, out = PTBXL(), folder(a.arch, a.seed), []
    if a.thresholds == "ptbxl":
        F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
        names, lab = np.array(d.classes)[F.use], d.labels[d.parts[a.part]][:, F.use]
        h, lam, dec, _, _, _ = F.test(f / "arrays", "clean", a.part)
        g, cases, k = F.cut(np.load(f / "arrays" / f"{a.part}_clean.npz")["margin"]), {}, {}
        for q in KINDS:
            z = F.test(f / "arrays", q, a.part)
            cases[q], k[q] = F.methods.C.issue(*z[:2]), z[5]
        out.append(one_site("PTB-XL", names, F.methods.C, (h, lam, dec), cases, g, {q: (np.ones(len(lab), bool), lab[:, j]) for j, q in enumerate(names)}, k))
    tau = np.load(f / "thresholds.npy")
    if a.thresholds == "site":
        tau = cart_thresholds(a.folder, a.arch, a.seed, tau, d.classes)
    site = Site(a.folder, a.arch, a.seed, tau=tau)
    names, s = np.array(d.classes)[site.use], pairs(a.folder, "clean", quiet=True).iloc[site.ref]
    said, ok = cart(a.folder, s.record)
    truth = {q: (ok, said[q].values.astype(bool) & ok) for q in names if q in said}
    cases, k = {}, {}
    for q in KINDS:
        path = a.folder / f"reference-{q}_{site.tag}.npz"
        if path.exists():
            z = np.load(path)
            cases[q], k[q] = site.methods.C.issue(site.reader(z["H"]), evidence(z["views"])), z["k"]
    out.append(one_site("MIMIC-IV-ECG", names, site.methods.C, (site.h, site.lam, site.d), cases, site.observed, truth, k))
    tag = f"{'' if a.part == 'test' else a.part + '_'}{'' if a.thresholds == 'ptbxl' else 'site_thresholds_'}"
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200)
    for name, parts in zip(("labels", "reliability", "errors"), zip(*out)):
        t = pd.concat(parts)
        t.to_csv(f / f"{tag}{name}.csv", index=False)
        if name == "labels":
            print(t[[c for c in t if not c.endswith(("_low", "_up"))]].round(3).to_string(index=False))
        elif name == "reliability":
            print(t.groupby(["site", "views"], sort=False)[["brier", "brier_of_the_frequency"]].first().round(4).to_string())
            print(t.pivot(index=["site", "views"], columns="bin", values="predicted").round(3).to_string() + "\n" + t.pivot(index=["site", "views"], columns="bin", values="observed").round(3).to_string())
        else:
            print(t.groupby(["site", "kind"]).agg(wrong=("label", "size"), recordings=("recording", "nunique"), median_distance=("distance", "median"), median_distance_of_all=("median_distance_of_all", "first")).round(2).to_string())
            for by in ("label", "electrode", "artefact"):
                print(t.groupby(["site", "kind"])[by].value_counts(normalize=True).unstack(by).round(2).fillna(0).to_string())


if __name__ == "__main__":
    main()
