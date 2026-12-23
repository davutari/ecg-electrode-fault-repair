"""Tables of the paper and of the notes, made from the result files, so that no number is typed by hand. A table whose files are missing is skipped and named at the end.

Usage: report.py [names ...]      writes results/certificate/report/<name>.md and <name>.tex (rows of a tabular)
"""
import argparse

import numpy as np
import pandas as pd

from artefacts import KINDS, UNSEEN
from recordings import OUT
from sites import SITES

SEEDS, NAT, CHECK, TABLES = (0, 1, 2), OUT / "natural", OUT / "checks", {}
SHOWN = {"certificate": "certificate", "without evidence term": "without evidence", "without pair views": "without pair views", "one view per electrode": "one view per electrode", "output margin": "output margin, joint", "output margin, each kind": "output margin, per artefact",
         "repaired margin": "margin after repair, joint", "repaired margin, each kind": "margin after repair, per artefact", "output margin, one artefact": "output margin, one artefact", "repaired margin, one artefact": "margin after repair, one artefact",
         "output margin, artefact unseen": "output margin, joint, artefact left out", "repaired margin, artefact unseen": "margin after repair, joint, artefact left out", "quality gate": "quality gate", "no protection": "no protection", "electrode known": "electrode known", "electrode named by the cart": "electrode named by the cart",
         "undisturbed ECG, every decision stated": "undisturbed ECG, all decisions"}
ARTEFACT = {"em_-6": "electrode motion", "ma_-6": "muscle", "step_-6": "steps", "other_-6": "ECG of another person", "tremor_-6": "tremor", "white_-6": "white noise", "flat": "lead without signal", "em_0": "electrode motion, 0 dB", "moved": "displaced electrode",
            "wander_-6": "baseline drift", "wander_-12": "baseline drift, -12 dB", "pulse_12": "arterial pulse, 0.2 mV", "pulse_0": "arterial pulse, 0.75 mV", "gaps": "contact lost at times", "touch": "touching electrodes", "clean": "none"}
PLACE = {"ptbxl": "PTB-XL, fold 10", "georgia": "Georgia", "chapman_shaoxing": "Chapman-Shaoxing", "ningbo": "Ningbo", "cpsc_2018": "CPSC 2018", "sph": "Shandong"}
SIGN = ("positive", "negative")
CLOSED = ["fold 10", *SITES]
WAY = {"joint": "joint", "each": "per artefact", "clean recordings": "clean ECGs only"}


def table(name):
    def keep(f):
        TABLES[name] = f
        return f
    return keep


def num(v, digits=3):
    return v if isinstance(v, str) else "" if v is None or not np.isfinite(v) else f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else f"{v:,}"


def spread(v, digits=3):
    """Mean and range over the seeds."""
    v = np.asarray(v, float)
    return num(v.mean(), digits) if len(v) == 1 else f"{v.mean():.{digits}f} ({v.min():.{digits}f} to {v.max():.{digits}f})"


def seeds(path, arch="cnn"):
    """One table from the files of the training seeds; path with {} in place of <arch>_s<seed>."""
    found = [(s, OUT / path.format(f"{arch}_s{s}")) for s in SEEDS]
    found = [pd.read_csv(p).assign(seed=s) for s, p in found if p.exists()]
    if not found:
        raise FileNotFoundError(path)
    return pd.concat(found)


def methods(t, by=("method",)):
    """Per method the certified shares (mean over the kinds), the largest wrong share of a kind of the calibration and of a kind never seen; means over data sets and seeds first."""
    unit = [c for c in ("site", "seed") if c in t]
    each = t.groupby([*by, "artefact"], sort=False)[[f"{a}_{k}" for a in ("certified", "wrong") for k in SIGN]].mean() if unit else t.set_index([*by, "artefact"])
    each = each.reset_index()
    sick, new = each[each.artefact != "clean"], each[each.artefact.isin(UNSEEN)]
    g = lambda q, a, f: q.groupby(list(by), sort=False)[[f"{a}_{k}" for k in SIGN]].agg(f)
    out = [g(sick, "certified", "mean"), g(each[each.artefact == "clean"], "certified", "mean").add_suffix("_clean"), g(sick[sick.artefact.isin(KINDS)], "wrong", "max")]
    return out[0].join(out[1:]).join(g(new, "wrong", "max").add_suffix("_new")) if len(new) else out[0].join(out[1:])


def method_rows(m, order):
    cols = [f"certified_{k}" for k in SIGN] + [f"certified_{k}_clean" for k in SIGN] + [f"wrong_{k}" for k in SIGN] + ([f"wrong_{k}_new" for k in SIGN] if "wrong_positive_new" in m else [])
    return [[SHOWN[q], *(num(m.loc[q, c]) for c in cols)] for q in order if q in m.index]


METHOD_HEAD = ["Rule", "Stated, positive", "Stated, negative", "Undisturbed, positive", "Undisturbed, negative", "Largest wrong share, nine kinds, positive", "negative", "Largest wrong share, six new kinds, positive", "negative"]
ORDER = [q for q in SHOWN if q not in ("electrode named by the cart", "undisturbed ECG, every decision stated")]


def library(sets, lib="nine kinds"):
    """The margins with the level per artefact (library.py), as rows of the other tables."""
    t = pd.read_csv(OUT / "library_cnn.csv")
    t = t[(t.calibration == "each") & (t.library == lib) & t.data.isin(sets)]
    return t.assign(site=t.data.replace("fold 10", "ptbxl"), method=t.method + ", each kind")


# closed data: second protocol ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def closed(arch="cnn"):
    out = [seeds("{}/held_artefacts.csv", arch).assign(site="ptbxl")]
    for q in SITES:
        t = pd.concat([pd.read_csv(OUT / "sites" / q / f"artefacts_{arch}_s{s}.csv") for s in SEEDS])
        out.append(t[t.calibration == "reader of the site"])
    return pd.concat(out)


@table("hypotheses")
def hypotheses():
    t, rows = pd.read_csv(OUT / "second_cnn.csv"), []
    failed = sorted(t[~t.holds.astype(bool)].hypothesis)[:1]           # fixed order: what stands behind a failed hypothesis is not tested
    for _, r in t[t.hypothesis.str.startswith("H")].iterrows():
        up = r.hypothesis in ("H1", "H4")
        q = [r[c] for c in PLACE]
        what = r.quantity
        for a, b in ARTEFACT.items():
            what = b + what[len(a):] if what.startswith(a + ",") else what
        what = what.replace(", nine kinds", " calibrated on nine kinds")
        rows.append([r.hypothesis, what, num(r["mean"]), f"{min(q):.3f} to {max(q):.3f}", num(r.upper if up else r.lower), f"{'<' if up else '>'} {r.limit:g}", ("yes" if r.holds else "no") if not failed or r.hypothesis <= failed[0] else f"not tested, {failed[0]} failed"])
    return ["Hypothesis", "Quantity", "Mean", "Range over the data sets", "One-sided 95 % limit", "Criterion", "Holds"], rows


@table("sites")
def sites():
    """Level, guaranteed and certified shares per data set, mean over the seeds."""
    s, c = pd.read_csv(OUT / "second_sites_cnn.csv"), pd.concat([closed(), library(CLOSED)])
    rules = ("certificate", "one view per electrode", "output margin", "output margin, each kind", "repaired margin", "repaired margin, each kind")
    s = s[(s.calibration == "own") & (s.rule == "certificate")].set_index("site")
    m, rows = c[c.artefact != "clean"].groupby(["site", "method"])[["certified_positive", "certified_negative"]].mean(), []
    for q, name in PLACE.items():
        rows.append([name, *(float(s.loc[q, f"{a}_{k}"]) for a in ("wrong", "guaranteed") for k in SIGN), *(float(m.loc[(q, r), f"certified_{k}"]) for k in SIGN for r in rules)])
    rows.append(["mean", *(float(np.mean([r[i] for r in rows])) for i in range(1, len(rows[0])))])
    return ["Data set", "Error, positive", "Error, negative", "Guaranteed, positive", "Guaranteed, negative", *(f"Stated {k}: {SHOWN[r]}" for k in SIGN for r in rules)], rows


@table("methods_closed")
def methods_closed():
    return METHOD_HEAD, method_rows(methods(pd.concat([closed(), library(CLOSED)])), ORDER)


@table("kinds_closed")
def kinds_closed():
    rules = ("certificate", "one view per electrode", "output margin", "output margin, each kind", "repaired margin", "repaired margin, each kind", "no protection")
    c = pd.concat([closed(), library(CLOSED)]).groupby(["artefact", "method"])[[f"{a}_{k}" for a in ("certified", "wrong") for k in SIGN]].mean()
    rows = [[ARTEFACT[q] + (" *" if q in UNSEEN else ""), *(num(c.loc[(q, r), "certified_positive"]) for r in rules), *(f"{c.loc[(q, r), 'wrong_positive']:.3f} / {c.loc[(q, r), 'wrong_negative']:.3f}" for r in rules)] for q in [*KINDS, *UNSEEN]]
    return ["Artefact", *(f"Stated positive: {SHOWN[r]}" for r in rules), *(f"Wrong, positive / negative: {SHOWN[r]}" for r in rules)], rows


@table("critical_values")
def critical_values():
    """Nine critical values for each kind of statement, mean over the networks, from the released list."""
    t = pd.read_csv(OUT / "released" / "critical_values.csv")
    names = dict(ptbxl="PTB-XL", georgia="Georgia", chapman_shaoxing="Chapman-Shaoxing", ningbo="Ningbo", cpsc_2018="CPSC 2018", sph="Shandong", mimic="MIMIC-IV-ECG")
    order, rows = list(dict.fromkeys(t.electrode)), []
    for k in SIGN:
        for d, name in names.items():
            q = t[(t.data == d) & (t.statement == k)]
            rows.append([k, name, int(q.calibration_recordings.iloc[0]), *(num(q[q.electrode == e].critical_value.mean(), 2) for e in order)])
    return ["Statement", "Data", "Calibration recordings", *order], rows


@table("calibration")
def calibration():
    s, names = pd.read_csv(OUT / "second_sites_cnn.csv"), {"own": "clean ECGs of the site for reader and critical values", "reader of PTB-XL": "reader of PTB-XL, critical values of the site", "everything from PTB-XL": "everything from PTB-XL"}
    s, rows = s[(s.rule == "certificate") & (s.site != "ptbxl")], []
    for q, name in names.items():
        g = s[s.calibration == q]
        rows.append(["five databases", name, *(f"{g[c].mean():.3f} ({g[c].min():.3f} to {g[c].max():.3f})" for c in ("wrong_positive", "wrong_negative", "guaranteed_positive", "guaranteed_negative"))])
    h = pd.read_csv(OUT / "closed_more_transfer_cnn.csv").query("seed != 'mean'")
    for q in ("reader and critical values of the hospital", "everything from PTB-XL"):
        rows.append(["MIMIC-IV-ECG, range over the networks", q, *(spread(h[h.calibration == q][c]) for c in ("wrong_positive", "wrong_negative", "guaranteed_positive", "guaranteed_negative"))])
    return ["Data", "Calibration", "Error, positive", "Error, negative", "Guaranteed, positive", "Guaranteed, negative"], rows


@table("by_label")
def by_label():
    """H2 and H3 of the second protocol for three sets of labels, post hoc: the frozen reading is the first."""
    t = pd.read_csv(OUT / "second_by_label_cnn.csv")
    names = {"guaranteed, certificate": "guaranteed for every waveform", "stated, certificate": "stated by the certificate, fifteen kinds", **{f"certificate minus {q}": f"certificate minus {SHOWN[q]}" for q in ("one view per electrode", "output margin", "output margin, each kind", "repaired margin", "repaired margin, each kind")}}
    rows = []
    for a, b in names.items():
        for k in SIGN:
            g = t[(t.quantity == a) & (t.kind == k)].set_index("labels")
            rows.append([b, k, *(f"{r['mean']:{'+' if 'minus' in a else ''}.3f} ({r.lower:.3f} to {r.upper:.3f})" for _, r in g.iterrows())])
    return ["Quantity", "Decisions", *t.labels.drop_duplicates()], rows


@table("by_label_sites")
def by_label_sites():
    """Guaranteed share per data set with and without sinus rhythm."""
    t, rows = pd.read_csv(OUT / "second_by_label_cnn.csv").query("quantity == 'guaranteed, certificate'"), []
    for w in t.labels.drop_duplicates():
        for k in SIGN:
            r = t[(t.labels == w) & (t.kind == k)].iloc[0]
            rows.append([w, k, *(num(r[q]) for q in PLACE)])
    return ["Labels", "Decisions", *PLACE.values()], rows


@table("labels_sites")
def labels_sites():
    """The five databases of other hospitals, label by label; no quality of the classifier, their diagnoses are not used."""
    t = pd.read_csv(OUT / "labels_sites_cnn.csv").sort_values("positive_decisions", ascending=False)
    cols = ["guaranteed_positive", "guaranteed_negative", *(f"stated_{k}, {m}" for m in ("certificate", "one view per electrode") for k in SIGN), "stated_positive, output margin, each kind", "stated_positive, repaired margin, each kind", "missed", "false"]
    return ["Label", "Positive decisions, network 0", "Guaranteed, positive", "Guaranteed, negative", "Certificate, stated positive", "negative", "One view, stated positive", "negative", "Output margin, per artefact, positive", "Margin after repair, per artefact, positive", "Missed", "False"], [
        [r["label"], int(r.positive_decisions), *(num(r[c]) for c in cols)] for _, r in t.iterrows()]


@table("tested")
def tested():
    """Guaranteed share of the certificate as it is offered, that is, behind the test of the assumption."""
    rows, cols = [], ["positive", "positive_tested", "negative", "negative_tested"]
    for name, path in (("PTB-XL, fold 9", "{}/assumption_guaranteed.csv"), ("MIMIC-IV-ECG", "natural/assumption_{}_guaranteed.csv")):
        t = seeds(path)
        rows.append([name, *(spread(t[c]) for c in cols)])
    t = pd.read_csv(OUT / "closed_more_tested_cnn.csv")
    for q, name in PLACE.items():
        r = t[(t.data == q) & (t.seed == "mean")].iloc[0]
        rows.append([name, *(num(float(r[c])) for c in cols)])
    m, lo, up = [t[t.data == q].iloc[0] for q in ("mean of the six", "lower limit", "upper limit")]
    rows.append(["mean of the six closed data sets", *(f"{m[c]:.3f} ({lo[c]:.3f} to {up[c]:.3f})" for c in cols)])
    return ["Data", "Guaranteed, positive: certificate alone", "with the test", "Guaranteed, negative: certificate alone", "with the test"], rows


# margins and the artefacts in their calibration, post hoc ---------------------------------------------------------------------------------------------------------------------------------------------

@table("library")
def library_table():
    """What the margins state against the artefacts in their calibration; the certificate needs none. Means over the networks, on closed data over the six data sets first."""
    t, rows = pd.read_csv(OUT / "library_cnn.csv").query("artefact != 'clean'"), []
    for place, sets in (("PTB-XL, fold 9", ["fold 9"]), ("MIMIC-IV-ECG", ["hospital"]), ("six closed data sets", CLOSED)):
        u = t[t.data.isin(sets)]
        for (m, way, lib), g in u.groupby(["method", "calibration", "library"], sort=False):
            old, new = g[g.artefact.isin(KINDS)], g[~g.artefact.isin(KINDS)]
            w = g.groupby(["artefact"])[[f"wrong_{k}" for k in SIGN]].mean()
            each = g.groupby(["seed", "artefact"]).wrong_positive.mean().groupby("seed").max()
            worst = lambda q: num(w.loc[[k for k in q if k in w.index], "wrong_positive"].max()) if any(k in w.index for k in q) else ""
            rows.append([place, SHOWN[m].replace(", joint", ""), WAY[way], lib, *(num(old[f"certified_{k}"].mean()) for k in SIGN), *(num(g[f"certified_{k}"].mean()) if len(new) else "" for k in SIGN), worst(KINDS), worst(UNSEEN), num(w.wrong_negative.max()), "; ".join(f"{v:.3f}" for v in each)])
    return ["Data", "Rule", "Level", "Artefacts in the calibration", "Stated under nine kinds, positive", "negative", "Stated under fifteen kinds, positive", "negative", "Largest wrong positive share, nine kinds", "six further kinds", "Largest wrong negative share", "Largest wrong positive share, networks 0; 1; 2"], rows


@table("library_closed")
def library_closed():
    t, rows = pd.read_csv(OUT / "library_closed_cnn.csv"), []
    for (r, m, way, lib), g in t[t.library != "nine kinds without the one that is read"].groupby(["reader", "against", "calibration", "library"], sort=False):
        g = g.set_index("quantity")
        rows.append([r, SHOWN[m].replace(", joint", ""), WAY[way], lib, *(q for k in SIGN for x in [g.loc[f"certified_{k}"]] for q in (num(x.other), f"{x.difference:+.3f} ({x.lower:+.3f} to {x.upper:+.3f})"))])
    return ["Reader of the certificate", "Margin", "Level", "Artefacts in the calibration", "Positive decisions, margin", "certificate minus margin", "Negative decisions, margin", "certificate minus margin"], rows


NETWORKS = dict(cnn="trained with electrode faults, in use", plain="trained on the recordings as they are", removal="trained with a random electrode removed", resnet="residual network, 2.2 million weights")


@table("left_out")
def left_out():
    """One of the nine kinds left out of the calibration of a margin and read: how many of the nine have a mean wrong share above 0.05, and the worst of them, for every network and all data."""
    rows = []
    for arch, name in NETWORKS.items():
        f = OUT / f"library_{arch}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        t = t[(t.library == "nine kinds without the one that is read") & t.artefact.isin(KINDS)]
        for place, sets in (("PTB-XL, fold 9", ["fold 9"]), ("MIMIC-IV-ECG", ["hospital"]), ("six closed data sets", CLOSED)):
            for m in ("output margin", "repaired margin"):
                for way in ("each", "joint"):
                    u = t[t.data.isin(sets) & (t.method == m) & (t.calibration == way)]
                    if len(u):
                        w = u.groupby("artefact").wrong_positive.mean()
                        assert len(w) == len(KINDS), (arch, place, sorted(w.index))
                        v = u[u.artefact == w.idxmax()]
                        rows.append([name, place, SHOWN[m].replace(", joint", ""), WAY[way], int((w > 0.05).sum()), ARTEFACT[w.idxmax()], num(w.max()), f"{v.wrong_positive.min():.3f} to {v.wrong_positive.max():.3f}", f"{int((v.wrong_positive > 0.05).sum())} of {len(v)}", num(w.nlargest(2).iloc[1])])
    return ["Training of the classifier", "Data", "Margin", "Level", "Kinds of nine with a mean above 0.05", "Worst kind", "Wrong positive statements, mean", "Range over data sets and networks", "Above 0.05", "Second worst kind, mean"], rows


@table("curve")
def curve():
    """Libraries that grow one kind at a time in random orders of the fifteen kinds, read on fold 9 under all fifteen: what a margin states and how wrong it gets against the number of kinds in its calibration."""
    t, rows = pd.read_csv(OUT / "library_curve_cnn.csv"), []
    for (m, way), g in t.groupby(["method", "calibration"], sort=False):
        for k in (1, 3, 6, 9, 12, 15):
            u = g[g.kinds == k]
            rows.append([SHOWN[m].replace(", joint", ""), WAY[way], k, u.turn.nunique(), num(u.certified_positive.mean()), num(u.certified_negative.mean()), num(u.worst_positive.mean()), num(u.worst_negative.mean()), f"{(u.worst_positive > 0.05).mean():.2f}",
                         f"{(u[u.drift == 0].worst_positive > 0.05).mean():.2f}" if (u.drift == 0).any() else ""])
    return ["Margin", "Level", "Kinds in the calibration", "Libraries", "Stated, positive", "negative", "Largest wrong share, positive", "negative", "Libraries with a wrong positive share above 0.05", "of those without a drift"], rows


@table("drift")
def drift():
    """Wrong positive statements of the margins under the slow drift that their nine artefacts do not contain, by network."""
    t, rows = pd.read_csv(OUT / "library_cnn.csv"), []
    for place, sets in (("PTB-XL, fold 9", ["fold 9"]), ("six closed data sets", CLOSED)):
        u = t[t.data.isin(sets) & t.library.isin(["nine kinds", "none"]) & t.artefact.isin(["wander_-6", "wander_-12"])]
        for (m, way, a), g in u.groupby(["method", "calibration", "artefact"], sort=False):
            by, d = g.groupby("seed").wrong_positive.mean(), g.groupby("data").wrong_positive.mean()
            rows.append([place, SHOWN[m].replace(", joint", ""), WAY[way], ARTEFACT[a] + (", -6 dB" if a == "wander_-6" else ""), num(d.mean()), f"{d.min():.3f} to {d.max():.3f}" if len(d) > 1 else "", "; ".join(f"{v:.3f}" for v in by), "; ".join(str(int(v)) for v in (g.wrong_positive > 0.05).groupby(g.seed).sum()) if len(d) > 1 else ""])
    return ["Data", "Rule", "Level", "Artefact", "Wrong positive statements, mean", "Range over the data sets, mean of the networks", "Networks 0; 1; 2", "Data sets above 0.05, networks 0; 1; 2"], rows


@table("readers")
def readers():
    """Why the third hypothesis failed in one part, post hoc: positive decisions stated with the reader fitted at the site and with that of PTB-XL, and the label behind the largest calibration values."""
    t, d, rows = pd.read_csv(OUT / "site_readers_cnn_yield.csv"), pd.read_csv(OUT / "site_readers_cnn.csv"), []
    for r in t.itertuples():
        w = d[(d.site == r.site) & (d.reader == r.reader)]
        if r.site == "ptbxl" and r.reader == "reader of the site":     # the same reader: PTB-XL is its own site
            continue
        if r.site == "mean of the six":
            rows.append([r.site, r.reader, "", "", f"{r.difference:+.3f} ({r.low:+.3f} to {r.up:+.3f})", "", ""])
        else:
            rows.append([PLACE[r.site], r.reader, num(r.certificate), num(r.repaired_margin), f"{r.difference:+.3f}", "; ".join(f"{v:.1f}" for v in w.critical_value), "; ".join(f"{q} {v:.2f} ({n})" for q, v, n in zip(w.label, w.share_of_the_largest, w.positive_decisions_of_the_label))])
    return ["Data set", "Reader", "Certificate, positive decisions stated", "Margin after repair", "Difference, one-sided 95 % limits", "Critical value, seeds 0; 1; 2", "Label behind most of the largest calibration values, its share, positive decisions among the 1,440 fitting ECGs"], rows


@table("sizes")
def sizes():
    t = pd.concat([pd.read_csv(OUT / "sites" / q / f"sizes_cnn_s{s}.csv") for q in SITES for s in SEEDS])
    m, rows = t.groupby(["calibration", "recordings"], sort=False).mean(numeric_only=True), []
    for (c, n), r in m.iterrows():
        rows.append([c, n, num(r.wrong_positive), num(r.wrong_positive_p95), num(r.wrong_negative), num(r.wrong_negative_p95), num(r.guaranteed_positive), num(r.guaranteed_negative)])
    return ["Reader", "ECGs of the site for the critical values", "Error, positive", "95 % point", "Error, negative", "95 % point", "Guaranteed, positive", "Guaranteed, negative"], rows


@table("versions")
def versions():
    """Second protocol, section 6: the level on average, the level for 95 % of the calibration samples, the electrode chosen with knowledge."""
    t = pd.read_csv(OUT / "second_extra_versions_cnn.csv").groupby(["version", "site"], sort=False).mean(numeric_only=True).groupby("version", sort=False)
    m, lo, hi = t.mean(), t.min(), t.max()
    cols = [f"{a}_{k}" for a in ("guaranteed", "wrong", "chosen") for k in SIGN]
    return ["Critical values", *(f"{a}, {k}" for a in ("Guaranteed", "Error, electrode at random", "Error, electrode worst for each recording") for k in SIGN)], [[v, *(f"{m.loc[v, c]:.3f} ({lo.loc[v, c]:.3f} to {hi.loc[v, c]:.3f})" for c in cols)] for v in m.index]


@table("groups_closed")
def groups_closed():
    """Level and guaranteed share by sex and age on the closed data: mean over data sets and seeds, range over the data sets."""
    t = pd.read_csv(OUT / "second_extra_groups_cnn.csv").groupby(["group", "site"], sort=False).mean(numeric_only=True).reset_index()
    rows = []
    for g, q in t.groupby("group", sort=False):
        name = {"0 to 49 years": "below 50 years", "80 to 300 years": "80 years and above"}.get(g, g)
        rows.append([name, int(q.recordings.sum()), len(q), *(f"{q[c].mean():.3f} ({q[c].min():.3f} to {q[c].max():.3f})" for c in ("wrong_positive", "wrong_negative", "guaranteed_positive", "guaranteed_negative"))])
    return ["Group", "Recordings", "Data sets", "Error, positive", "Error, negative", "Guaranteed, positive", "Guaranteed, negative"], rows


def noted_table(part):
    t, rows = pd.read_csv(OUT / f"noted_{part}_cnn.csv"), []
    lev = pd.read_csv(OUT / f"noted_level_{part}_cnn.csv").set_index(["recordings", "method", "statement"])
    t = t[t.target == "diagnosis"]
    for w in dict.fromkeys(t.recordings):
        for q in ("certificate", "one view per electrode", "repaired margin", "output margin", "no protection"):
            r = t[(t.recordings == w) & (t.method == q)].mean(numeric_only=True)
            if len(r.dropna()):
                a, b = [lev.loc[(w, q, k)] for k in dict.fromkeys(lev.index.get_level_values(2))]
                rows.append([w, SHOWN[q], num(r.certified_positive), num(r.certified_negative), f"{a.wrong:.3f} ({a.upper:.3f})", f"{b.wrong:.3f} ({b.upper:.3f})"])
    return ["Recordings", "Rule", "Diagnoses stated", "Absent diagnoses stated as absent", "Wrong statement of presence (upper limit)", "Wrong statement of absence (upper limit)"], rows


@table("noted_closed")
def noted_closed():
    return noted_table("held")


@table("noted_closed_short")
def noted_closed_short():
    """As noted_closed, without the recordings that carry no note."""
    head, rows = noted_table("held")
    return head, [r for r in rows if "without" not in r[0]]


@table("noted_development")
def noted_development():
    return noted_table("test")


# development data ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

@table("methods_development")
def methods_development():
    a, b = methods(pd.concat([seeds("{}/artefacts.csv"), library(["fold 9"])])), methods(pd.concat([seeds("natural/injected_{}_site.csv"), library(["hospital"])]))
    rows = [["PTB-XL, fold 9", *r] for r in method_rows(a, ORDER)] + [["MIMIC-IV-ECG", *r, "", ""] for r in method_rows(b, ORDER)]
    return ["Data", *METHOD_HEAD], rows


@table("plausible")
def plausible():
    """39 artefacts of one electrode against margins that know nine kinds or all fifteen of the study: how many of them break the level, by network, and which ones with two networks or more."""
    t, rows = seeds("plausible_{}.csv"), []
    t = t[~t.in_calibration.astype(bool)]
    for (lib, m, way), g in t.groupby(["library", "method", "calibration"], sort=False):
        bad = {k: g[g[f"wrong_{k}"] > 0.05] for k in SIGN}
        mean = {k: g.groupby("artefact", sort=False)[f"wrong_{k}"].mean() for k in SIGN}
        often = {k: bad[k].groupby("artefact", sort=False).seed.nunique() for k in SIGN}
        which = {k: ", ".join(f"{q} ({mean[k][q]:.3f})" for q in mean[k].sort_values(ascending=False).index if often[k].get(q, 0) >= 2) or "none" for k in SIGN}
        rows.append([lib, SHOWN[m].replace(", joint", ""), WAY[way], g.artefact.nunique(), *("; ".join(str(int((bad[k].seed == s).sum())) for s in SEEDS) for k in SIGN), *(which[k] for k in SIGN), *(num(mean[k].max()) for k in SIGN)])
    return ["Calibration", "Margin", "Level", "Artefacts not in the calibration", "Above 0.05 with networks 0; 1; 2, positive", "negative", "Above 0.05 with two networks or more, mean share, positive", "negative", "Largest mean share, positive", "negative"], rows


@table("ablation")
def ablation():
    """Certificate minus the versions without one or both components: undisturbed, injected and real; mean over the seeds, how many seeds have an interval that excludes zero."""
    rows, rules = [], ("without evidence term", "without pair views", "one view per electrode")

    def add(data, t, quantity):
        for r in rules:
            q = t[(t.against == r) & (t.quantity == quantity)]
            if len(q):
                rows.append([data, quantity.replace("_", " "), SHOWN[r], num(q.certificate.mean()), num(q.other.mean()), f"{q.difference.mean():+.3f} ({q.difference.min():+.3f} to {q.difference.max():+.3f})", f"{int(((q.low > 0) | (q.up < 0)).sum())} of {len(q)}", f"{int((q.p_holm < 0.05).sum())} of {len(q)}"])

    def share(data, t):
        """Guaranteed for every waveform; the versions without pair views guarantee nothing."""
        t = t[t.electrode == "all"].set_index(["rule", "seed"]) if "electrode" in t else t.set_index(["rule", "seed"])
        for k in SIGN:
            a = t.loc["certificate", f"guaranteed_{k}"]
            for r in rules:
                b = t.loc[r, f"guaranteed_{k}"] if r in t.index.get_level_values(0) else a * 0
                e = a - b
                rows.append([data, f"guaranteed {k}", SHOWN[r], num(a.mean()), num(b.mean()), f"{e.mean():+.3f} ({e.min():+.3f} to {e.max():+.3f})", "", ""])

    p, d = seeds("{}/paired.csv"), pd.read_csv(NAT / "agreement_develop_cnn_paired.csv")
    share("PTB-XL fold 9, clean", seeds("{}/bound.csv"))
    share("MIMIC-IV-ECG, clean", pd.read_csv(CHECK / "level_cnn.csv"))
    for w in dict.fromkeys(p.recordings):
        for q in ("certified_positive", "certified_negative"):
            add(f"PTB-XL fold 9, {w}", p[p.recordings == w], q)
    for role, name in (("develop", "development pairs"), ("confirm", "test pairs, post hoc")):
        f = NAT / f"agreement_{role}_cnn_paired.csv"
        if f.exists():
            for q in ("certified_positive", "certified_negative", "not_confirmed", "missed"):
                add(name, pd.read_csv(f), q)
    return ["Data", "Quantity", "Compared with", "Certificate", "Other", "Difference, range of the networks", "Networks with an interval without zero", "Networks with p below 0.05 after Holm"], rows


@table("waveforms")
def waveforms():
    rows = []
    for aim, name in (("remove", "finding removed from the output"), ("create", "finding created"), ("block", "certificate blocked")):
        t = seeds("{}/worst_" + aim + ".csv")
        g, by = t.groupby("method", sort=False).mean(numeric_only=True), t.groupby("method", sort=False)
        full = lambda q, c: f"{g[c][q]:.3f} ({by[c].min()[q]:.3f} to {by[c].max()[q]:.3f}; {g[c + '_low'][q]:.3f} to {g[c + '_up'][q]:.3f})"
        n = "; ".join(str(int(v)) for v in t[t.method == "certificate"].decisions)
        e = pd.read_csv(OUT / "library_waveforms_cnn.csv").query("aim == @aim and calibration == 'each' and library == 'nine kinds'")
        for q in ("certificate", "one view per electrode", "output margin", "repaired margin", "no protection"):
            if q in g.index:
                rows.append([name, SHOWN[q], n, full(q, "certified_right"), full(q, "certified_wrong"), num(g.any_right[q]) if q == "certificate" else "", num(g.any_wrong[q]) if q == "certificate" else ""])
            if f"{q}, each kind" in SHOWN:
                v = e[e.method == q]
                rows.append([name, SHOWN[f"{q}, each kind"], n, *(spread(v[c]) for c in ("right", "wrong")), "", ""])
    return ["Aim of the waveform", "Rule", "Decisions attacked, networks 0; 1; 2", "Right statement kept: mean (networks; 95 % limits)", "Wrong statement: mean (networks; 95 % limits)", "Guaranteed for every waveform", "Largest possible wrong share"], rows


@table("limits_of_the_level")
def limits_of_the_level():
    t, rows = seeds("{}/conditions.csv"), []
    for (site, a, g), q in t.groupby(["site", "analysis", "group"], sort=False):
        rows.append([site, a, g, int(q.recordings.iloc[0]), spread(q.positive), spread(q.negative)])
    return ["Data", "Analysis", "Group", "Recordings", "Error, positive", "Error, negative"], rows


@table("limits_short")
def limits_short():
    """The level by group on development data, one row per kind of group: smallest and largest group mean over the seeds."""
    t, rows = seeds("{}/conditions.csv"), []
    kind = lambda g: next((v for q, v in (("device", "devices"), ("recording site", "recording sites"), ("cart ", "carts, 17 or more calibration ECGs"), ("carts", "carts with and without calibration ECGs"), ("age", "age groups"), ("electrode", "electrodes"), ("men", "men and women"), ("women", "men and women")) if g.startswith(q)), "rarest labels called absent without a look at the ECG: share of the negative decisions, recordings with a wrong one" if "rarest" in g else g)
    t["kind"] = t.group.map(kind)
    t["group"] = t.group.str.replace("age 80 to 300", "age 80 and above")
    t.loc[t.kind.str.startswith("rarest"), "group"] = "rarest"
    for (site, a, g), q in t.groupby(["site", "analysis", "kind"], sort=False):
        m = q.groupby("group", sort=False)[["recordings", "positive", "negative"]].mean()
        f = lambda c: num(m[c].iloc[0]) if len(m) == 1 else f"{m[c].min():.3f} ({m[c].idxmin()}) to {m[c].max():.3f} ({m[c].idxmax()})" if g not in ("electrodes",) and "carts, 17" not in g else f"{m[c].min():.3f} to {m[c].max():.3f}"
        rows.append([site, g, len(m), f("positive"), f("negative")])
    return ["Data", "Reading", "Groups", "Error, positive", "Error, negative"], rows


def by_age(part):
    t, rows = pd.read_csv(OUT / f"by_age_{part}_cnn.csv"), []
    t = t.groupby(["group", "way", "site"], sort=False).mean(numeric_only=True)
    for (g, w), q in t.groupby(["group", "way"], sort=False):
        f = lambda c: num(q[c].iloc[0]) if len(q) == 1 else f"{q[c].mean():.3f} ({q[c].min():.3f} to {q[c].max():.3f})"
        rows.append([g, w, len(q), int(round(q.calibration.sum())), int(round(q.recordings.sum())), *(f(c) for c in ("wrong_positive", "wrong_negative", "guaranteed_positive", "guaranteed_negative"))])
    return ["Age", "Critical values", "Data sets", "Calibration recordings", "Recordings read", "Error, positive", "Error, negative", "Guaranteed, positive", "Guaranteed, negative"], rows


@table("by_age_development")
def by_age_development():
    return by_age("test")


@table("by_age_closed")
def by_age_closed():
    return by_age("held")


@table("samples")
def samples():
    """Level against the number of calibration ECGs, random splits of the clean recordings of folds 8 and 9."""
    t, rows = seeds("{}/validity.csv"), []
    for n, q in t.groupby("recordings", sort=False):
        q = q.mean(numeric_only=True)
        rows.append([int(n), num(q.expected, 4), num(q.wrong_positive, 4), num(q.wrong_positive_p95), num(q.wrong_negative, 4), num(q.wrong_negative_p95), num(q.guaranteed_positive), num(q.guaranteed_negative)])
    return ["Calibration ECGs", "Expected, k / (n + 1)", "Error, positive", "95 % point", "Error, negative", "95 % point", "Guaranteed, positive", "Guaranteed, negative"], rows


@table("samples_hundred")
def samples_hundred():
    """Certified shares and errors with 100 calibration samples of the size of the study: standard deviation between the samples beside the difference of the rules."""
    t = seeds("{}/calibrations.csv")
    g = t[t.artefact != "clean"].groupby(["seed", "rule", "draw"], sort=False)[["certified_positive", "certified_negative", "wrong_positive", "wrong_negative"]].mean()
    m, rows = g.groupby(["rule", "seed"], sort=False), []
    for rule in dict.fromkeys(t.rule):
        rows.append([SHOWN[rule], *(f"{m.mean().loc[rule, c].mean():.3f} ({m.std().loc[rule, c].mean():.3f})" for c in g.columns)])
    d = (g.xs("certificate", level="rule") - g.xs("one view per electrode", level="rule")).groupby("seed")
    rows.append(["certificate minus one view", *(f"{d.mean()[c].mean():+.3f} ({d.std()[c].mean():.3f})" for c in g.columns)])
    rows.append(["samples in which the certificate states more", *(f"{(g.xs('certificate', level='rule')[c] > g.xs('one view per electrode', level='rule')[c]).mean():.3f}" if c.startswith("certified") else "" for c in g.columns)])
    return ["Rule", "Stated, positive", "Stated, negative", "Wrong, positive", "Wrong, negative"], rows


@table("simulation")
def simulation():
    """Known laws: the limit of Theorem 3 is exact, nothing in it is estimated by a reader."""
    t, short = pd.read_csv(OUT / "simulation.csv"), lambda w: w.split(", n ")[0]
    cols = {"limit": "Limit", "guaranteed, certificate": "Guaranteed: certificate", "guaranteed, views alone": "Guaranteed: without evidence", "disturbed, certificate": "Stated: certificate", "disturbed, views alone": "Stated: without evidence", "disturbed, one view per sensor": "Stated: one view per sensor", "wrong, certificate": "Wrong"}
    return ["Array", "Sensors", "Calibration recordings", "Level", *cols.values()], [[short(r.world), int(r.sensors), f"{int(r.calibration):,}", num(r.alpha, 2), *(num(r[c]) for c in cols)] for _, r in t.iterrows()]


# natural repeats ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

@table("repeats_first")
def repeats_first():
    """The frozen first test as it was read."""
    t, rows = seeds("natural/confirm_{}_site_hypotheses.csv"), []
    for (h, c), q in t.groupby(["hypothesis", "certificates"], sort=False):
        rows.append([h, c, "; ".join(f"{a:.3f} vs {b:.3f}" for a, b in zip(q.smaller, q.larger)), "; ".join(f"{u:+.3f}" for u in q.upper), f"< {q.limit.iloc[0]:g}", ", ".join("yes" if x else "no" for x in q.holds)])
    return ["Comparison", "Statements", "Shares, seeds 0; 1; 2", "Upper one-sided 95 % limit of the difference", "Criterion", "Holds"], rows


def repeats(role, first=False):
    t = pd.read_csv(NAT / f"agreement_{role}_cnn{'_first' if first else ''}_table.csv")
    g, rows = t.groupby("method", sort=False).mean(numeric_only=True), []
    for q, r in g.iterrows():
        if q in SHOWN:
            rows.append([SHOWN[q], num(r.certified_positive), num(r.certified_negative), num(r.not_confirmed), num(r.clean_not_confirmed), num(r.up_not_confirmed), num(r.missed), num(r.clean_missed), num(r.up_missed), num(r.H1_up_not_confirmed), num(r.H1_up_missed), num(r.H3_up_not_confirmed), num(r.H3_up_missed)])
    return ["Rule", "Stated, positive", "Stated, negative", "Not confirmed", "same rule, undisturbed ECG", "upper limit of the excess", "Missed", "same rule, undisturbed ECG", "upper limit of the excess", "H1, not confirmed", "H1, missed", "H3, not confirmed", "H3, missed"], rows


@table("repeats_confirm")
def repeats_confirm():
    return repeats("confirm")


@table("repeats_confirm_first")
def repeats_confirm_first():
    return repeats("confirm", True)


@table("repeats_develop")
def repeats_develop():
    return repeats("develop")


@table("repeats_equal")
def repeats_equal():
    rows = []
    for role, name in (("develop", "development pairs"), ("confirm", "test pairs, post hoc")):
        f = NAT / f"agreement_{role}_cnn_equal.csv"
        if f.exists():
            for (q, m), g in pd.read_csv(f).groupby(["quantity", "against"], sort=False):
                rows.append([name, q.replace("_", " "), SHOWN[m], num(g.certified_share.mean()), num(g.certificate.mean()), num(g.other.mean()), f"{g.difference.mean():+.3f}", f"{g.low.min():+.3f} to {g.up.max():+.3f}"])
    return ["Pairs", "Quantity", "Compared with", "Certified share", "Certificate", "Other", "Difference", "Widest 95 % interval of the seeds"], rows


@table("repeats_strata")
def repeats_strata():
    rows = []
    for role, name in (("develop", "development pairs"), ("confirm", "test pairs, post hoc")):
        f = NAT / f"agreement_{role}_cnn_strata.csv"
        if f.exists():
            for (g, m), q in pd.read_csv(f).groupby(["group", "method"], sort=False):
                if m in ("certificate", "one view per electrode", "repaired margin", "no protection"):
                    rows.append([name, g, SHOWN[m], int(q.pairs.mean()), num(q.certified_positive.mean()), num(q.certified_negative.mean()), num(q.not_confirmed.mean()), num(q.missed.mean())])
    return ["Pairs", "Group", "Rule", "Pairs", "Stated, positive", "Stated, negative", "Not confirmed", "Missed"], rows


@table("strata_short")
def strata_short():
    """Test pairs, post hoc: the groups that the internal review named, three rules."""
    t = pd.read_csv(NAT / "agreement_confirm_cnn_strata.csv")
    d = pd.read_csv(NAT / "agreement_confirm_cnn_strata_paired.csv").groupby(["group", "quantity"], sort=False)[["difference", "low", "up"]].mean()
    m, rows = t.groupby(["group", "method"], sort=False).mean(numeric_only=True), []
    for g in ("strong", "not strong", "alarm of the fault decoder", "no alarm", "gap 0 to 1 min", "precordial electrode", "limb electrode", "limb electrode, unambiguous", "samples lost"):
        if g in m.index.get_level_values(0):
            v = [m.loc[(g, q)] for q in ("certificate", "one view per electrode", "repaired margin")]
            rows.append([g, int(v[0].pairs), *(" / ".join(num(q[c]) for q in v) for c in ("certified_positive", "certified_negative", "not_confirmed", "missed")), *([f"{x.difference:+.3f} ({x.low:+.3f} to {x.up:+.3f})" for x in [d.loc[(g, "certified_positive")]]] if (g, "certified_positive") in d.index else [""])])
    return ["Group", "Pairs", "Stated positive: certificate / one view / margin after repair", "Stated negative", "Not confirmed", "Missed", "Stated positive, certificate minus one view, mean of the seeds"], rows


@table("exchange")
def exchange():
    """The conditions of Theorem 1 on the clean repeats of the disturbed patients."""
    rows = []
    for role, name in (("develop", "development pairs"), ("confirm", "test pairs, post hoc")):
        s, e = pd.read_csv(NAT / f"exchange_{role}_cnn_shares.csv"), pd.read_csv(NAT / f"exchange_{role}_cnn_electrode.csv")
        k = pd.read_csv(NAT / f"exchange_{role}_cnn_ranks.csv")
        for q in SIGN:
            a, b, c = s[(s.quantity == "error of the named electrode, any waveform") & (s.kind == q)], e[e.test == f"error of the named electrode, {q}"], k[k.kind == q]
            w = s[(s.quantity == "wrong certificate, repeat as it is") & (s.kind == q)]
            rows.append([name, q, spread(w.share), spread(a.share), f"{a.low.min():.3f} to {a.up.max():.3f}", spread(b.dealt_at_random), "; ".join(f"{p:.3f}" if p >= 0.001 else "< 0.001" for p in b.p), "; ".join(f"{p:.2f}" for p in c.p_reference)])
        g = e[e.test.str.startswith("electrode and decisions")]
        rows.append([name, "electrode and the decisions together", "", "", "", "", "; ".join(f"{p:.3f}" for p in g.p), ""])
    return ["Pairs", "Statements", "Wrong certificates, repeat as it is", "Error of the named electrode, any waveform", "Widest exact 95 % interval", "The same electrodes dealt out at random", "p of the difference, seeds 0; 1; 2", "p, statistic of the repeats against reference ECGs"], rows


@table("premise")
def premise():
    rows = []
    for role, name in (("develop", "development pairs"), ("confirm", "test pairs, post hoc")):
        f = NAT / f"agreement_{role}_cnn_premise.csv"
        if f.exists():
            for (r, k), q in pd.read_csv(f).groupby(["reading", "kind"], sort=False):
                rows.append([name, r, k, spread(q.here), spread(q["clean"]) if q["clean"].notna().all() else "", f"{q.low.min():+.3f} to {q.up.max():+.3f}"])
    return ["Pairs", "Reading", "Statements", "Disturbed patients", "Clean reference ECGs", "Widest 95 % interval of the seeds"], rows


@table("premise_gaps")
def premise_gaps():
    """The hypothesis of the named electrode against the repeat, disturbed ECGs beside clean pairs weighted to the same gaps in time."""
    t, rows = pd.read_csv(NAT / "premise_cnn.csv"), []
    names = {"develop": "development pairs", "confirm": "test pairs", "both sets": "both sets"}
    for (p, g, k), q in t.groupby(["pairs", "group", "kind"], sort=False):
        each, m = q[q.seed != "mean"], q[q.seed == "mean"].iloc[0]
        rows.append([names[p], g, k, int(m.ecgs), num(m.disturbed), num(m.clean_pairs), f"{m.difference:+.3f} ({m.low:+.3f} to {m.up:+.3f})", "; ".join(f"{v:+.3f}" for v in each.difference)])
    return ["Pairs", "Group", "Statements", "ECGs", "Refuted, disturbed ECG against its repeat", "Refuted, clean pairs, same gaps", "Difference, 95 % interval, mean of the networks", "Networks 0; 1; 2"], rows


@table("pairs_labels")
def pairs_labels():
    """The natural pairs with and without sinus rhythm, every rule, both calibrations of the margins; not confirmed and missed beside the same rule on clean pairs."""
    t, rows = pd.read_csv(NAT / "by_label_pairs_cnn.csv"), []
    names = {"develop": "development pairs", "confirm": "test pairs", "warning": "warning without a lead"}
    for r in t.itertuples():
        if r.method != "without evidence term":
            rows.append([names[r.role], r.labels, SHOWN[r.method], num(r.certified_positive), num(r.certified_negative), num(r.not_confirmed), num(r.clean_not_confirmed), num(r.missed), num(r.clean_missed)])
    return ["Pairs", "Labels", "Rule", "Stated, positive", "Stated, negative", "Not confirmed", "same rule, undisturbed ECG", "Missed", "same rule, undisturbed ECG"], rows


# assumption, labels, use ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

@table("two_electrodes")
def two_electrodes():
    rows = []
    for name, path in (("PTB-XL, fold 9", "{}/assumption_methods.csv"), ("MIMIC-IV-ECG, injected", "natural/assumption_{}_methods.csv")):
        t, e = seeds(path), pd.read_csv(OUT / "two_margins_cnn.csv")
        e = e[(e.data == ("fold 9" if "PTB" in name else "hospital")) & (e.calibration == "each")]
        t = pd.concat([t, e.assign(method=e.method + ", each kind")])
        t = t[t.disturbed == "two"].groupby(["condition", "method"], sort=False).mean(numeric_only=True)
        for c, m in ((c, m) for c in dict.fromkeys(t.index.get_level_values(0)) for m in SHOWN if (c, m) in t.index):
            r = t.loc[(c, m)]
            rows.append([name, ARTEFACT[c], SHOWN[m], num(r.certified_positive), num(r.wrong_positive), num(r.wrong_negative), num(r.certified_positive_tested), num(r.wrong_positive_tested), num(r.wrong_negative_tested)])
    return ["Data", "Artefact on two electrodes", "Rule", "Stated, positive", "Wrong, positive", "Wrong, negative", "Stated, positive, with the test", "Wrong, positive, with the test", "Wrong, negative, with the test"], rows


@table("any_two")
def any_two():
    """The rule for at most two disturbed electrodes against the certificate for one, without and with the test of Theorem 4; the same nine kinds on one electrode, four kinds on two."""
    rows = []
    cols = ["certified_positive", "certified_negative", "wrong_positive", "wrong_negative"]
    for name, part, path in (("PTB-XL, fold 9", "test", "{}/assumption_methods.csv"), ("MIMIC-IV-ECG, injected", "hospital", "natural/assumption_{}_methods.csv")):
        t, a = pd.read_csv(OUT / f"any_two_{part}_cnn.csv"), seeds(path)
        a = a[a.method == "certificate"]
        for n, text in (("none", "none"), ("one", "one, mean of nine kinds"), ("two", "two, mean of four kinds")):
            u, v = (q[(q.disturbed == n) & q.condition.isin([*KINDS, "clean"])] for q in (t, a))
            for rule, w in (("certificate", v[cols]), ("certificate with the test", v[[f"{c}_tested" for c in cols]]), ("rule for two electrodes", u[u.rule == "at most two electrodes"][cols])):
                rows.append([name, text, rule, *(num(x) for x in w.mean().values)])
    t = pd.read_csv(OUT / "any_two_hospital_cnn.csv").query("disturbed == 'natural'")
    for r, text in (("develop", "one, 575 pairs"), ("warning", "unknown, 297 pairs"), ("several", "several, 153 pairs"), ("whole", "whole recording, 297 pairs")):
        for rule, w in t[t.condition == r].groupby("rule", sort=False):
            rows.append(["MIMIC-IV-ECG, real", text, {"certificate, at most one": "certificate", "at most two electrodes": "rule for two electrodes"}[rule], *(num(x) for x in w[cols].mean().values)])
    return ["Data", "Disturbed electrodes", "Rule", "Stated, positive", "Stated, negative", "Recordings with a wrong statement, real pairs: contradicted by the repeat, positive", "negative"], rows


@table("any_two_level")
def any_two_level():
    """Error of the hypothesis of the disturbed pair, the bound for every waveform on two electrodes, over the 36 pairs; stated shares on undisturbed recordings."""
    rows, names = [], {"ptbxl_test": "PTB-XL, fold 9, development", "hospital_hospital": "MIMIC-IV-ECG, reference ECGs", "ptbxl_held": "PTB-XL, fold 10", **{f"{k}_held": v for k, v in PLACE.items() if k != "ptbxl"}}
    for part in ("test", "hospital", "held"):
        f = OUT / f"any_two_{part}_cnn_level.csv"
        if f.exists():
            t, v = pd.read_csv(f), pd.read_csv(OUT / f"any_two_{part}_cnn.csv")
            v = v[(v.condition == "clean") & (v.rule == "at most two electrodes")]
            for site, q in t.groupby("site", sort=False):
                e = [q[q.kind == k] for k in SIGN]
                u = v[v.site == site].mean(numeric_only=True)
                rows.append([names[f"{site}_{part}"], *(f"{num(g.error.mean())} ({num(g.least.min())} to {num(g.largest.max())})" for g in e), num(u.certified_positive), num(u.certified_negative)])
    return ["Data", "Error, positive statements: mean of the pairs, smallest and largest pair of any seed", "Error, negative statements", "Stated positive, undisturbed", "Stated negative, undisturbed"], rows


@table("assumption_real")
def assumption_real():
    """Real pairs in and outside the assumption, all rules, without and with the test of Theorem 4."""
    t, rows = seeds("natural/assumption_{}_methods.csv").query("disturbed == 'natural'"), []
    names = {"develop": "one electrode, 575 pairs", "warning": "warning without a lead, 297 pairs", "several": "several electrodes, 153 pairs", "reversal": "arm leads interchanged, 54 pairs", "whole": "whole recording, 297 pairs"}
    for r, name in names.items():
        for m, q in t[t.condition == r].groupby("method", sort=False):
            v = q.mean(numeric_only=True)
            rows.append([name, SHOWN[m], *(f"{num(v[c])} / {num(v[c + '_tested'])}" for c in ("certified_positive", "certified_negative", "contradicted", "missed"))])
    return ["Pairs", "Rule", *(f"{c}, without / with the test" for c in ("Stated, positive", "Stated, negative", "Not confirmed", "Missed"))], rows


@table("mixture")
def mixture():
    rows = []
    for name, path in (("PTB-XL, fold 9", "{}/assumption_share.csv"), ("MIMIC-IV-ECG, injected", "natural/assumption_{}_share.csv")):
        t = seeds(path).groupby(["share_two", "method"], sort=False).mean(numeric_only=True)
        for (s, m), r in t.iterrows():
            if m in ("certificate", "one view per electrode", "repaired margin", "no protection"):
                rows.append([name, f"{s:g}", SHOWN[m], num(r.certified_positive), num(r.wrong_positive), num(r.wrong_negative), num(r.certified_positive_tested), num(r.wrong_positive_tested), num(r.wrong_negative_tested)])
    return ["Data", "Share with two disturbed electrodes", "Rule", "Stated, positive", "Wrong, positive", "Wrong, negative", "Stated, positive, with the test", "Wrong, positive, with the test", "Wrong, negative, with the test"], rows


ROLE = dict(develop="named electrode, development", reversal="arm leads interchanged", whole="whole recording", warning="warning without a lead", several="several electrodes")


@table("assumption")
def assumption():
    rows = []
    for name, path in (("PTB-XL, fold 9", "{}/assumption.csv"), ("MIMIC-IV-ECG", "natural/assumption_{}.csv")):
        t = seeds(path)
        for (c, k), q in t.groupby(["condition", "disturbed"], sort=False):
            rows.append([name, ARTEFACT.get(c, ROLE.get(c, c)), k, int(q.recordings.iloc[0]), spread(q.withheld_scores), spread(q.withheld_flat), spread(q.withheld)])
    return ["Data", "Artefact or pairs", "Disturbed electrodes", "Recordings", "Withheld by the scores", "by flat leads", "together"], rows


def labels(site, name, prefix=""):
    t = seeds("{}/" + prefix + name + ".csv")
    t, rows = t[t.site == site], []
    cols = ("auc", "sensitivity", "precision", "guaranteed_positive", "guaranteed_negative", "certified_positive", "certified_negative", "missed", "false", "missed_any", "false_any")
    each, pooled = t[~t.label.str.contains("mean of|pooled")], t[t.label == "pooled"].mean(numeric_only=True)
    m, least = each.groupby("label", sort=False).mean(numeric_only=True), each.groupby("label", sort=False).positive_decisions.min()
    often = least[least >= 20].index                                # 20 or more positive decisions with every network
    good = [q for q in often if m.loc[q].get("precision", np.nan) >= 0.5]
    for q, r in m.iterrows():
        rows.append([q, int(round(r.positive_decisions)), *(num(r.get(c)) for c in cols)])
    for what, use in ((f"mean of the {len(often)} labels with 20 or more", often), (f"mean of the {len(good)} of them with a precision of 0.5 or more", good)):
        rows.append([what, "", *(num(m.loc[use, c].mean()) if c in m else "" for c in cols)])
    rows.append(["all decisions together", int(round(pooled.positive_decisions)), *(num(pooled.get(c)) for c in cols)])
    return ["Label", "Positive decisions", "AUC", "Sensitivity", "Precision", "Guaranteed, positive", "Guaranteed, negative", "Stated, positive", "Stated, negative", "Missed", "False", "Missed, any waveform", "False, any waveform"], rows


@table("labels_ptbxl")
def labels_ptbxl():
    return labels("PTB-XL", "labels")


@table("labels_closed")
def labels_closed():
    return labels("PTB-XL", "labels", "held_")


@table("labels_hospital")
def labels_hospital():
    return labels("MIMIC-IV-ECG", "labels")


@table("labels_hospital_thresholds")
def labels_hospital_thresholds():
    return labels("MIMIC-IV-ECG", "labels", "site_thresholds_")


@table("use")
def use():
    t, rows = pd.read_csv(CHECK / "use_cnn.csv"), []
    for (a, m), q in t.groupby(["applied", "method"], sort=False):
        if m == "repeat the ECG" and "alarm" in a:                 # its numbers come from all clean pairs, not from patients with an alarm
            continue
        q = q.mean(numeric_only=True)
        rows.append([a, SHOWN.get(m, m), num(q.disturbed), num(q.open, 0), num(q.findings_stated, 1), num(q.contradicted, 1), num(q.avoided, 1), num(q.open_per_avoided, 1)])
    return ["Applied to", "Rule", "Share disturbed", "Open decisions per 100 ECGs", "Findings stated", "Statements that the repeat contradicts", "Contradictions avoided", "Open decisions per contradiction avoided"], rows


@table("issued")
def issued():
    t = pd.read_csv(CHECK / "issued_cnn.csv")
    return ["Data", "Rule", "Positive statements per ECG", "wrong among them, allowed", "measured", "Negative statements per ECG", "wrong among them, allowed", "measured", "Open decisions per ECG"], [
        [r["data"], SHOWN[r.method], num(r.positive_per_ecg, 2), num(r.wrong_share_allowed_positive), num(r.wrong_share_positive), num(r.negative_per_ecg, 1), num(r.wrong_share_allowed_negative), num(r.wrong_share_negative), num(r.open_per_ecg, 2)] for _, r in t.iterrows()]


def bounds(path, arch):
    t = seeds(path, arch)
    return t[(t.electrode == "all") & (t.rule == "certificate")]


@table("networks")
def networks():
    """Other networks and training schemes: guaranteed share, error of the disturbed electrode, certified share of the certificate and of its rivals; mean over the seeds that exist."""
    level = lambda arch: pd.read_csv(CHECK / f"level_{arch}.csv").query("rule == 'certificate'")
    rows = []
    for arch, name in NETWORKS.items():
        for data, share, cases in (("PTB-XL, fold 9", lambda: bounds("{}/bound.csv", arch), "{}/artefacts.csv"), ("MIMIC-IV-ECG", lambda: level(arch), "natural/injected_{}_site.csv")):
            try:
                c = seeds(cases, arch)
            except FileNotFoundError:
                continue
            complete = set(KINDS) <= set(c.artefact)                  # a run that has not finished shows only what is read on undisturbed recordings
            c = c[c.artefact.isin(KINDS)].groupby("method", sort=False)[[f"{a}_{k}" for a in ("certified", "wrong") for k in SIGN]].mean()
            try:
                b = share().mean(numeric_only=True)
            except FileNotFoundError:
                b = {}
            head = [name, data, len(seeds(cases, arch).seed.unique()), *(num(b.get(f"{a}_{k}")) for a in ("guaranteed", "wrong") for k in SIGN)]
            if not complete:
                rows.append([*head, "run not finished", *[""] * 6])
                continue
            e = pd.read_csv(OUT / f"library_{arch}.csv")
            e = e[(e.data == ("hospital" if "MIMIC" in data else "fold 9")) & (e.calibration == "each") & (e.library == "nine kinds") & e.artefact.isin(KINDS)].groupby("method")[[f"certified_{k}" for k in SIGN]].mean()
            pair = lambda t, q: f"{t.loc[q, 'certified_positive']:.3f} / {t.loc[q, 'certified_negative']:.3f}"
            rows.append([*head, *(pair(c, q) for q in ("certificate", "one view per electrode")), *(pair(v, q) for q in ("output margin", "repaired margin") for v in (c, e)),
                         f"{c.loc['no protection', 'wrong_positive']:.3f} / {c.loc['no protection', 'wrong_negative']:.3f}"])
    return ["Network", "Data", "Seeds", "Guaranteed, positive", "negative", "Error, positive", "negative", "Stated under nine kinds, positive / negative: certificate", "one view", *(SHOWN[f"{q}{w}"] for q in ("output margin", "repaired margin") for w in ("", ", each kind")), "Recordings with a wrong decision, no protection"], rows


@table("networks_together")
def networks_together():
    t = pd.read_csv(CHECK / "networks_cnn.csv")
    return ["Data", "Recordings", "Decisions", "Number that all three networks share", "Share of all", "Certified by none", "by one", "by two", "by three", "Opposite certificates of two networks"], [
        [r["data"], ARTEFACT.get(r.recordings, r.recordings), r.kind, int(r.decisions_shared), *(num(r[c]) for c in ("share_of_all", "certified_by_0", "certified_by_1", "certified_by_2", "certified_by_3", "contradiction_between_networks"))] for _, r in t.iterrows()]


@table("run_time")
def run_time():
    t = pd.read_csv(OUT / "run_time_cnn_1.csv")
    return ["Step, one recording", "Median, ms", "10 % to 90 % point, ms", "Numbers kept", "Megabytes"], [[r.step, num(r.median_ms, 1), f"{r.p10_ms:.1f} to {r.p90_ms:.1f}", int(r.numbers_kept), num(r.megabytes, 1)] for _, r in t.iterrows()]


def levels(part):
    t = pd.read_csv(OUT / f"levels_{part}_cnn.csv").groupby(["method", "alpha"], sort=False).mean(numeric_only=True)
    rows = [[SHOWN[m], f"{a:g}", *(num(r[c]) for c in ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "wrong_positive_largest", "wrong_negative_largest", "wrong_positive_largest_unseen", "wrong_negative_largest_unseen"))] for (m, a), r in t.iterrows() if m in SHOWN]
    return ["Rule", "Level", "Stated, positive", "Stated, negative", "Wrong, mean over the kinds, positive", "negative", "Largest wrong share, positive", "negative", "of a kind never seen, positive", "negative"], rows


@table("levels_development")
def levels_development():
    return levels("test")


@table("levels_closed")
def levels_closed():
    return levels("held")


@table("levels_equal")
def levels_equal():
    """Every rule against the certificate at the same largest wrong share over the fifteen kinds: the curve of the certificate over its five levels, interpolated in the logarithm of the error, for every data set and network."""
    t, rows = pd.read_csv(OUT / "levels_held_cnn.csv"), []
    for kind in SIGN:
        for (site, seed), q in t.groupby(["site", "seed"]):
            c = q[q.method == "certificate"].sort_values("alpha")
            x = np.log(np.maximum(c[f"wrong_{kind}_largest"].values, 1e-4))
            for r in q[q.method.isin(["repaired margin", "output margin", "one view per electrode"]) & (q.alpha <= 0.05)].itertuples():
                e, v = getattr(r, f"wrong_{kind}_largest"), getattr(r, f"certified_{kind}")
                v0 = np.interp(np.log(e), x, c[f"certified_{kind}"].values, left=np.nan, right=np.nan) if e > 0 else np.nan
                rows.append(dict(kind=kind, method=r.method, alpha=r.alpha, site=site, error=e, other=v, certificate=v0, difference=v0 - v, n=float(np.isfinite(v0))))
    d = pd.DataFrame(rows)
    g = d.groupby(["kind", "method", "alpha", "site"], sort=False).agg(error=("error", "mean"), other=("other", "mean"), certificate=("certificate", "mean"), difference=("difference", "mean"), n=("n", "sum")).groupby(["kind", "method", "alpha"], sort=False)
    m, lo, hi, n = g.mean(), g.difference.min(), g.difference.max(), g.n.sum()
    return ["Statements", "Rule", "Its level", "Its largest wrong share", "Stated by the rule", "Stated by the certificate at this error", "Difference, range over the data sets", "Of 18 data sets and networks in the range of the curve"], [
        [k, SHOWN[q], f"{a:g}", num(r.error), num(r.other), num(r.certificate), f"{r.difference:+.3f} ({lo[k, q, a]:+.3f} to {hi[k, q, a]:+.3f})", int(n[k, q, a])] for (k, q, a), r in m.iterrows()]


@table("reader_held_out")
def reader_held_out():
    t = pd.read_csv(CHECK / "heldout_cnn.csv").groupby("reader", sort=False).mean(numeric_only=True)
    c = [f"{a}_{k}" for a in ("guaranteed", "wrong", "certified") for k in SIGN]
    return ["Reader fitted on", "Recordings", "Guaranteed, positive", "negative", "Error, positive", "negative", "Stated under artefacts, positive", "negative"], [[q, int(r.fitting_recordings), *(num(r[x]) for x in c)] for q, r in t.iterrows()]


@table("quiet")
def quiet():
    t = pd.read_csv(CHECK / "quiet_cnn.csv").groupby("calibration", sort=False).mean(numeric_only=True)
    return ["Critical values from", "ECGs", "Guaranteed, positive", "negative", "Error, positive", "negative"], [[q, int(r.ecgs), *(num(r[c]) for c in ("guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"))] for q, r in t.iterrows()]


@table("lost")
def lost():
    t = pd.read_csv(CHECK / "lost_cnn.csv")
    return ["Pairs", "Electrode named", "ECGs", "Samples lost", "in a lead that the electrode does not explain", "A lead without signal", "in a lead that the electrode does not explain"], [
        [dict(confirm="test pairs", develop="development pairs")[r.role], "limb" if r.limb else "precordial", int(r.ecgs), *(num(r[c]) for c in ("lost_samples", "lost_elsewhere", "without_signal", "without_signal_elsewhere"))] for _, r in t.iterrows()]


@table("wrong_certificates")
def wrong_certificates():
    """Which certificates are wrong: distance of the decision from its threshold on the clean recording, the labels concerned."""
    t, rows = seeds("{}/errors.csv"), []
    for (site, kind), q in t.groupby(["site", "kind"], sort=False):
        top = q.label.value_counts(normalize=True)
        rows.append([site, kind, int(len(q) / q.seed.nunique()), num(q.distance.median(), 2), num(q.median_distance_of_all.mean(), 2), ", ".join(f"{a} {v:.2f}" for a, v in top.iloc[:4].items())])
    return ["Data", "Certificates", "Wrong certificates per network, nine artefacts", "Median distance of the decision from its threshold", "the same, all decisions of that sign", "Labels with the largest shares"], rows


@table("strength")
def strength():
    t = pd.read_csv(CHECK / "strength_cnn.csv")
    more = {"develop": "development pairs", "confirm": "test pairs", "em_6": "electrode motion, 6 dB", "em_12": "electrode motion, 12 dB", "em_-12": "electrode motion, -12 dB", "em_-18": "electrode motion, -18 dB"}
    q = lambda r, c: "" if not np.isfinite(r[f"{c}_median"]) else f"{r[f'{c}_median']:.2f} ({r[f'{c}_q1']:.2f} to {r[f'{c}_q3']:.2f})"
    return ["Data", "Artefact", "Recordings", "Lead without signal", "RMS in the lead that shows the electrode best, disturbed over undisturbed", "Potential at the electrode that the others do not explain"], [[r["data"], more.get(r.kind, ARTEFACT.get(r.kind, r.kind)), int(r.recordings), num(r.without_signal), q(r, "lead"), q(r, "electrode")] for _, r in t.iterrows()]


@table("bundle")
def bundle():
    t, rows = pd.read_csv(CHECK / "bundle_cnn.csv"), []
    for (a, m), q in t.groupby(["label", "method"], sort=False):
        q = q.mean(numeric_only=True)
        rows.append([a, SHOWN[m], int(q.ecgs), int(q.stated_by_the_cart), num(q.auc), num(q.coverage), num(q.positive_retention), num(q.positive_detection), num(q.selective_error)])
    return ["Label", "Rule", "ECGs", "Stated by the cart", "AUC", "Coverage", "Positive retention", "Positive detection", "Selective error"], rows


@table("electrodes")
def electrodes():
    """Guaranteed share and error of the disturbed electrode, one row per electrode, development fold."""
    t = seeds("{}/bound.csv")
    t, rows = t[t.rule == "certificate"], []
    for e, q in t.groupby("electrode", sort=False):
        rows.append(["mean of the nine" if e == "all" else e, *(spread(q[c]) for c in ("guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"))])
    return ["Disturbed electrode", "Guaranteed, positive", "Guaranteed, negative", "Error, positive", "Error, negative"], rows


@table("faults")
def faults():
    t, rows = pd.read_csv(CHECK / "faults_cnn.csv"), []
    for role, name in (("develop", "development pairs"), ("confirm", "test pairs, post hoc")):
        for (g, m), q in t[t.role == role].groupby(["group", "method"], sort=False):
            q = q.mean(numeric_only=True)
            d = [f"{q[f'{c}_difference']:+.3f} ({q[f'{c}_low']:+.3f} to {q[f'{c}_up']:+.3f})" if np.isfinite(q[f"{c}_difference"]) else "" for c in ("certified_positive", "certified_negative")]
            rows.append([name, g, int(q.pairs), SHOWN[m], *(num(q[c]) for c in ("certified_positive", "certified_negative", "not_confirmed", "missed")), *d])
    return ["Pairs", "Raw record of the disturbed ECG", "Pairs", "Rule", "Stated, positive", "Stated, negative", "Not confirmed", "Missed", "Certificate minus this rule, positive, mean of the seeds", "negative"], rows


@table("statements")
def statements():
    t, seen = pd.read_csv(NAT / "statements.csv"), {"one electrode explains the named leads": "yes", "warning, no lead named": "unknown"}
    return ["Statement of the cart", "ECGs", "Share of the ECGs with a statement", "Share of all ECGs", "One electrode can explain it"], [[r.kind, int(r.ecgs), num(r.share_of_flagged), num(r.share_of_all, 4), seen.get(r.kind, "no")] for _, r in t.iterrows()] + [["all", int(t.ecgs.sum()), "1.000", num(t.share_of_all.sum(), 4), ""]]


PAIRS = {"warning": "warning without a lead", "several": "leads of several electrodes"}


@table("unknown_hypotheses")
def unknown_hypotheses():
    """N1 and N2 of the second protocol, and the same comparisons on the pairs with several disturbed electrodes, for which no hypothesis was set."""
    t, rows = pd.read_csv(NAT / "unknown_cnn_hypotheses.csv"), []
    for (r, h, q), g in t.groupby(["role", "hypothesis", "quantity"], sort=False):
        rows.append([PAIRS[r], h if r == "warning" else f"as {h}, no hypothesis", q.replace("_", " "), *("; ".join(num(v) for v in g[c]) for c in ("certificate", "reference")), "; ".join(f"{v:+.3f}" for v in g.upper), f"< {g.limit.iloc[0]:g}", ", ".join("yes" if v else "no" for v in g.holds)])
    return ["Pairs", "Hypothesis", "Quantity", "Certificate, seeds 0; 1; 2", "Reference", "Upper one-sided 95 % limit of the difference", "Criterion", "Holds"], rows


@table("unknown")
def unknown():
    t, rows = pd.read_csv(NAT / "unknown_cnn_table.csv"), []
    for (r, g, m), q in t.groupby(["role", "group", "method"], sort=False):
        if m in SHOWN and (g == "all" or m in ("certificate", "one view per electrode", "repaired margin")):
            v = q.mean(numeric_only=True)
            rows.append([PAIRS[r], g, SHOWN[m], int(v.pairs), *(num(v[c]) if c in v and v[c] == v[c] else "" for c in ("certified_positive", "certified_negative", "not_confirmed", "clean_not_confirmed", "up_not_confirmed_same_rule", "missed", "clean_missed", "up_missed_same_rule", "open_per_ecg", "contradicted_per_ecg"))])
    return ["Pairs", "Group", "Rule", "Number", "Stated, positive", "Stated, negative", "Not confirmed", "same rule, undisturbed ECG", "upper limit of the excess", "Missed", "same rule, undisturbed ECG", "upper limit of the excess", "Open decisions per ECG", "Contradicted per ECG"], rows


@table("unknown_rules")
def unknown_rules():
    """The comparisons of N1 and N2 for every rule, post hoc: whether the test tells the rules apart. Shares are means over the seeds, limits the largest of the seeds."""
    t, rows = pd.read_csv(NAT / "unknown_cnn_table.csv").query("group == 'all'"), []
    for (r, m), q in t.groupby(["role", "method"], sort=False):
        if m in SHOWN:
            v, up = q.mean(numeric_only=True), lambda c: f"{q[c].max():+.3f}" if q[c].notna().any() else ""
            rows.append([PAIRS[r], SHOWN[m], int(v.pairs), *(x for k in ("not_confirmed", "missed") for x in (num(v[k]), up(f"up_{k}_undisturbed"), up(f"up_{k}_unprotected") if m != "no protection" else "", num(v[f"clean_{k}"]), up(f"up_{k}_same_rule"))), num(v.certified_positive), num(v.certified_negative)])
    return ["Pairs", "Rule", "Number", *(x for k in ("Not confirmed", "Missed") for x in (k, "N1, upper limit", "N2, upper limit", "same rule, undisturbed ECGs", "upper limit of the excess")), "Stated, positive", "Stated, negative"], rows


@table("unknown_size")
def unknown_size():
    """Pairs by the size of the disturbance without the decoder: largest unexplained potential of the nine electrodes, disturbed ECG over repeat; strong above the 95 % point of clean pairs."""
    t, rows, names = pd.read_csv(NAT / "unknown_size_cnn.csv"), [], PAIRS | {"develop": "one electrode, development"}
    for (r, g, m), q in t.groupby(["role", "group", "method"], sort=False):
        v = q.mean(numeric_only=True)
        rows.append([names[r], g, int(v.pairs), num(v.size_median, 2), num(v.alarms), SHOWN[m], *(num(v[c]) for c in ("certified_positive", "certified_negative", "not_confirmed", "missed")),
                     f"{v.certified_positive_difference:+.3f} ({q.certified_positive_low.min():+.3f} to {q.certified_positive_up.max():+.3f})" if m != "certificate" else ""])
    return ["Pairs", "Size", "Number", "Median size", "Alarms of the decoder", "Rule", "Stated, positive", "Stated, negative", "Not confirmed", "Missed", "Certificate minus this rule, stated positive, widest interval of the seeds"], rows


@table("unknown_paired")
def unknown_paired():
    t, rows = pd.read_csv(NAT / "unknown_cnn_paired.csv"), []
    for (r, q, m), g in t.groupby(["role", "quantity", "against"], sort=False):
        rows.append([PAIRS[r], q.replace("_", " "), SHOWN[m], num(g.certificate.mean()), num(g.other.mean()), f"{g.difference.mean():+.3f}", f"{g.low.min():+.3f} to {g.up.max():+.3f}"])
    return ["Pairs", "Quantity", "Compared with", "Certificate", "Other", "Difference", "Widest 95 % interval of the seeds"], rows


@table("proportions")
def proportions():
    t, rows = pd.read_csv(CHECK / "proportions_cnn.csv"), []
    names = {"develop": "one electrode", "reversal": "limb leads interchanged", "whole": "whole recording", "several": "several electrodes", "warning": "warning, no lead named", "all in their proportions": "all in their proportions"}
    for (r, m), q in t.groupby(["role", "method"], sort=False):
        a, b = (q[q.test == x].mean(numeric_only=True) for x in ("without the test", "with the test"))
        rows.append([names[r], int(a.ecgs), SHOWN.get(m, m), *(f"{a[c]:.1f} / {b[c]:.1f}" for c in ("open", "findings_stated", "contradicted_present", "contradicted_absent"))])
    for (r, m), q in pd.read_csv(CHECK / "undisturbed_cnn.csv").groupby(["apart", "method"], sort=False):
        v = q.mean(numeric_only=True)
        rows.append([f"two undisturbed ECGs, {r}", int(v.ecgs), SHOWN.get(m, m), *(f"{v[c]:.1f}" for c in ("open", "findings_stated", "contradicted_present", "contradicted_absent"))])
    return ["Statement of the cart", "ECGs read", "Rule", "Open decisions per 100 ECGs, without / with the test", "Findings stated and confirmed", "Findings stated, not in the repeat", "Findings of the repeat stated as absent"], rows


@table("reference")
def reference():
    """Share that any test on the views without F could certify if the reader's log-odds were exact: a value of the reader, not a limit of the data."""
    t = seeds("{}/reference.csv").groupby("electrode", sort=False).mean(numeric_only=True)
    return ["Disturbed electrode", "Level per label, positive", "one level for all labels, positive", "Level per label, negative", "one level for all labels, negative"], [["mean of the nine" if e == "all" else e, *(num(r[c]) for c in ("per_label_positive", "one_positive", "per_label_negative", "one_negative"))] for e, r in t.iterrows()]


@table("reliability")
def reliability():
    t = seeds("{}/reliability.csv")
    m, rows = t.groupby(["site", "views"], sort=False)[["brier", "brier_of_the_frequency"]].mean(), []
    for (s, v), r in m.iterrows():
        q = t[(t.site == s) & (t.views == v)].groupby("bin")[["predicted", "observed"]].mean()
        rows.append([s, v, num(r.brier, 4), num(r.brier_of_the_frequency, 4), "; ".join(f"{a:.2f}, {b:.2f}" for a, b in q[(q.predicted > 0.005) & (q.predicted < 0.995)].values)])
    return ["Data", "Views", "Brier score", "the same, frequency of the label alone", "Predicted, observed share by tenth of the predictions between 0.005 and 0.995"], rows


@table("exact")
def exact():
    """Networks run on the whole disturbed recording, nothing copied from the clean one."""
    t = pd.read_csv(CHECK / "exact_cnn.csv").groupby("artefact", sort=False)
    return ["Artefact", "Recordings, three seeds", "Statements", "Different from the stored ones", "Tests of the disturbed electrode", "Different from the clean recording", "Largest gap in log-odds"], \
        [[ARTEFACT[k], int(q.recordings.sum()), f"{q.statements.sum():,}", int(q.different.sum()), f"{q.tests_of_the_disturbed_electrode.sum():,}", int(q.tests_that_differ_from_the_clean_recording.sum()), num(q.largest_gap_log_odds.max(), 4)] for k, q in t]


@table("tie")
def tie():
    t = pd.read_csv(CHECK / "tie_cnn.csv")
    return ["Data", "Decisions", "Guaranteed, seeds 0; 1; 2", "Excluded by the condition"], [[d, k, "; ".join(f"{v:,}" for v in q.guaranteed), "; ".join(str(v) for v in q.excluded)] for (d, k), q in t.groupby(["data", "kind"], sort=False)]


def write(name, head, rows):
    f = OUT / "report"
    f.mkdir(exist_ok=True)
    rows = [[num(c) for c in r] for r in rows]
    assert all(len(r) == len(head) for r in rows), (name, len(head), {len(r) for r in rows})
    md = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"
    safe = lambda c: c.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace(">", "$>$").replace("<", "$<$").replace(" -", " $-$").replace("(-", "($-$").replace("+", "$+$")
    tex = " \\\\\n".join(" & ".join(safe(c) for c in r) for r in rows) + " \\\\\n"
    (f / f"{name}.md").write_bytes(md.encode("utf-8"))
    (f / f"{name}.tex").write_bytes(("% " + " | ".join(head) + "\n" + tex).encode("utf-8"))
    return md


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    missing, old = [], []
    for name in a.names or TABLES:
        try:
            md = write(name, *TABLES[name]())
        except FileNotFoundError as e:
            missing.append(f"{name} ({str(e).split('certificate')[-1].strip(chr(92) + chr(39) + '/')})")
            continue
        except (KeyError, AttributeError) as e:                     # a file of an earlier version of its script: to be written again
            old.append(f"{name} ({type(e).__name__}: {e})")
            continue
        if a.show:
            print(f"\n## {name}\n{md}")
    print(f"written: {len(a.names or TABLES) - len(missing) - len(old)}\nfiles missing for: {', '.join(missing) or 'none'}\ncolumns missing for: {', '.join(old) or 'none'}")
    raise SystemExit(bool(old))
