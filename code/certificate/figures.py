"""Result figures of the paper: vector PDF and PNG with 600 dpi in results/certificate/figures.

closed     fifteen artefacts on the six data sets that chose nothing: certified shares and errors per artefact, mean over the data sets with their range
sites      error of the disturbed electrode, any waveform, with critical values from the site and from PTB-XL; error and guaranteed share against the number of ECGs of the site
levels     certified share against the largest error, every rule at levels from 0.01 to 0.20
deceive    waveforms optimised against the decision: share of the statements that are right, open and wrong
repeats    really disturbed ECGs: agreement with the clean repeat against the certified share, every rule at levels from 0.005 to 0.4
library    margins against the number of artefact kinds in their calibration, both calibrations; certificate and one view per electrode, which need none; fold 9, development data
example    one really disturbed ECG beside the clean ECG of the same patient, with the decisions of the classifier and the certificate
Usage: figures.py closed|sites|levels|deceive|repeats|library [--arch cnn --seeds 0 1 2]; figures.py example --folder <MIMIC folder> --pair <number>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from artefacts import KINDS, UNSEEN
from recordings import OUT

ACCENT, DARK, MID, LIGHT = "#0969DA", "#1F2328", "#57606A", "#8C959F"
STYLE = {"certificate": (ACCENT, "o", "certificate"), "one view per electrode": (MID, "s", "one view per electrode"), "without evidence term": (LIGHT, "v", "without evidence term"),
         "without pair views": (LIGHT, "^", "without pair views"), "electrode known": (DARK, "^", "electrode known"), "output margin": (MID, "x", "output margin"), "repaired margin": (DARK, "D", "margin after repair"),
         "output margin, one artefact": (LIGHT, "x", "output margin, one artefact"), "repaired margin, one artefact": (LIGHT, "D", "margin after repair, one artefact"), "quality gate": (LIGHT, "*", "quality gate"),
         "no protection": (LIGHT, "+", "no protection"), "output margin, each kind": (MID, "x", "output margin, per artefact"), "repaired margin, each kind": (DARK, "D", "margin after repair, per artefact")}
NAMES = {"clean": "none", "em_-6": "electrode motion", "ma_-6": "muscle", "step_-6": "step", "other_-6": "ECG of another person", "tremor_-6": "tremor", "white_-6": "white noise", "flat": "lead without signal",
         "em_0": "electrode motion, 0 dB", "moved": "displaced electrode", "wander_-6": "baseline drift", "wander_-12": "baseline drift, \u221212 dB", "pulse_12": "arterial pulse, 0.2 mV", "pulse_0": "arterial pulse, 0.75 mV", "gaps": "contact lost at times", "touch": "touching electrodes"}
PLACE = {"ptbxl": "PTB-XL, fold 10", "georgia": "Georgia", "chapman_shaoxing": "Chapman-Shaoxing", "ningbo": "Ningbo", "cpsc_2018": "CPSC 2018", "sph": "Shandong"}
PLACE_OF = {"ptbxl": "fold 10"}
WIDTH = 153 / 25.4                                                  # text width of the journal in inches
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": MID, "axes.linewidth": 0.7, "text.color": "black", "axes.labelcolor": "black",
                     "axes.titlesize": 8, "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.color": "black", "ytick.color": "black", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "savefig.dpi": 600})


def per_artefact(arch, seeds, closed=True):
    """The margins with the level per artefact (library.py), shaped like the tables of the other rules."""
    t = pd.read_csv(OUT / f"library_{arch}.csv")
    t = t[(t.calibration == "each") & (t.library == "nine kinds") & t.seed.isin(seeds) & t.data.isin([PLACE_OF.get(q, q) for q in PLACE] if closed else ["fold 9"])]
    return t.assign(site=t.data.replace({v: k for k, v in PLACE_OF.items()}), method=t.method + ", each kind")


def store(fig, name):
    """Full width of the text, no empty space above and below."""
    f = OUT / "figures"
    f.mkdir(exist_ok=True)
    fig.canvas.draw()
    b = fig.get_tightbbox(fig.canvas.get_renderer())
    box = Bbox.from_extents(0, b.y0 - 0.02, fig.get_figwidth(), b.y1 + 0.02)
    fig.savefig(f / f"{name}.pdf", bbox_inches=box)
    fig.savefig(f / f"{name}.png", dpi=600, bbox_inches=box)
    print(f / f"{name}.png", f"{box.height:.2f} of {fig.get_figheight():.2f} in, from {b.x0:.2f} to {b.x1:.2f}", flush=True)


def legend(fig, axes, ncol, order=None):
    h, l = [], []
    for a in axes:
        for u, v in zip(*a.get_legend_handles_labels()):
            if v not in l:
                h.append(u), l.append(v)
    if order:
        h, l = [h[l.index(q)] for q in order], list(order)
    fig.legend(h, l, loc="outside upper left", ncol=ncol, handletextpad=0.4, columnspacing=1.6)


def closed(arch, seeds):
    from second import tables
    level, cases = tables(arch, seeds)
    c = pd.concat([cases[cases.calibration == "own"], per_artefact(arch, seeds)]).groupby(["site", "method", "artefact"]).mean(numeric_only=True)
    out, fix = "output margin, each kind", "repaired margin, each kind"
    g = level[(level.calibration == "own") & (level.rule == "certificate")].groupby("site").mean(numeric_only=True).mean()
    x = [*KINDS, *UNSEEN]
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 5.4), sharex=True, layout="constrained")
    for a, col, methods, title in ((ax[0, 0], "certified_positive", ["certificate", "one view per electrode", out, fix], "Positive decisions stated"),
                                   (ax[0, 1], "certified_negative", ["certificate", "one view per electrode", out, fix], "Negative decisions stated"),
                                   (ax[1, 0], "wrong_positive", ["certificate", "one view per electrode", out, fix], "Recordings with a wrong positive statement"),
                                   (ax[1, 1], "wrong_negative", ["certificate", "one view per electrode", out, fix], "Recordings with a wrong negative statement")):
        for i, m in enumerate(methods):
            q = np.array([c.loc[(s, m)][col].reindex(x).values for s in PLACE])
            colour, mark, label = STYLE[m]
            pos = np.arange(len(x)) + (i - 1.5) * 0.2
            a.vlines(pos, q.min(axis=0), q.max(axis=0), color=colour, lw=0.9, zorder=2)
            a.plot(pos, q.mean(axis=0), ls="none", marker=mark, ms=3.8, color=colour, label=label, zorder=4 if m == "certificate" else 3)
        a.axvline(len(KINDS) - 0.5, color=LIGHT, lw=0.7)
        a.set_title(title)
        a.set_ylabel("share of the decisions" if "certified" in col else "share of the recordings")
        if "certified" in col:
            a.axhline(g[col.replace("certified", "guaranteed")], color=ACCENT, lw=0.9, ls=(0, (4, 2)), label="guaranteed for every waveform")
            a.set_ylim((0, 1.02) if "positive" in col else (0.5, 1.01))
        else:
            a.axhline(0.05, color="black", lw=0.9, ls=":")
            a.set_ylim(0, None)
            a.set_xticks(range(len(x)), [NAMES[q] for q in x], rotation=48, ha="right", rotation_mode="anchor")
    top = ax[1, 0].get_ylim()[1] * 1.08                             # room for the two words above the longest range
    ax[1, 0].set_ylim(0, top)
    ax[1, 0].text(len(KINDS) - 0.7, top * 0.985, "margins calibrated on these", ha="right", va="top", fontsize=7)
    ax[1, 0].text(len(KINDS) - 0.3, top * 0.985, "never seen", ha="left", va="top", fontsize=7)
    legend(fig, (ax[0, 0], ax[1, 0]), 3)
    store(fig, f"closed_{arch}")


def sites(arch, seeds):
    from second import tables
    level = tables(arch, seeds)[0]
    level = level[level.rule == "certificate"]
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 4.7), layout="constrained")
    y = np.arange(len(PLACE))[::-1]
    for a, kind in zip(ax[0], ("positive", "negative")):
        for way, face, label in (("own", ACCENT, "critical values from the site"), ("everything from PTB-XL", "white", "critical values from PTB-XL")):
            for u, s in zip(y, PLACE):
                q = level[(level.site == s) & (level.calibration == way)][f"wrong_{kind}"]
                if len(q):
                    a.plot([q.min(), q.max()], [u, u], color=ACCENT if way == "own" else MID, lw=1.1, zorder=2)
                    a.plot(q.mean(), u, "o", ms=5, mfc=face, mec=ACCENT if way == "own" else MID, mew=1.0, zorder=3, label=label if u == 0 else None)
        a.axvline(0.05, color="black", lw=0.9, ls=":")
        a.set_xlim(0, None)
        a.set_title(f"Error for every waveform, {kind} certificates")
        a.set_xlabel("share of the recordings")
        a.set_yticks(y, list(PLACE.values()) if kind == "positive" else [""] * len(y))
    t = pd.concat([pd.read_csv(OUT / "sites" / s / f"sizes_{arch}_s{q}.csv") for s in PLACE if s != "ptbxl" for q in seeds])
    t = t[t.calibration == "reader of the site"].groupby(["site", "recordings"]).mean(numeric_only=True)
    m = t.groupby("recordings").mean()
    for a, name, title, unit in ((ax[1, 0], "wrong", "Error by number of ECGs", "share of the recordings"), (ax[1, 1], "guaranteed", "Guaranteed share by number of ECGs", "share of the decisions")):
        for kind, ls, mark in (("positive", "-", "o"), ("negative", "--", "s")):
            a.plot(m.index, m[f"{name}_{kind}"], color=ACCENT, ls=ls, marker=mark, ms=3.8, lw=1.1, label=f"{kind} certificates")
            if name == "wrong":
                a.plot(m.index, m[f"wrong_{kind}_p95"], color=MID, ls=ls, marker=mark, ms=3.0, lw=0.9, label=f"{kind}, 95 % point over samples")
            else:
                a.fill_between(m.index, t[f"{name}_{kind}"].groupby("recordings").min(), t[f"{name}_{kind}"].groupby("recordings").max(), color=ACCENT, alpha=0.12, lw=0)
        a.set_xscale("log")
        a.set_xticks(m.index, [str(v) for v in m.index])
        a.minorticks_off()
        a.set_title(title)
        a.set_xlabel("clean ECGs of the site for the critical values")
        a.set_ylabel(unit)
        a.set_ylim(0, None if name == "wrong" else 1.0)
        a.legend()
    ax[1, 0].axhline(0.05, color="black", lw=0.9, ls=":")
    legend(fig, (ax[0, 0],), 2)
    store(fig, f"sites_{arch}")


def levels(arch, seeds, part="held"):
    t = pd.read_csv(OUT / f"levels_{part}_{arch}.csv")
    t = t[t.seed.isin(seeds)].groupby(["method", "alpha"]).mean(numeric_only=True)
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained")
    for a, kind in zip(ax, ("positive", "negative")):
        for m in ("certificate", "one view per electrode", "output margin", "repaired margin", "output margin, one artefact", "repaired margin, one artefact"):
            q, (c, mark, label) = t.loc[m], STYLE[m]
            a.plot(q[f"wrong_{kind}_largest"], q[f"certified_{kind}"], color=c, marker=mark, ms=3.6, lw=1.0, label=label, zorder=4 if m == "certificate" else 3)
            a.plot(q[f"wrong_{kind}_largest"].loc[0.05], q[f"certified_{kind}"].loc[0.05], "o", ms=9, mfc="none", mec=c, mew=0.8)
        if part == "held":
            for m, g in per_artefact(arch, seeds).query("artefact != 'clean'").groupby("method"):
                worst = g.groupby(["site", "seed"])[f"wrong_{kind}"].max().mean()
                a.plot(worst, g[f"certified_{kind}"].mean(), "s", ms=8, mfc="none", mec=STYLE[m][0], mew=0.8)
        a.axvline(0.05, color="black", lw=0.9, ls=":")
        a.set_xscale("log")
        a.set_xticks(*zip(*[(v, f"{v:g}") for v in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if a.get_xlim()[0] < v < a.get_xlim()[1]]))
        a.minorticks_off()
        a.set_xlabel("largest wrong share over the fifteen artefacts")
        a.set_ylabel("decisions stated, mean of the artefacts")
        a.set_title(f"{kind.capitalize()} statements")
    legend(fig, (ax[0],), 3)
    store(fig, f"levels_{part}_{arch}")


def deceive(arch, seeds):
    order = ["certificate", "one view per electrode", "electrode known", "repaired margin, each kind", "output margin, each kind", "no protection"]
    each = pd.read_csv(OUT / f"library_waveforms_{arch}.csv").query("calibration == 'each' and library == 'nine kinds'")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, layout="constrained")
    y = np.arange(len(order))[::-1]
    for a, aim, title in ((ax[0], "remove", "Positive decision attacked"), (ax[1], "create", "Negative decision attacked")):
        t = pd.concat([pd.read_csv(OUT / f"{arch}_s{s}" / f"worst_{aim}.csv") for s in seeds])
        e = each[(each.aim == aim) & each.seed.isin(seeds)]
        t = pd.concat([t, e.assign(method=e.method + ", each kind", certified_right=e.right, certified_wrong=e.wrong)]).groupby("method").mean(numeric_only=True).loc[order]
        right, wrong = t.certified_right.values, t.certified_wrong.values
        for u, r, w, m in zip(y, right, wrong, order):
            a.barh(u, r, color=ACCENT if m == "certificate" else LIGHT, height=0.62, label="stated, right" if m == "certificate" else None)
            a.barh(u, 1 - r - w, left=r, color="white", ec=LIGHT, lw=0.6, height=0.62, label="open" if m == "certificate" else None)
            a.barh(u, w, left=1 - w, color=DARK, height=0.62, label="stated, wrong" if m == "certificate" else None)
            if w > 0.004:
                a.text(1.01, u, f"{w:.2f}", va="center", fontsize=7)
        a.axvline(t.any_right.iloc[0], color="black", lw=0.9, ls=(0, (4, 2)), label="guaranteed for every waveform")
        a.set_xlim(0, 1.0)
        a.set_title(title)
        a.set_xlabel("share of the attacked decisions")
        a.set_yticks(y, [STYLE[m][2] for m in order])
        a.tick_params(axis="y", length=0)
    legend(fig, (ax[0],), 4, ("stated, right", "open", "stated, wrong", "guaranteed for every waveform"))
    store(fig, f"deceive_{arch}")


def repeats(arch, seeds, role="confirm", tag=""):
    read = lambda q: pd.read_csv(OUT / "natural" / f"agreement_{role}_{arch}{tag}_{q}.csv")
    c, t = read("curves"), read("table")
    c, t = c[c.seed.isin(seeds)].groupby(["method", "alpha"]).mean(numeric_only=True), t[t.seed.isin(seeds)].groupby("method").mean(numeric_only=True)
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.1), layout="constrained")
    for a, share, error, title, x, y in ((ax[0], "certified_positive", "not_confirmed", "Positive statements", "findings of the repeat stated as present", "positive statements not confirmed"),
                                         (ax[1], "certified_negative", "missed", "Negative statements", "absent findings of the repeat stated as absent", "findings of the repeat stated as absent")):
        for m in ("certificate", "one view per electrode", "output margin", "repaired margin"):
            q, (colour, mark, label) = c.loc[m], STYLE[m]
            a.plot(q[share], q[error], color=colour, marker=mark, ms=3.4, lw=1.0, label=label, zorder=4 if m == "certificate" else 3)
            a.plot(q[share].loc[0.05], q[error].loc[0.05], "o", ms=9, mfc="none", mec=colour, mew=0.8, zorder=5)
        q = pd.read_csv(OUT / "natural" / f"by_label_pairs_{arch}.csv").query("role == @role and labels == 'all labels'").set_index("method")
        for m in ("output margin, each kind", "repaired margin, each kind"):
            if m in q.index and not tag:
                a.plot(q.loc[m, share], q.loc[m, error], "s", ms=8, mfc="none", mec=STYLE[m][0], mew=0.8, zorder=5)
        for m, mark in (("electrode known", "^"), ("no protection", "+")):
            if m in t.index:
                a.plot(t.loc[m, share], t.loc[m, error], mark, ms=5.5, color=DARK, label=STYLE[m][2])
        a.plot(t.loc["undisturbed ECG, every decision stated", share], t.loc["undisturbed ECG, every decision stated", error], "P", ms=5, mfc="white", mec=DARK, label="undisturbed ECG, no protection")
        a.set_title(title)
        a.set_xlabel(x)
        a.set_ylabel(y)
        a.set_ylim(0, None)
    legend(fig, (ax[0],), 4)
    store(fig, f"repeats_{role}_{arch}{tag}")


def library(arch, seeds):
    t, v = pd.read_csv(OUT / f"library_curve_{arch}.csv"), pd.read_csv(OUT / f"library_{arch}.csv")
    t, v = t[t.seed.isin(seeds)], v[(v.data == "fold 9") & (v.library == "none") & v.seed.isin(seeds) & (v.artefact != "clean")]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    for a, col, title, unit in ((ax[0], "certified_positive", "Positive decisions stated, mean of the 15 artefacts", "share of the positive decisions"), (ax[1], "worst_positive", "Wrong positive statement, worst of the 15", "share of the recordings")):
        for m, colour, mark in (("repaired margin", DARK, "D"), ("output margin", LIGHT, "s")):
            for way, line, face, text in (("each", "-", colour, "per artefact"), ("joint", "--", "white", "joint")):
                g = t[(t.method == m) & (t.calibration == way)].groupby("kinds")[col].mean()
                a.plot(g.index, g, color=colour, ls=line, marker=mark, ms=3.4, mfc=face, mew=0.8, lw=1.0, label=f"{STYLE[m][2]}, {text}")
        for m, line, width in (("certificate", "-", 1.6), ("one view per electrode", ":", 1.4)):
            q = v[v.method == m]
            y = q.certified_positive.mean() if col == "certified_positive" else q.groupby(["seed", "artefact"]).wrong_positive.mean().groupby("seed").max().mean()
            a.axhline(y, color=ACCENT, ls=line, lw=width, label=STYLE[m][2])
        a.set(title=title, ylabel=unit, xlabel="artefacts in the calibration of the margin", xlim=(0.4, 15.6))
        a.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax[1].axhline(0.05, color="black", lw=0.8, ls=(0, (1, 2)))
    ax[1].text(0.55, 0.053, "level 0.05", ha="left", va="bottom", fontsize=7)
    ax[1].set_ylim(0, None)
    legend(fig, ax, 3)
    store(fig, f"library_{arch}")


def twelve(x):
    """Twelve leads from the eight independent ones."""
    i, ii = x[0], x[1]
    return dict(zip(["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"], [i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2, *x[2:]]))


LABEL = {"AF": "atrial fibrillation", "AFL": "atrial flutter", "IAVB": "first-degree AV block", "RBBB": "right bundle branch block", "IRBBB": "incomplete RBBB", "LBBB": "left bundle branch block", "LAnFB": "left anterior fascicular block",
         "LQRSV": "low QRS voltages", "NSIVCB": "intraventricular conduction delay", "NSR": "sinus rhythm", "PAC": "premature atrial beats", "PVC": "ventricular ectopic beats", "SB": "sinus bradycardia", "STach": "sinus tachycardia",
         "SA": "sinus arrhythmia", "TAb": "T wave abnormal", "TInv": "T wave inverted", "PR": "pacing rhythm", "STD": "ST depression"}


def example(folder, pair, arch, seed, reader, seconds=5.0):
    from natural import read
    from recordings import PTBXL
    folder = Path(folder)
    sel = pd.read_csv(folder / "selection.csv", dtype={"subject": str}, keep_default_na=False).set_index("pair").loc[pair]
    assert sel.role == "develop", "examples come from the development pairs"
    _, _, _, _, o = read(folder, sel.role, arch, seed, reader, quiet=True)
    i = int(np.flatnonzero(o["pairs"]["pair"].values == pair)[0])
    q, X = o["pairs"].iloc[i], np.load(folder / "X.npy", mmap_mode="r")
    first, second = (twelve(np.asarray(X[j], np.float32)) for j in (q.i, q.j))
    names, d, (cp, cn) = np.array(PTBXL().classes)[o["site"].use], o["d"][i], [r[i] for r in o["res"]["certificate"]]
    now = o["res"]["no protection"][0][i]
    hit = {"RA": ["I", "II", "aVR", "aVL", "aVF"], "LA": ["I", "III", "aVR", "aVL", "aVF"], "LL": ["II", "III", "aVR", "aVL", "aVF"]}.get(sel.electrode, [sel.electrode])
    fig = plt.figure(figsize=(WIDTH, 5.2), layout="constrained")
    g = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2])
    n, step = int(seconds * 100), 2.0
    for c, (leads, title) in enumerate(((first, f"Disturbed, cart names {sel.electrode}"), (second, f"Undisturbed, {int(round(sel.gap))} min {'later' if sel.after else 'earlier'}"))):
        a = fig.add_subplot(g[c])
        for r, (name, v) in enumerate(leads.items()):
            v = np.clip(v[:n] - np.median(v[:n]), -step * 0.8, step * 0.8)
            a.plot(np.arange(n) / 100, v - r * step, lw=0.6, color=ACCENT if c == 0 and name in hit else DARK)
            a.text(-0.1, -r * step, name, ha="right", va="center")
        if c == 1:
            a.plot([seconds + 0.1] * 2, [-11 * step - 0.5, -11 * step + 0.5], color="black", lw=1.2, clip_on=False)
            a.text(seconds + 0.18, -11 * step, "1 mV", va="center", fontsize=7)
        a.set_title(title)
        a.set_xlim(0, seconds)
        a.set_ylim(-11.9 * step, 0.95 * step)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.set_xlabel("time, s")
    a = fig.add_subplot(g[2])
    a.axis("off")
    a.set_xlim(0, 1), a.set_ylim(0, 1)
    show = np.flatnonzero(d | now | cp)
    y, line = 1.0, 0.043
    a.text(0, y, "Findings", va="top")
    for l in show:
        y -= 1.45 * line
        a.text(0, y, LABEL.get(names[l], names[l]), va="top", weight="bold")
        for text, value in (("classifier, disturbed ECG", "present" if now[l] else "absent"), ("certificate", "present" if cp[l] else "absent" if cn[l] else "open"), ("classifier, undisturbed ECG", "present" if d[l] else "absent")):
            y -= line
            a.text(0.05, y, text, va="top", fontsize=7.5), a.text(1.0, y, value, va="top", ha="right", fontsize=7.5)
    still, rest = ~cp & ~cn, ~d & ~now & ~cp
    y -= 1.7 * line
    a.text(0, y, f"{int(rest.sum())} other findings, absent in both ECGs:\n{int((cn & rest).sum())} certified as absent, {int((still & rest).sum())} open", va="top", fontsize=7.5)
    store(fig, f"example_{pair}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("figure", choices=["closed", "sites", "levels", "deceive", "repeats", "library", "example"])
    ap.add_argument("--folder")
    ap.add_argument("--pair", type=int)
    ap.add_argument("--reader", default="site")
    ap.add_argument("--role", default="confirm")
    ap.add_argument("--part", default="held")
    ap.add_argument("--arch", default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    g = ap.parse_args()
    if g.figure == "example":
        example(g.folder, g.pair, g.arch, g.seeds[0], g.reader)
    elif g.figure == "repeats":
        repeats(g.arch, g.seeds, g.role)
    elif g.figure == "levels":
        levels(g.arch, g.seeds, g.part)
    else:
        globals()[g.figure](g.arch, g.seeds)
