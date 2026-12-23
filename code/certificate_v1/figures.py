"""Result figures of the paper: vector PDF and PNG with 600 dpi in results/certificate/figures.

envelope   injected artefacts: certified shares and errors per artefact, mean and range over the training seeds; band from the guaranteed to the largest possible share, both from clean recordings
sweep      certified share and error against the strength of electrode motion
natural    really disturbed ECGs: errors against the clean repeat and certified shares of all methods; first seed with its 95 % limits, further seeds as open marks
example    one really disturbed ECG beside the clean ECG of the same patient, with the findings of the classifier and of the certificate
Usage: figures.py envelope|sweep|natural [--arch cnn --seeds 0 1 2]; figures.py example --folder <MIMIC folder> --pair <number>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recordings import OUT

ACCENT, DARK, MID, LIGHT = "#0969DA", "#1F2328", "#57606A", "#8C959F"
STYLE = {"certificate": (ACCENT, "o", "certificate"), "one view per electrode": (MID, "s", "one view per electrode"), "without evidence term": (LIGHT, "v", "without evidence term"),
         "electrode known": (DARK, "^", "electrode known"), "output margin": (MID, "x", "output margin"), "repaired margin": (DARK, "D", "margin after repair"), "no protection": (LIGHT, "+", "no protection")}
NAMES = {"clean": "none", "em_-6": "electrode motion", "ma_-6": "muscle", "step_-6": "step", "other_-6": "ECG of another person", "tremor_-6": "tremor", "white_-6": "white noise", "flat": "lead without signal",
         "em_0": "electrode motion, 0 dB", "moved": "displaced electrode"}
WIDTH = 6.7                                                         # text width in inches; 8 pt text, 7 pt tick labels at this width
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": MID, "axes.linewidth": 0.7, "text.color": "black", "axes.labelcolor": "black",
                     "axes.titlesize": 8, "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.color": "black", "ytick.color": "black", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "savefig.dpi": 600})


def store(fig, name):
    f = OUT / "figures"
    f.mkdir(exist_ok=True)
    fig.savefig(f / f"{name}.pdf")
    fig.savefig(f / f"{name}.png", dpi=600)
    print(f / f"{name}.png")


def seeds_of(arch, seeds, file):
    return [pd.read_csv(OUT / f"{arch}_s{s}" / file) for s in seeds]


def marks(ax, tables, column, x, methods, spread=0.15):
    """Mean over the seeds with the range as line."""
    for i, m in enumerate(methods):
        q = np.array([t[t.method == m].set_index("artefact")[column].reindex(x).values for t in tables])
        c, mark, label = STYLE[m]
        pos = np.arange(len(x)) + (i - (len(methods) - 1) / 2) * spread
        ax.vlines(pos, q.min(axis=0), q.max(axis=0), color=c, lw=1.0, zorder=2)
        ax.plot(pos, q.mean(axis=0), ls="none", marker=mark, ms=4.2, color=c, label=label, zorder=4 if m == "certificate" else 3)


def legend(fig, axes, ncol):
    h, l = [], []
    for a in axes:
        for u, v in zip(*a.get_legend_handles_labels()):
            if v not in l:
                h.append(u), l.append(v)
    fig.legend(h, l, loc="outside upper left", ncol=ncol, handletextpad=0.4, columnspacing=1.6)


def envelope(arch, seeds):
    T, B = seeds_of(arch, seeds, "artefacts.csv"), pd.concat([b.drop(columns="electrode").mean().to_frame().T for b in seeds_of(arch, seeds, "bound.csv")]).mean()
    x = [q for q in NAMES if q != "clean" and all(q in set(t.artefact) for t in T)]
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 5.1), sharex=True, layout="constrained")
    for a, col, low, high, title in ((ax[0, 0], "certified_positive", B.guaranteed_positive, B.largest_positive, "Findings certified as present"), (ax[0, 1], "certified_negative", B.guaranteed_negative, B.largest_negative, "Absent findings certified as absent")):
        a.axhspan(low, high, color=ACCENT, alpha=0.10, lw=0)
        a.axhline(low, color=ACCENT, lw=0.9, ls=(0, (4, 2)))
        a.axhline(high, color=ACCENT, lw=0.9)
        marks(a, T, col, x, ["certificate", "one view per electrode", "repaired margin"])
        a.set_title(title)
        a.set_ylim((0, 1.02) if "positive" in col else (0.8, 1.004))
        a.set_ylabel("share of the decisions")
    for a, col, high, title in ((ax[1, 0], "wrong_positive", B.largest_wrong_positive, "Wrongly certified as present"), (ax[1, 1], "wrong_negative", B.largest_wrong_negative, "Wrongly certified as absent")):
        a.axhspan(0, high, color=ACCENT, alpha=0.10, lw=0)
        a.axhline(high, color=ACCENT, lw=0.9)
        a.axhline(0.05, color="black", lw=0.9, ls=":")
        marks(a, T, col, x, ["certificate", "output margin", "repaired margin"])
        a.set_title(title)
        a.set_ylim(0, None)
        a.margins(y=0.06)
        a.set_ylabel("share of the recordings")
        a.set_xticks(range(len(x)), [NAMES[q] for q in x], rotation=40, ha="right", rotation_mode="anchor")
    legend(fig, (ax[0, 0], ax[1, 0]), 4)
    store(fig, f"envelope_{arch}")


def sweep(arch, seeds):
    t, b = seeds_of(arch, seeds[:1], "artefacts.csv")[0], seeds_of(arch, seeds[:1], "bound.csv")[0].drop(columns="electrode").mean()
    t = t[t.artefact.str.match(r"em_-?\d+$")].assign(snr=lambda q: q.artefact.str[3:].astype(int)).sort_values("snr")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
    ax[0].axhspan(b.guaranteed_positive, b.largest_positive, color=ACCENT, alpha=0.10, lw=0)
    for a, col, methods in ((ax[0], "certified_positive", ["certificate", "electrode known", "one view per electrode"]), (ax[1], "wrong_negative", ["certificate", "output margin", "repaired margin", "no protection"])):
        for m in methods:
            q, (c, mark, label) = t[t.method == m], STYLE[m]
            a.fill_between(q.snr, q[col + "_low"], q[col + "_up"], color=c, alpha=0.15, lw=0)
            a.plot(q.snr, q[col], color=c, marker=mark, ms=4, lw=1, label=label)
        a.invert_xaxis()
        a.set_xlabel("signal-to-noise ratio of the disturbed electrode, dB")
        a.legend()
    ax[0].set_ylim(0, 1)
    ax[0].set_title("Findings certified as present")
    ax[0].set_ylabel("share of the decisions")
    ax[1].axhline(0.05, color="black", lw=0.9, ls=":")
    ax[1].set_ylim(0, None)
    ax[1].set_title("Findings wrongly stated as absent")
    ax[1].set_ylabel("share of the recordings")
    store(fig, f"sweep_{arch}")


def natural(arch, seeds, role="confirm", which="site"):
    f = OUT / "natural"
    T = [pd.read_csv(f / f"{role}_{arch}_s{s}_{which}.csv").set_index("method") for s in seeds]
    h = pd.read_csv(f / f"{role}_{arch}_s{seeds[0]}_{which}_hypotheses.csv").set_index(["hypothesis", "certificates"])
    order = [m for m in ("certificate", "one view per electrode", "electrode named by the cart", "output margin", "repaired margin", "quality gate", "no protection") if m in T[0].index]
    label = {"repaired margin": "margin after repair"}
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 4.3), sharey=True, layout="constrained")
    y = np.arange(len(order))[::-1]
    line = lambda name, kind, col: h.loc[(name, kind), col]
    for a, col, ref, text, title, axis in (
            (ax[0, 0], "contradicted", line("H1 against an undisturbed ECG", "positive", "larger"), "undisturbed ECG", "Stated findings that the clean repeat does not show", "share of the findings stated as present"),
            (ax[0, 1], "missed", line("H1 against an undisturbed ECG", "negative", "larger"), "undisturbed ECG", "Findings of the clean repeat stated as absent", "share of the findings on the repeat"),
            (ax[1, 0], "certified_positive", line("H2 against the guaranteed share", "positive", "smaller"), "guaranteed", "Findings of the clean repeat stated as present", "share of the findings on the repeat"),
            (ax[1, 1], "certified_negative", line("H2 against the guaranteed share", "negative", "smaller"), "guaranteed", "Absent findings of the clean repeat stated as absent", "share of the absent findings on the repeat")):
        a.axvline(ref, color="black", lw=0.9, ls=":" if text == "guaranteed" else "--")
        for u, m in zip(y, order):
            c, q = ACCENT if m == "certificate" else MID, T[0].loc[m]
            a.plot([q[col + "_low"], q[col + "_up"]], [u, u], color=c, lw=1.1)
            a.plot(q[col], u, "o", ms=5, color=c)
            for t in T[1:]:
                a.plot(t.loc[m, col], u, "o", ms=3.6, mfc="white", mec=c, mew=0.9, zorder=3)
        a.set_title(title)
        a.set_xlabel(axis)
        a.set_xlim((0, None) if col != "certified_negative" else (0.6, 1.0))
        a.set_ylim(-0.6, len(order) - 0.1)
        a.text(ref, len(order) - 0.45, text, ha="left" if text == "guaranteed" else "right", va="center", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.6))
    for a in ax[:, 0]:
        a.set_yticks(y, [label.get(m, m) for m in order])
    store(fig, f"natural_{role}_{arch}")


def twelve(x):
    """Twelve leads from the eight independent ones."""
    i, ii = x[0], x[1]
    return dict(zip(["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"], [i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2, *x[2:]]))


LABEL = {"AF": "atrial fibrillation", "AFL": "atrial flutter", "IAVB": "first-degree AV block", "RBBB": "right bundle branch block", "IRBBB": "incomplete RBBB", "LBBB": "left bundle branch block", "LAnFB": "left anterior fascicular block",
         "LQRSV": "low QRS voltages", "NSIVCB": "intraventricular conduction delay", "NSR": "sinus rhythm", "PAC": "premature atrial beats", "PVC": "ventricular ectopic beats", "SB": "sinus bradycardia", "STach": "sinus tachycardia",
         "SA": "sinus arrhythmia", "TAb": "T wave abnormal", "TInv": "T wave inverted", "PR": "pacing rhythm", "STD": "ST depression"}


def example(folder, pair, arch, seed, reader, seconds=5.0):
    from geometry import ELECTRODES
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
    g = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95])
    n, step = int(seconds * 100), 2.0
    for c, (leads, title) in enumerate(((first, f"Disturbed ECG, cart names {sel.electrode}"), (second, f"Clean ECG, {int(round(sel.gap))} min {'later' if sel.after else 'earlier'}"))):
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
        for text, value in (("classifier, disturbed ECG", "present" if now[l] else "absent"), ("certificate", "present" if cp[l] else "absent" if cn[l] else "open"), ("classifier, clean ECG", "present" if d[l] else "absent")):
            y -= line
            a.text(0.05, y, text, va="top", fontsize=7.5), a.text(1.0, y, value, va="top", ha="right", fontsize=7.5)
    still, rest = ~cp & ~cn, ~d & ~now & ~cp
    y -= 1.7 * line
    a.text(0, y, f"{int(rest.sum())} other findings, absent in both ECGs:\n{int((cn & rest).sum())} certified as absent, {int((still & rest).sum())} open", va="top", fontsize=7.5)
    lists = {str(names[l]): [ELECTRODES[e] for e in range(9) if (~o["rp"][e, i, l] and now[l]) or (~o["rn"][e, i, l] and not now[l])] for l in np.flatnonzero(still)}
    print("open findings and electrodes on which they depend:", lists)
    count = {e: sum(e in q for q in lists.values()) for e in ELECTRODES}
    y -= 2.6 * line
    a.text(0, y, "Electrodes to check, number of\nopen findings that depend on them:\n" + ", ".join(f"{e} {c} of {len(lists)}" for e, c in sorted(count.items(), key=lambda q: -q[1]) if c), va="top", fontsize=7.5)
    store(fig, f"example_{pair}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("figure", choices=["envelope", "sweep", "natural", "example"])
    ap.add_argument("--folder")
    ap.add_argument("--pair", type=int)
    ap.add_argument("--reader", default="site")
    ap.add_argument("--arch", default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    g = ap.parse_args()
    if g.figure == "example":
        example(g.folder, g.pair, g.arch, g.seeds[0], g.reader)
    else:
        globals()[g.figure](g.arch, g.seeds)
