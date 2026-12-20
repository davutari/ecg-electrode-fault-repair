"""Figures of the manuscript, drawn from the csv files in results/. Writes manuscript/figures/*.pdf.

Usage: python make_figures.py [name ...]   (default: every figure whose inputs exist; fig_example loads the models)
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "results", ROOT / "manuscript" / "figures"
# house style (paper-schematics palette, 2026-12-14): all text black, grey strokes, blue accent only for the front
# end the paper adds; the augmented baseline dark grey, the plain classifier light grey, the oracle repair green
BLUE, ORANGE, AQUA, INK, GREY = "#0969DA", "#57606A", "#2DA44E", "#000000", "#8C959F"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#57606A", "axes.labelcolor": INK, "xtick.color": "#57606A",
                     "ytick.color": "#57606A", "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})
SERIES = [("plain", "Plain classifier", GREY, "s", ":"), ("aug", "Augmented classifier", ORANGE, "o", "--"),
          ("repair+aug", "Front end + augmented", BLUE, "D", "-")]


def fig_snr():
    d = pd.read_csv(RES / "repair_noise_augreal_wide_other_second_half.csv")
    clean = d[d.condition == "clean"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, kind, title in zip(axes, ("em", "ma"), ("Electrode motion artefact", "Muscle artefact")):
        s = d[(d.condition == kind) & (d.faulty_electrodes == 1)].sort_values("snr_db")
        for col, lab, c, m, ls in SERIES:
            ax.errorbar(s.snr_db, s[col], yerr=s[col + "_sd"], color=c, marker=m, ms=4, lw=1.6, ls=ls, capsize=2,
                        label=lab)
        ax.axhline(clean["aug"], color=INK, lw=0.7, ls=(0, (1, 2)))
        ax.text(12.2, clean["aug"] + 0.003, "clean", ha="right", va="bottom", color=INK, fontsize=7)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("Signal-to-noise ratio of the faulty electrode (dB)")
        ax.set_xticks([-6, 0, 6, 12]); ax.grid(axis="y")
    axes[0].set_ylabel("Macro AUC (19 labels)")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig_snr.pdf"); fig.savefig(FIG / "fig_snr.png", dpi=130); plt.close(fig)


def fig_forest():
    names = [("repair_noise_augreal_wide_other_second_half.csv", "PTB-XL fold 9"),
             ("repair_noise_augreal_wide_other_second_half_fold10.csv", "PTB-XL fold 10"),   # held out, run once
             ("repair_noise_augreal_georgia_wide_other_second_half.csv", "Georgia"),
             ("repair_noise_augreal_chapman_shaoxing_wide_other_second_half.csv", "Chapman-Shaoxing"),
             ("repair_noise_augreal_cpsc_2018_wide_other_second_half.csv", "CPSC 2018"),
             ("repair_noise_augreal_ningbo_wide_other_second_half.csv", "Ningbo")]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for i, (fname, name) in enumerate(names):
        d = pd.read_csv(RES / fname)
        d = d[(d.condition == "em") & (d.faulty_electrodes == 1)]
        for snr, mfc, m, off in ((-6, BLUE, "D", -0.16), (0, "white", "o", 0.16)):   # both are gains of the front end
            r = d[d.snr_db == snr].iloc[0]
            ax.errorbar(r.gain, i + off, xerr=[[r.gain - r.gain_lo], [r.gain_hi - r.gain]], color=BLUE, marker=m,
                        ms=4, mfc=mfc, mec=BLUE, lw=1.4, capsize=2,
                        label=f"{snr} dB".replace("-", "−") if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04])
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n for _, n in names], color=INK); ax.invert_yaxis()
    ax.set_xlabel("Gain in macro AUC from the front end (95 % interval)")
    ax.grid(axis="x"); ax.legend(title="Electrode motion at", fontsize=7, title_fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "fig_forest.pdf"); fig.savefig(FIG / "fig_forest.png", dpi=130); plt.close(fig)


def fig_faults():
    d = pd.read_csv(RES / "fault_curve.csv")
    j = pd.read_csv(RES / "fault_curve_joint.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, snr in zip(axes, (0, -6)):
        s = d[(d.noise == "em") & (d.snr_db == snr)].sort_values("faulty_electrodes")
        js = pd.concat([j[j.noise == "clean"], j[(j.noise == "em") & (j.snr_db == snr)]]).sort_values("faulty_electrodes")
        ax.plot(s.faulty_electrodes, s["augmented"], color=ORANGE, marker="o", ms=4, lw=1.6, ls="--",
                label="Augmented classifier")
        ax.plot(s.faulty_electrodes, s["repair+augmented"], color=BLUE, marker="D", ms=4, lw=1.2, ls=":", mfc="white",
                label="Front end, three passes")
        ax.plot(js.faulty_electrodes, js["auc_joint"], color=BLUE, marker="s", ms=4, lw=1.6,
                label="Multi-label decoder, joint repair")
        ax.set_title(f"Electrode motion artefact, {snr} dB".replace("-", "−"), fontsize=8, color=INK)
        ax.set_xlabel("Number of faulty electrodes"); ax.set_xticks([0, 1, 2, 3]); ax.grid(axis="y")
    axes[0].set_ylabel("Macro AUC (19 labels)"); axes[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig_faults.pdf"); fig.savefig(FIG / "fig_faults.png", dpi=130); plt.close(fig)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=130); plt.close(fig)


def fig_pipeline():
    """(a) Electrode-to-lead matrix A, (b) the processing of one recording."""
    a = np.zeros((8, 9))
    a[0, :2], a[1, [0, 2]] = (-1, 1), (-1, 1)
    a[2:, :3], a[2:, 3:] = -1 / 3, np.eye(6)
    fig = plt.figure(figsize=(6.6, 2.75))
    ax = fig.add_axes([0.075, 0.13, 0.30, 0.74])
    levels = {-1.0: "#9cc3f0", -1 / 3: "#d7e7fa", 0.0: "#f4f4f4", 1.0: "#f9bf98"}
    code = np.vectorize(lambda v: min(levels, key=lambda x: abs(x - v)))(a)
    idx = np.searchsorted(sorted(levels), code)
    ax.imshow(idx, cmap=ListedColormap([levels[x] for x in sorted(levels)]), vmin=-0.5, vmax=3.5, aspect="auto")
    for i in range(8):
        for j in range(9):
            if a[i, j] != 0:
                txt = {1.0: "1", -1.0: "−1"}.get(round(a[i, j], 3), "−1/3")
                ax.text(j, i, txt, ha="center", va="center", fontsize=5.8 if "/" in txt else 7, color=INK)
    ax.set_xticks(range(9)); ax.set_xticklabels(["RA", "LA", "LL"] + [f"V{i}" for i in range(1, 7)], fontsize=7)
    ax.set_yticks(range(8)); ax.set_yticklabels(["I", "II"] + [f"V{i}" for i in range(1, 7)], fontsize=7)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 9), minor=True); ax.set_yticks(np.arange(-0.5, 8), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Electrode (column $k$: signature $a_k$)", fontsize=7, color=INK)
    ax.set_ylabel("Lead", fontsize=7, color=INK)
    fig.text(0.01, 0.95, "(a)", fontsize=8, color=INK, weight="bold")

    bx = fig.add_axes([0.43, 0.0, 0.57, 1.0]); bx.set_axis_off(); bx.set_xlim(0, 1); bx.set_ylim(0, 1)
    fig.text(0.42, 0.95, "(b)", fontsize=8, color=INK, weight="bold")

    def box(x, y, w, h, title, sub, fc):
        bx.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.015",
                                    fc=fc, ec=GREY, lw=0.7))
        bx.text(x, y + (0.022 if sub else 0), title, ha="center", va="center", fontsize=7.2, color=INK, weight="bold")
        if sub:
            bx.text(x, y - 0.035, sub, ha="center", va="center", fontsize=6.4, color=INK)

    def arrow(p, q, text=None, tx=0.0, ty=0.0, ha="left", style="-|>", conn="arc3"):
        bx.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=GREY, lw=0.8, shrinkA=0, shrinkB=0,
                                                        connectionstyle=conn))
        if text:
            bx.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, ha=ha, va="center", fontsize=6.4, color=INK)

    cx, w, h = 0.40, 0.62, 0.135
    ys = (0.80, 0.585, 0.37, 0.115)
    bx.text(cx, 0.965, "recording $y$: leads I, II, V1 to V6", ha="center", va="center", fontsize=6.8, color=INK)
    arrow((cx, 0.945), (cx, ys[0] + h / 2))
    box(cx, ys[0], w, h, "Amplitude check", "log RMS of the recording and of its largest lead", "#f4f4f4")
    box(cx, ys[1], w, h, "Fault decoder (CNN)", "whitened leads + nine signature projections",
        "#e3eefb")
    box(cx, ys[2], w, h, "Soft linear repair of electrode $k$",
        r"$y \leftarrow y - g\,a_k\hat{e}$,  $\hat{e} = a_k^{+}(I - R_k)\,y$,  $g = \hat{\sigma}^2/(\hat{\sigma}^2 + v_k)$",
        "#e3eefb")
    box(cx, ys[3], w, h, "Classifier", "any backbone, unchanged", "#f4f4f4")
    arrow((cx + w / 2, ys[0]), (0.985, ys[0]))
    bx.text(0.985, ys[0] + 0.035, "gross fault:\nreject", ha="right", va="bottom", fontsize=6.4, color=INK)
    arrow((cx, ys[0] - h / 2), (cx, ys[1] + h / 2))
    arrow((cx, ys[1] - h / 2), (cx, ys[2] + h / 2), "fault: electrode $k$", tx=0.02)
    arrow((cx, ys[2] - h / 2), (cx, ys[3] + h / 2))
    arrow((cx + w / 2, ys[1] - 0.02), (cx + w / 2, ys[3] + 0.02), "no fault", tx=0.015,
          conn="arc3,rad=-0.55")
    arrow((cx - w / 2, ys[2]), (cx - w / 2, ys[1]), "second\npass", tx=-0.085, ha="center", conn="arc3,rad=-0.6")
    save(fig, "fig_pipeline")


def fig_example():
    """A recording of fold 9 with recorded electrode motion on RA at 0 dB, before and after the front end."""
    from front_end import FrontEnd
    from isolation_learned import A32
    from isolation_real_noise import segments
    fe = FrontEnd(seeds=(0,), classifiers=False)
    m = fe.val_meta
    only_nsr = (m[fe.classes].sum(axis=1) == 1) & (m.NSR == 1)
    i = int(np.flatnonzero(only_nsr.values)[0])
    y0 = fe.y_val[i:i + 1]
    e = segments(fe.banks["em"], 1, y0.shape[2], np.random.default_rng(5)) * fe.scale[i]      # 0 dB
    y = (y0 + A32[:, 0][None, :, None] * e[:, None, :]).astype(np.float32)
    yr, first = fe.soft_repair(0, y)

    def ser(z):
        a, b = y0 - y0.mean(axis=2, keepdims=True), z - z.mean(axis=2, keepdims=True)
        return 10 * np.log10(np.sum(a ** 2) / np.sum((b - a) ** 2))
    print(f"record {m.record.values[i]}, named electrode {first[0]}, SER faulty {ser(y):.1f} dB, "
          f"repaired {ser(yr):.1f} dB")
    t = np.arange(y0.shape[2]) / 100
    sel = t < 5
    leads = [(0, "I"), (1, "II"), (2, "V1"), (6, "V5")]
    fig, axes = plt.subplots(len(leads), 2, figsize=(6.6, 3.9), sharex=True, sharey="row")
    handles = []
    for col, (z, c, title, lab) in enumerate(((y, ORANGE, f"With the fault (SER {ser(y):.1f} dB)", "With the fault"),
                                              (yr, BLUE, f"After the front end (SER {ser(yr):.1f} dB)",
                                               "After the front end"))):
        for row, (li, name) in enumerate(leads):
            ax = axes[row, col]
            h0, = ax.plot(t[sel], y0[0, li, sel], color="#b3b3b3", lw=1.6, label="Without fault")
            h1, = ax.plot(t[sel], z[0, li, sel], color=c, lw=0.8, label=lab)
            ax.set_yticks([]); ax.spines["left"].set_visible(False)
            if row < len(leads) - 1:
                ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
            if col == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", color=INK)
        handles += [h0, h1] if col == 0 else [h1]
        axes[0, col].set_title(title, fontsize=8, color=INK)
        axes[-1, col].set_xlabel("Time (s)")
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=0.2, rect=(0, 0.06, 1, 1))
    save(fig, "fig_example")


def fig_fidelity():
    """Signal-to-error ratio of the repaired leads against the SNR of the fault, limb and chest electrodes."""
    d = pd.read_csv(RES / "repair_fidelity.csv")
    if (RES / "repair_variance_check.csv").exists():   # gains of step 23 for the true electrode
        v = pd.read_csv(RES / "repair_variance_check.csv")
        v = v[v.method.isin(["scaled", "best"])].assign(method=lambda x: x.method.map({"scaled": "soft, scaled",
                                                                                         "best": "best"}))
        d = pd.concat([d, v[d.columns.intersection(v.columns)]], ignore_index=True)
    d = d[d.noise == "em"].assign(group=lambda x: np.where(x.electrode.isin(["RA", "LA", "LL"]), "limb", "chest"))
    g = d.groupby(["group", "method", "snr_db"])["median"].mean().reset_index()
    styles = [("no repair", "No repair", dict(color=GREY, marker="s", ls=":")),
              ("hard, true electrode", "Hard repair, true electrode", dict(color=AQUA, marker="^", ls="--")),
              ("front end", "Front end (decoder and soft repair)", dict(color=BLUE, marker="D", ls="-")),
              ("soft, true electrode", "Soft repair, true electrode", dict(color=ORANGE, marker="o", ls="--",
                                                                            mfc="none", ms=5)),
              ("soft, scaled", "Soft repair, variance scaled to the recording", dict(color=INK, marker="o", ls="-.",
                                                                                      mfc="white")),
              ("best", "Best scalar gain of each recording (bound)", dict(color=INK, ls=(0, (1, 1.5)), lw=0.9))]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, grp, title in zip(axes, ("limb", "chest"), ("Limb electrodes (RA, LA, LL)", "Chest electrodes (V1 to V6)")):
        for meth, lab, st in styles:
            s = g[(g.group == grp) & (g.method == meth)].sort_values("snr_db")
            if len(s):
                ax.plot(s.snr_db, s["median"], **{"lw": 1.4, "ms": 3.5, **st}, label=lab)
        ax.set_title(title, fontsize=8, color=INK); ax.grid(axis="y")
        ax.set_xlabel("SNR of the faulty electrode (dB)"); ax.set_xticks(sorted(g.snr_db.unique()))
    axes[0].set_ylabel("Signal-to-error ratio (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig_fidelity")


def sfig_per_label():
    """Per-label AUC on PTB-XL fold 9 under electrode motion at -6 dB: augmented classifier with and without the
    front end, and on clean recordings."""
    d = pd.read_csv(RES / "per_label.csv")
    d = d.assign(loss=d.clean - d["em_-6_augmented"]).sort_values("loss")
    fig, ax = plt.subplots(figsize=(4.6, 0.19 * len(d) + 0.9))
    yy = np.arange(len(d))
    ax.hlines(yy, d["em_-6_augmented"], d["em_-6_front_end"], color="#D0D7DE", lw=1.2)
    ax.scatter(d.clean, yy, marker="|", s=60, color=INK, label="Clean recordings", zorder=3)
    ax.scatter(d["em_-6_augmented"], yy, marker="o", s=16, color=ORANGE, label="Augmented, EM −6 dB", zorder=3)
    ax.scatter(d["em_-6_front_end"], yy, marker="D", s=14, color=BLUE, label="Front end, EM −6 dB", zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels([f"{l} ({p})" for l, p in zip(d.label, d.positives)], fontsize=7)
    ax.set_xlabel("AUC, mean of three seeds"); ax.grid(axis="x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5)
    fig.tight_layout()
    save(fig, "sfig_per_label")


# fig_pipeline is drawn in TikZ since 2026-12-12: manuscript/figures/fig_pipeline.tex (house style gh-schematic);
# fig_pipeline() is kept for reference and is no longer run.
FIGURES = {"fig_snr": (fig_snr, []), "fig_forest": (fig_forest, []),
           "fig_faults": (fig_faults, []), "fig_example": (fig_example, []),
           "fig_fidelity": (fig_fidelity, ["repair_fidelity.csv"]), "sfig_per_label": (sfig_per_label, ["per_label.csv"])}

if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or [n for n in FIGURES if n != "fig_example"]:
        fn, needs = FIGURES[name]
        missing = [f for f in needs if not (RES / f).exists()]
        if missing:
            print(f"skipped {name}: {', '.join(missing)} not found")
            continue
        fn()
        print(name)
