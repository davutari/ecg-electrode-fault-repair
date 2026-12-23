"""The two conditions of Theorem 1 on the patients whose ECG was really disturbed: are their undisturbed ECGs exchangeable with the calibration ECGs, and does the electrode depend on the recording?
The clean repeat is an undisturbed ECG of exactly these patients with a known decision. Reading of the frozen configuration, chooses nothing.

shares    the certificate on the clean repeats as they are, and the error of the named electrode for any waveform; exact intervals
ranks     W(S) of the repeats among the calibration ECGs, S the named electrode, as conformal p-values: uniform if exchangeable. Reference ECGs of patients without a warning beside them
electrode error of the named electrode against the same electrodes dealt out at random among the patients; association of the electrode with the decisions of the repeat
Usage: exchange.py <folder> --role develop --seeds 0 1 2 [--protocol <file>]      writes results/certificate/natural/exchange_<role>_<arch>_<name>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, ks_2samp, kstest

from certificate import evidence, needed
from models import MODELS
from natural import OUT, part, read, sealed
from recordings import PTBXL

AT = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)


def exact(hit):
    k, n = int(np.sum(hit)), len(hit)
    return dict(share=k / n, low=beta.ppf(0.025, k, n - k + 1) if k else 0.0, up=beta.ppf(0.975, k + 1, n - k) if k < n else 1.0, recordings=n)


def rank(w, cal):
    """(1 + number of calibration values at or above w) / (n + 1)."""
    return (1 + len(cal) - np.searchsorted(np.sort(cal), w, side="left")) / (len(cal) + 1)


def association(k, d):
    """Sum over the labels of the chi-square statistics of electrode x decision, and each of them; k (n,), d (n, L)."""
    one = np.eye(9)[k][:, np.bincount(k, minlength=9) > 0]
    seen, size, rate = one.T @ d, one.sum(axis=0)[:, None], d.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        each = ((seen - size * rate) ** 2 / (size * rate * (1 - rate))).sum(axis=0)
    return np.nan_to_num(each)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--role", default="develop")
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed(a.role, a.protocol)
    out, classes = dict(shares=[], ranks=[], electrode=[]), np.array(PTBXL().classes)
    for seed in a.seeds:
        o = read(a.folder, a.role, a.arch, seed, quiet=True)[-1]
        site, k, C = o["site"], o["k"], o["site"].methods.C
        z = np.load(a.folder / f"repeat-{a.role}_{site.tag}.npz")
        assert (z["pair"] == o["pairs"]["pair"].values).all()
        h, lam, e, i = site.reader(z["H"]), evidence(z["views"]), site.cut(z["margin"]) > 0, np.arange(len(k))
        p, n = C.issue(h, lam)
        add = lambda name, kind, hit: out["shares"].append(dict(seed=seed, quantity=name, kind=kind, **exact(hit)))
        out["shares"] += [dict(seed=seed, quantity="certified, repeat as it is", kind=q, share=(s & x).sum() / x.sum(), recordings=len(e)) for q, s, x in (("positive", p, e), ("negative", n, ~e))]
        add("wrong certificate, repeat as it is", "positive", (p & ~e).any(axis=1)), add("wrong certificate, repeat as it is", "negative", (n & e).any(axis=1))
        c = np.load(a.folder / f"clean_{site.tag}.npz")
        crit = part(int(c["n"]), "critical")
        d_cal, stat, ref = site.cut(c["observed"])[crit] > 0, C.statistics(h, lam), C.statistics(site.h, site.lam)
        cal = C.statistics(site.reader(c["H"][:, crit]), evidence(c["views"][:, crit]))
        assert np.array_equal(C.c_positive[:, 0], [np.nextafter(np.sort(q)[::-1][int(C.allowed + 1e-9)], np.inf) for q in needed(cal[0], ~d_cal)])
        rng = np.random.default_rng([11, seed])
        dealt = rng.choice(9, len(site.d), p=np.bincount(k, minlength=9) / len(k))
        for kind, t, q, r, x, y, w, cut in (("positive", stat[0], cal[0], ref[0], ~e, ~site.d, ~d_cal, C.c_positive), ("negative", stat[1], cal[1], ref[1], e, site.d, d_cal, C.c_negative)):
            W, Wc, Wr = needed(t, x), needed(q, w), needed(r, y)                                    # (9 S, recordings)
            hit = W >= cut[:, :1]
            add("error of the named electrode, any waveform", kind, hit[k, i])
            for name, w in (("limb electrode", k < 3), ("precordial electrode", k >= 3)):
                add(f"error of the named electrode, any waveform, {name}", kind, hit[k, i][w])
            u = np.array([rank(W[s, j], Wc[s]) for j, s in enumerate(k)])
            v = np.array([rank(Wr[s, j], Wc[s]) for j, s in enumerate(dealt)])
            out["ranks"].append(dict(seed=seed, kind=kind, **{f"repeats_{q:g}": (u <= q).mean() for q in AT}, **{f"reference_{q:g}": (v <= q).mean() for q in AT}, ks_uniform=kstest(u, "uniform").statistic, p_uniform=kstest(u, "uniform").pvalue,
                                     ks_reference=ks_2samp(u, v).statistic, p_reference=ks_2samp(u, v).pvalue))
            mixed = np.array([hit[rng.permutation(k), i].mean() for _ in range(a.draws)])
            here = hit[k, i].mean()
            out["electrode"].append(dict(seed=seed, test=f"error of the named electrode, {kind}", here=here, dealt_at_random=mixed.mean(), p=(1 + (np.abs(mixed - mixed.mean()) >= abs(here - mixed.mean()) - 1e-12).sum()) / (a.draws + 1)))
        some = e.sum(axis=0) >= 5
        d, names = e[:, some].astype(float), classes[site.use][some]
        here, mixed = association(k, d), np.array([association(rng.permutation(k), d) for _ in range(a.draws)])
        each = (1 + (mixed >= here - 1e-12).sum(axis=0)) / (a.draws + 1)
        out["electrode"].append(dict(seed=seed, test=f"electrode and decisions of the repeat, {d.shape[1]} labels together", here=here.sum(), dealt_at_random=mixed.sum(axis=1).mean(), p=(1 + (mixed.sum(axis=1) >= here.sum()).sum()) / (a.draws + 1)))
        out["electrode"].append(dict(seed=seed, test=f"most associated label, {names[each.argmin()]}, p times number of labels; share of positive decisions by electrode " + " ".join(f"{d[k == q, each.argmin()].mean():.3f}" if (k == q).any() else "-" for q in range(9)), p=min(1.0, each.min() * len(each))))
        limb = k < 3
        out["electrode"].append(dict(seed=seed, test="positive decisions per repeat, limb and precordial", here=e[limb].sum(axis=1).mean(), dealt_at_random=e[~limb].sum(axis=1).mean()))
        out["electrode"].append(dict(seed=seed, test="positive decisions per repeat and per reference ECG", here=e.sum(axis=1).mean(), dealt_at_random=site.d.sum(axis=1).mean()))
    pd.set_option("display.width", 230, "display.max_columns", 30)
    for name, r in out.items():
        t = pd.DataFrame(r)
        t.to_csv(OUT / "natural" / f"exchange_{a.role}_{a.arch}_{name}.csv", index=False)
        print(f"\n{name}\n" + t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
