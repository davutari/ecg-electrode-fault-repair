"""Conditions of the level at both sites. The hypothesis of the disturbed electrode sees the same on the clean recording and under every artefact, so its error is read on clean recordings and holds for all waveforms.

groups     error by device, recording site, sex and age (PTB-XL) and by cart (hospital): the level is an average over the recordings that the calibration recordings stand for, not a promise for each group
chosen     electrode drawn at random, against the electrode that is worst for this very recording: with critical values per electrode, and with the common ones that allow for it
splits     the same number of calibration recordings drawn at random from calibration and test recordings together: the level without a shift between the two parts
unnoticed  calibration sample in which a share of the recordings is disturbed and nobody noticed; their decisions are taken for those of clean recordings (PTB-XL)
blind      a rule that never looks at the recording and calls the rarest labels absent as long as the level allows it: what a share of certified absences is worth
Usage: conditions.py <folder of MIMIC-IV-ECG> --arch cnn --seed 0       writes conditions.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from artefacts import KINDS
from certificate import critical, evidence, needed, statistic
from geometry import ELECTRODES
from methods import share
from models import MODELS
from natural import Site, pairs, part
from reader import Reader
from recordings import PROCESSED, PTBXL, PTBXL_DIR, TRAIN_SOURCE
from study import Fitted, folder

SPLITS, LEAST = 1000, 30


def values(C, h, lam, d):
    """Statistic that a wrong certificate would need, (positive and negative, 9 S, n)."""
    return np.stack([needed(statistic(h, lam, 1, C.m, C.M), ~d), needed(statistic(h, lam, -1, C.m, C.M), d)])


def cuts(W, allowed):
    return np.array([[critical(w, allowed) for w in q] for q in W])


def one_site(name, C, cal, ref, groups):
    """cal, ref: (h, lam, decisions) of calibration and of other clean recordings; groups: name -> selection of the latter."""
    A, B, rows = values(C, *cal), values(C, *ref), []
    c, n, N = np.stack([C.c_positive[:, 0], C.c_negative[:, 0]]), A.shape[2], B.shape[2]
    assert np.allclose(c, cuts(A, C.allowed))
    hit = B >= c[:, :, None]                                        # (kinds, S, N)

    def add(analysis, group, q, unit=None):
        """q: (2, recordings), error of each recording"""
        r = dict(site=name, analysis=analysis, group=group, recordings=q.shape[1])
        for kind, v in zip(("positive", "negative"), q):
            r[kind], r[kind + "_low"], r[kind + "_up"] = share(v.astype(float), np.ones(len(v)))
        rows.append(r)

    add("groups", "all", hit.mean(axis=1))
    for g, w in groups.items():
        if w.sum() >= LEAST:
            add("groups", g, hit[:, :, w].mean(axis=1))
    for s, e in enumerate(ELECTRODES):
        add("groups", f"electrode {e}", hit[:, s])
    common = np.array([critical(q.max(axis=0), C.allowed) for q in A])
    add("chosen", "at random, critical values per electrode", hit.mean(axis=1))
    add("chosen", "worst for the recording, critical values per electrode", hit.any(axis=1))
    add("chosen", "worst for the recording, common critical value", B.max(axis=1) >= common[:, None])
    pool, out = np.concatenate([A, B], axis=2), []
    for turn in range(SPLITS):
        p = np.random.default_rng([3, turn]).permutation(n + N)
        out.append((pool[:, :, p[n:]] >= cuts(pool[:, :, p[:n]], C.allowed)[:, :, None]).mean(axis=2))
    m = np.array(out).mean(axis=2)                                  # (splits, kinds)
    rows.append(dict(site=name, analysis="splits", group=f"{SPLITS} random splits, mean and central 95 %, expected {(int(C.allowed) + 1) / (n + 1):.4f}", recordings=N, **{k + e: v for i, k in enumerate(("positive", "negative")) for e, v in
                                                                                                                                                                            zip(("", "_low", "_up"), (m[:, i].mean(), *np.quantile(m[:, i], [0.025, 0.975])))}))
    d, e = cal[2], ref[2]                                           # the rule that is blind to the recording
    order, hidden = np.argsort(d.sum(axis=0)), 0
    while hidden < d.shape[1] and d[:, order[: hidden + 1]].any(axis=1).sum() <= C.allowed:
        hidden += 1
    v = order[:hidden]
    rows.append(dict(site=name, analysis="blind", group=f"{hidden} rarest of {d.shape[1]} labels called absent: share of the negative decisions, recordings with a wrong one", recordings=N, positive=(~e[:, v]).sum() / (~e).sum(), negative=e[:, v].any(axis=1).mean()))
    return rows, pool, n


def unnoticed(F, f, pool, n, base, turns=400):
    """pool: values of the calibration recordings, then of the test recordings from position `base` on."""
    C, rng, bad, rows = F.methods.C, np.random.default_rng(17), [], []
    for q in KINDS:
        h, lam, _, obs, _, _ = F.test(f / "arrays", q)
        bad.append(values(C, h, lam, obs > 0))
    bad = np.stack(bad)                                             # (artefact, kind, S, test recordings)
    for q in (0.0, 0.02, 0.05, 0.1, 0.2):
        r, out = int(round(q * n)), []
        for _ in range(turns):
            p = rng.permutation(pool.shape[2])
            c, e = p[:n], p[n:]
            W, i = pool[:, :, c].copy(), np.flatnonzero(c >= base)[:r]
            if r:
                W[:, :, i] = np.moveaxis(bad[rng.integers(0, len(KINDS), len(i)), :, :, c[i] - base], 0, 2)
            out.append((pool[:, :, e] >= cuts(W, C.allowed)[:, :, None]).mean(axis=(1, 2)))
        m = np.array(out)
        rows.append(dict(site="PTB-XL", analysis="unnoticed", group=f"{100 * q:.0f} % of the calibration recordings disturbed", recordings=n, **{k + e: v for i, k in enumerate(("positive", "negative")) for e, v in zip(("", "_low", "_up"), (m[:, i].mean(), *np.quantile(m[:, i], [0.025, 0.975])))}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0, d, f = time.time(), PTBXL(), folder(a.arch, a.seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    ids = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet", columns=["record"]).record.astype(int).values[d.parts["test"]]
    who = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv").set_index("ecg_id").loc[ids]
    device, at, age = who.device.str.split().str.join(" ").values, who.site.values, who.age.values
    groups = {f"device {q}": device == q for q in pd.unique(device)} | {f"recording site {q:.0f}": at == q for q in np.unique(at[~np.isnan(at)])}
    groups |= {"men": who.sex.values == 0, "women": who.sex.values == 1} | {f"age {lo} to {hi - 1}": (age >= lo) & (age < hi) for lo, hi in ((0, 50), (50, 65), (65, 80), (80, 301))}
    rows, pool, n = one_site("PTB-XL", F.methods.C, (F.h, F.lam, F.d), F.test(f / "arrays", "clean")[:3], groups)
    rows += unnoticed(F, f, pool, n, n)
    site = Site(a.folder, a.arch, a.seed)
    s = pairs(a.folder, "clean", quiet=True)
    cart = pd.read_csv(a.folder / "machine_measurements.csv", usecols=["study_id", "cart_id"], dtype=str).set_index("study_id").cart_id.reindex(s.record.str.rsplit("/", n=1).str[1]).values
    crit, z = part(len(s), "critical"), np.load(a.folder / f"clean_{site.tag}.npz")
    cal = site.reader(z["H"][:, crit]), evidence(z["views"][:, crit]), site.cut(z["observed"])[crit] > 0
    groups = {f"cart {i + 1}, {k} calibration ECGs": cart[site.ref] == q for i, (q, k) in enumerate(pd.Series(cart[crit]).value_counts().items())}
    some = np.isin(cart[site.ref], pd.unique(cart[crit]))
    groups |= {"carts with calibration ECGs": some, "carts without": ~some}
    rows += one_site("MIMIC-IV-ECG", site.methods.C, cal, (site.h, site.lam, site.d), groups)[0]
    t = pd.DataFrame(rows)
    t.to_csv(f / "conditions.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120, "display.max_rows", 200)
    print(t.round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
