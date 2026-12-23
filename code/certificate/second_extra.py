"""Second protocol, section 6: readings on the six closed data sets that were announced without a test. Nothing is chosen here. The scripts of the protocol are imported as they were frozen.

versions   error of the disturbed electrode and guaranteed share, any waveform, for four sets of critical values: level on average over the calibration samples (the frozen rule), level that holds for 95 % of the
           calibration samples, common critical value for an electrode chosen with knowledge of the recording, both. chosen: error if the electrode is the worst one for each recording
groups     the frozen rule by sex and age
labels     the frozen rule label by label, whatever one electrode drawn at random records; missed and false per positive decision
artefacts  certified shares per artefact as means over the six sets with limits from the t distribution, all methods
Usage: second_extra.py --protocol <file> [--seeds 0 1 2]      writes results/certificate/second_extra_<name>_<arch>.csv
"""
import argparse

import numpy as np
import pandas as pd

from certificate import Certificate, evidence
from further import strict_rank
from methods import share
from models import MODELS
from reader import Reader
from recordings import OUT, PROCESSED, PTBXL, PTBXL_DIR, TRAIN_SOURCE
from second import limits, tables
from sites import SITES, Local, selection
from study import Fitted, bound, folder, sealed

SHOW = ["guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"]


def fold10(arch, seed, d):
    """Calibration and reading (h, lambda, decisions), labels, age and sex of the recordings."""
    f = folder(arch, seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    ids = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet", columns=["record"]).record.astype(int).values[d.parts["held"]]
    who = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv").set_index("ecg_id").loc[ids]
    return (F.h, F.lam, F.d), F.test(f / "arrays", "clean", "held")[:3], F.methods.C, np.array(d.classes)[F.use], who.age.values.astype(float), np.where(who.sex.values == 0, "men", "women")


def hospital(site, arch, seed, d):
    L, s = Local(site, arch, seed), selection(site).iloc[-1080:]
    r, M = L.ways()["reader of the site"]
    take = lambda q: (r(L.H[:, q]), L.lam[:, q], L.d[q])
    assert (s.part == "reference").all() and len(s) == L.ref.stop - L.ref.start
    sex = s.sex.astype(str).str.lower().str[0].map({"m": "men", "f": "women"}).fillna("").values
    return take(L.crit), take(L.ref), M.C, np.array(d.classes)[np.isfinite(np.load(OUT / f"{arch}_s{seed}" / "thresholds.npy"))], pd.to_numeric(s.age, errors="coerce").values, sex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed("held", a.protocol)
    d, out = PTBXL(), dict(versions=[], groups=[], labels=[])
    for s in a.seeds:
        for q in ("ptbxl", *SITES):
            cal, (h, lam, e), C, names, age, sex = fold10(a.arch, s, d) if q == "ptbxl" else hospital(q, a.arch, s, d)
            n = cal[0].shape[1]
            k = strict_rank(n) / (n + 1)
            for name, kw in (("average over calibration samples", {}), ("95 % of the calibration samples", dict(alpha=k)), ("electrode chosen with knowledge", dict(chosen="any")), ("both", dict(alpha=k, chosen="any"))):
                D = Certificate(*cal, **kw)
                if not kw:
                    assert np.array_equal(D.c_positive, C.c_positive) and np.array_equal(D.c_negative, C.c_negative)
                b, (rp, rn) = bound(D, h, lam, e), D.refuted(h, lam)
                out["versions"].append(dict(site=q, seed=s, version=name, calibration=n, recordings=len(e), **b[b.electrode == "all"][SHOW].iloc[0].to_dict(), chosen_positive=(rp & ~e).any(axis=2).any(axis=0).mean(), chosen_negative=(rn & e).any(axis=2).any(axis=0).mean()))
            for g, w in {"men": sex == "men", "women": sex == "women", **{f"{lo} to {hi - 1} years": (age >= lo) & (age < hi) for lo, hi in ((0, 50), (50, 65), (65, 80), (80, 301))}}.items():
                if w.sum() >= 30:
                    b = bound(C, h[:, w], lam[:, w], e[w])
                    out["groups"].append(dict(site=q, seed=s, group=g, recordings=int(w.sum()), **b[b.electrode == "all"][[f"{c}{t}" for c in SHOW for t in ("", "_low", "_up")]].iloc[0].to_dict()))
            (rp, rn), (gp, gn) = C.refuted(h, lam), C.guaranteed(h, lam)
            for j, name in enumerate(names):
                p, m = e[:, j].astype(float), lambda v: v[:, :, j].mean(axis=0)
                out["labels"].append(dict(site=q, seed=s, label=name, recordings=len(e), positive=int(e[:, j].sum()), guaranteed_positive=share(m(gp & e), p)[0], guaranteed_negative=share(m(gn & ~e), 1 - p)[0], missed_any=share(m(rn & e), p)[0], false_any=share(m(rp & ~e), p)[0],
                                          false_any_recordings=m(rp & ~e).mean(), missed_any_recordings=m(rn & e).mean()))
    c = tables(a.arch, a.seeds)[1]
    c, rows = c[c.calibration == "own"], []
    for (art, m), g in c.groupby(["artefact", "method"], sort=False):
        for col in ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative"):
            v = g.groupby("site")[col].mean()
            if len(v) == 6:
                x, lo, up = limits(v, 0.975)
                rows.append(dict(artefact=art, method=m, quantity=col, mean=x, low=lo, up=up, smallest=v.min(), largest=v.max()))
    out["artefacts"] = rows
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    for name, r in out.items():
        t = pd.DataFrame(r)
        t.to_csv(OUT / f"second_extra_{name}_{a.arch}.csv", index=False)
        if name == "versions":
            print(t.groupby(["version", "site"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string(), "\n", t.groupby("version", sort=False)[[*SHOW, "chosen_positive", "chosen_negative"]].mean().round(3).to_string())
        elif name == "groups":
            print(t.groupby(["group", "site"], sort=False)[["recordings", *SHOW]].mean().round(3).to_string(), "\n", t.groupby("group", sort=False)[SHOW].mean().round(3).to_string())
        elif name == "labels":
            w = t.groupby(["label", "seed"])[["positive"]].sum().groupby("label").mean()
            some = t[t.positive >= 20].groupby("label")[["guaranteed_positive", "guaranteed_negative", "missed_any", "false_any"]].mean()
            print(w.join(some).round(3).to_string())


if __name__ == "__main__":
    main()
