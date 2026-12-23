"""Two readings that the second round of the internal review asked for, after all data had been read. The frozen configuration, nothing is chosen.

tested     guaranteed share of the certificate without and with the test of the assumption before it (assumption.py), on the six closed data sets; share of undisturbed ECGs that the test withholds, and its
           error for one disturbed electrode and any waveform: the disturbed electrode excluded. Before that only fold 9 and the hospital had been read with the test
transfer   the hospital of the natural pairs calibrated with everything from PTB-XL, beside its own calibration: error of the disturbed electrode and guaranteed share on the clean reference ECGs
Usage: closed_more.py tested --protocol <file>; closed_more.py transfer --folder <folder>       writes results/certificate/closed_more_<step>_<arch>.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from assumption import OneElectrode, flat_leads
from assumption_study import guaranteed
from models import MODELS
from natural import Site, sealed
from reader import Reader
from recordings import OUT, PROCESSED, PTBXL
from second import limits
from sites import LEADS, SITES, Local, selection
from study import COV, Fitted, bound


def tested(arch, seeds, protocol):
    sealed("held", protocol)
    rows, D, cov = [], PTBXL(), np.load(COV)
    for data in ("ptbxl", *SITES):
        X = None if data == "ptbxl" else np.load(PROCESSED / f"{data}_X.npy", mmap_mode="r")
        for s in seeds:
            t0 = time.time()
            if data == "ptbxl":
                f = OUT / f"{arch}_s{s}"
                F, b = Fitted(f / "arrays", D, reader=Reader.load(f / "reader.npz")), ~D.in_a
                C, (h, lam, d) = F.methods.C, F.test(f / "arrays", "clean", "held")[:3]
                cal, x_cal = np.load(f / "arrays" / "fold8.npz")["views"][:, b], D.signals("fold8")[b]
                views, x = np.load(f / "arrays" / "held_clean.npz")["views"], D.signals("held")
            else:
                L, rows_ = Local(data, arch, s), selection(data).row.values
                r, M = L.ways()["reader of the site"]
                C, h, lam, d = M.C, r(L.H[:, L.ref]), L.lam[:, L.ref], L.d[L.ref]
                v, take = np.load(L.f / f"clean_{L.tag}.npz")["views"], lambda q: np.asarray(X[rows_[q]][:, LEADS], np.float32)
                cal, x_cal, views, x = v[:, L.crit], take(L.crit), v[:, L.ref], take(L.ref)
            test = OneElectrode(cal, x_cal, cov)
            out = test.excluded(views, x)
            rows.append(dict(data=data, seed=s, recordings=len(d), **{k: v for k, v in guaranteed(data, test, C, h, lam, views, x, d).items() if k != "condition"}, withheld_undisturbed=(out.all(axis=0) | (flat_leads(x) > 1)).mean(), disturbed_electrode_excluded=out.mean()))
            print(f"{data}, seed {s}: {time.time() - t0:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    cols = [q for q in t.columns if q not in ("data", "seed", "recordings")]
    per = t.groupby("data", sort=False)[cols].mean()
    lim = pd.DataFrame({q: limits(per[q]) for q in cols}, index=["mean of the six", "lower limit", "upper limit"])
    return pd.concat([t, per.reset_index().assign(seed="mean"), lim.reset_index().rename(columns={"index": "data"}).assign(seed="mean")])


def transfer(arch, seeds, folder):
    rows, D, show = [], PTBXL(), ["guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"]
    for s in seeds:
        f, site = OUT / f"{arch}_s{s}", Site(folder, arch, s)
        away, z = Reader.load(f / "reader.npz"), np.load(folder / f"clean_{arch}_s{s}.npz")
        F = Fitted(f / "arrays", D, reader=away)
        for name, C, h in (("everything from PTB-XL", F.methods.C, away(z["H"][:, site.ref])), ("reader and critical values of the hospital", site.methods.C, site.h)):
            b = bound(C, h, site.lam, site.d)
            rows.append(dict(data="mimic-iv-ecg", seed=s, calibration=name, recordings=len(site.d), **b[b.electrode == "all"][[f"{q}{e}" for q in show for e in ("", "_low", "_up")]].iloc[0].to_dict()))
    t = pd.DataFrame(rows)
    return pd.concat([t, t.groupby("calibration", sort=False)[show].mean().reset_index().assign(seed="mean", data="mimic-iv-ecg")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tested", "transfer"])
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    t = tested(a.arch, a.seeds, a.protocol) if a.step == "tested" else transfer(a.arch, a.seeds, a.folder)
    t.to_csv(OUT / f"closed_more_{a.step}_{a.arch}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(t.round(4).to_string(index=False))
