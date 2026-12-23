"""Reader fitted at the site against the reader of PTB-XL, critical values from the site in both cases. Written after the reading of the second protocol to find out why its third hypothesis failed in one part: a diagnosis, nothing is chosen here.

labels   for every site and network: positive decisions among the ECGs that fit the reader of the site, and the label behind the calibration values above the critical value
yield    positive decisions stated, mean of the fifteen kinds of artefacts, certificate minus margin after repair, with both readers; mean over the six data sets with the limits of the protocol
Usage: site_readers.py --protocol <file> [--arch cnn] [--seeds 0 1 2]        writes results/certificate/site_readers_<arch>.csv and site_readers_<arch>_yield.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from artefacts import KINDS, UNSEEN
from models import MODELS
from natural import sealed
from recordings import OUT, PTBXL
from sites import HOME, SITES, Local

READERS = ("reader of the site", "reader of PTB-XL")


def labels(site, arch, seed, classes):
    L, rows = Local(site, arch, seed), []
    use = [c for c, t in zip(classes, np.load(OUT / f"{arch}_s{seed}" / "thresholds.npy")) if np.isfinite(t)]
    fitted = L.d[L.a].sum(axis=0)
    for q in READERS:
        t, off = L.methods[q].C.statistics(L.readers[q](L.H[:, L.crit]), L.lam[:, L.crit])[0], ~L.d[L.crit]
        w = np.where(off[None], t, -np.inf)                          # (9, N, labels): positive statistic where the decision is negative
        top, which = w.max(axis=2), w.argmax(axis=2)
        n = top.shape[1]
        k = int(np.floor(0.05 * (n + 1)))
        cut = np.sort(top, axis=1)[:, -k]
        hit = np.bincount(np.concatenate([which[s][top[s] >= cut[s]] for s in range(9)]), minlength=len(use))
        j = int(hit.argmax())
        rows.append(dict(site=site, seed=seed, reader=q, critical_value=float(cut.mean()), label=use[j], share_of_the_largest=hit[j] / hit.sum(), positive_decisions_of_the_label=int(fitted[j]), fitting_ecgs=L.a.stop - L.a.start))
    return rows


def yields(arch, seeds):
    t = pd.concat(pd.read_csv(HOME / s / f"artefacts_{arch}_s{k}.csv") for s in SITES for k in seeds)
    t = t[t.artefact.isin([*KINDS, *UNSEEN]) & t.calibration.isin(READERS)]
    m = t.groupby(["site", "calibration", "method"]).certified_positive.mean().unstack()
    own = pd.concat(pd.read_csv(OUT / f"{arch}_s{k}" / "held_artefacts.csv") for k in seeds)
    own = own[own.artefact.isin([*KINDS, *UNSEEN])].groupby("method").certified_positive.mean()
    rows = [dict(site=s, reader=q, certificate=v["certificate"], repaired_margin=v["repaired margin"]) for (s, q), v in m.iterrows()] + [dict(site="ptbxl", reader=q, certificate=own["certificate"], repaired_margin=own["repaired margin"]) for q in READERS]
    t = pd.DataFrame(rows)
    t["difference"] = t.certificate - t.repaired_margin
    g = t.groupby("reader", sort=False).difference
    half = stats.t.ppf(0.95, len(SITES)) * g.std() / np.sqrt(g.count())
    return pd.concat([t, pd.DataFrame(dict(site="mean of the six", reader=g.mean().index, difference=g.mean().values, low=(g.mean() - half).values, up=(g.mean() + half).values))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed("held", a.protocol)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    y = yields(a.arch, a.seeds)
    y.to_csv(OUT / f"site_readers_{a.arch}_yield.csv", index=False)
    print(y.round(3).to_string(index=False))
    classes = PTBXL().classes
    t = pd.DataFrame([r for s in SITES for k in a.seeds for r in labels(s, a.arch, k, classes)])
    t.to_csv(OUT / f"site_readers_{a.arch}.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
