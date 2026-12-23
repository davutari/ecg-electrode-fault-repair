"""Recordings with a quality note of the cardiologists: there is no undisturbed recording to compare with, but there is a diagnosis. The certificate is calibrated for the diagnosis: with diagnoses of the calibration
recordings the same construction bounds, for every disturbance of one unknown electrode, the share of recordings with a wrong statement about any diagnosis; the errors of the classifier are included.

One row per set of recordings, method and target. target "diagnosis": critical values from diagnoses, "decision": the certificate of the main study, read against the diagnosis (its level does not cover this).
D1 of the second protocol: recordings with a wrong statement of the certificate about any diagnosis, mean over the training seeds, upper one-sided 95 % limits over recordings below LIMIT for both kinds. LIMIT is the
level 0.05 plus the sampling errors of 490 recordings and of the critical values, 0.016 and 0.014 at 95 %.
Usage: noted.py --arch cnn --seeds 0 1 2 [--part held --protocol <file>]      writes noted_<part>_<arch>.csv and noted_level_<part>_<arch>.csv
"""
import argparse
import time

import numpy as np
import pandas as pd

from artefacts import KINDS
from methods import ratio, row
from models import MODELS
from reader import Reader
from recordings import OUT, PTBXL
from study import Fitted, folder, sealed

SHOW = ["certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "contradicted", "missed", "open_per_recording"]
LIMIT = 0.08
METHODS = ["certificate", "without evidence term", "one view per electrode", "output margin", "repaired margin", "no protection"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--part", choices=["test", "held"], default="test")
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed(a.part, a.protocol)
    t0, d, rows, wrong = time.time(), PTBXL(), [], {}
    for seed in a.seeds:
        f = folder(a.arch, seed)
        reader = Reader.load(f / "reader.npz")
        for target in ("diagnosis", "decision"):
            F, G = Fitted(f / "arrays", d, reader=reader, target=target), Fitted(f / "arrays", d, reader=reader, target="diagnosis")
            for name in ("clean", "noted", *[q for q in KINDS if (f / "arrays" / f"{a.part}_{q}.npz").exists()]):
                h, lam, _, obs, fix, k = F.test(f / "arrays", name, a.part)
                truth = G.test(f / "arrays", name, a.part)[2]
                res = F.methods(h, lam, obs, fix, None, F.alarm(f / "arrays", name, a.part), name)[0]
                rows += [dict(seed=seed, target=target, recordings=name, method=m, n=len(truth), diagnoses=int(truth.sum()), alarms=F.alarm(f / "arrays", name, a.part).mean(), **row(*res[m], truth)) for m in METHODS]
                if target == "diagnosis":
                    for m in METHODS:
                        for sign, w in (("presence", res[m][0] & ~truth), ("absence", res[m][1] & truth)):
                            wrong.setdefault((name, m, sign), []).append(w.any(axis=1))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"noted_{a.part}_{a.arch}.csv", index=False)
    level = []
    for (name, m, sign), w in wrong.items():
        q, u = ratio(np.mean(w, axis=0))
        level.append(dict(recordings=name, method=m, statement=sign, n=len(u), wrong=q, upper=q + 1.645 * np.sqrt((u ** 2).sum()), limit=LIMIT))
    level = pd.DataFrame(level)
    level["holds"] = level.upper < LIMIT
    level.to_csv(OUT / f"noted_level_{a.part}_{a.arch}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("D1, recordings with a wrong statement about any diagnosis, mean over the seeds, upper one-sided 95 % limit\n" + level[level.recordings.isin(["clean", "noted"])].round(4).to_string(index=False))
    print(t[t.recordings.isin(["clean", "noted"])].groupby(["target", "recordings", "method"], sort=False)[["n", "diagnoses", "alarms", *SHOW]].mean().round(3).to_string(), f"\n{time.time() - t0:.0f} s")
    w = t[~t.recordings.isin(["clean", "noted"])]
    if len(w):
        print("artefacts, mean over kinds and largest wrong share\n" + w.groupby(["target", "method"], sort=False)[SHOW[:4]].agg(["mean", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
