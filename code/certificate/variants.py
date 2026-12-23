"""Sensitivity of the certificate on PTB-XL: level alpha, limits m and M of the evidence, electrode chosen with knowledge. Arrays of study.py, minutes.

Usage: variants.py --arch cnn --seed 0      writes variants.csv: per variant and artefact certified shares, errors; per variant guaranteed shares
                                            and variants_labels.csv: per label the largest errors over all artefacts and the guaranteed shares, critical values per recording and per label
"""
import argparse
import time

import numpy as np
import pandas as pd

from artefacts import KINDS
from certificate import Certificate
from methods import row
from models import MODELS
from reader import Reader
from recordings import PTBXL
from study import Fitted, folder

VARIANTS = [("alpha 0.05, m = 1, M = 2", {}), ("alpha 0.10", dict(alpha=0.10)), ("alpha 0.20", dict(alpha=0.20)), ("m = M = 0", dict(m=0.0, M=0.0)), ("m = 0, M = 2", dict(m=0.0, M=2.0)), ("m = M = 2", dict(m=2.0, M=2.0)), ("m = 1, M = 4", dict(m=1.0, M=4.0)),
            ("m = M = 2, without the case that no other electrode is disturbed", dict(m=2.0, M=2.0, nothing=False)), ("electrode chosen with knowledge", dict(chosen="any")), ("critical values per label", dict(per="label"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0, d, f = time.time(), PTBXL(), folder(a.arch, a.seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    found = [q for q in KINDS if (f / "arrays" / f"test_{q}.npz").exists()]
    clean = F.test(f / "arrays", "clean")
    tests, rows, each, names = {q: F.test(f / "arrays", q) for q in found}, [], [], np.array(d.classes)[F.use]
    for name, kw in VARIANTS:
        C = Certificate(F.h, F.lam, F.d, **kw)
        h0, l0, d0 = clean[:3]
        gp, gn = C.guaranteed(h0, l0)
        g = dict(guaranteed_positive=np.mean([(q & d0).sum() for q in gp]) / d0.sum(), guaranteed_negative=np.mean([(q & ~d0).sum() for q in gn]) / (~d0).sum())
        for q in ["clean", *found]:
            h, lam, dec = (clean if q == "clean" else tests[q])[:3]
            rows.append(dict(variant=name, artefact=q, **row(*C.issue(h, lam), dec), **g))
        if name in (VARIANTS[0][0], VARIANTS[-1][0]):               # the hypothesis of the disturbed electrode never sees the artefact: largest errors from the clean recordings
            (rp, rn), pos, neg = C.refuted(h0, l0), d0.sum(axis=0), (~d0).sum(axis=0)
            each.append(pd.DataFrame(dict(variant=name, label=names, calibration_positive=F.d.sum(axis=0), positive=pos, largest_missed=(rn & d0).sum(axis=1).mean(axis=0) / pos, largest_false_per_positive=(rp & ~d0).sum(axis=1).mean(axis=0) / pos,
                                          certified_positive=np.mean([(C.issue(*tests[q][:2])[0] & tests[q][2]).sum(axis=0) for q in found], axis=0) / pos, certified_negative=np.mean([(C.issue(*tests[q][:2])[1] & ~tests[q][2]).sum(axis=0) for q in found], axis=0) / neg,
                                          guaranteed_positive=(gp & d0).sum(axis=1).mean(axis=0) / pos, guaranteed_negative=(gn & ~d0).sum(axis=1).mean(axis=0) / neg)))
    t = pd.DataFrame(rows)
    t.to_csv(f / "variants.csv", index=False)
    each = pd.concat(each)
    each.to_csv(f / "variants_labels.csv", index=False)
    s = t[t.artefact != "clean"].groupby("variant", sort=False).agg(certified_positive=("certified_positive", "mean"), lowest_positive=("certified_positive", "min"), certified_negative=("certified_negative", "mean"),
                                                                    largest_wrong_positive=("wrong_positive", "max"), largest_wrong_negative=("wrong_negative", "max"), complete=("complete", "mean"), guaranteed_positive=("guaranteed_positive", "first"), guaranteed_negative=("guaranteed_negative", "first"))
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"{a.arch} seed {a.seed}, {len(found)} artefacts: mean, lowest certified and largest error shares\n" + s.round(3).to_string() + "\n" + each.round(3).to_string(index=False) + f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
