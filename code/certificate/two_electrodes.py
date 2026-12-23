"""Outside the assumption: two electrodes disturbed in the same recording while the certificate allows for one. PTB-XL fold 9, the artefacts of study.py on two different electrodes.

Every view without at most one of the two electrodes is disturbed, so Theorem 1 does not cover the result. Written: two.csv, one row per artefact and method.
Usage: two_electrodes.py --arch cnn --seed 0 --names em_-6 flat other_-6
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from artefacts import inject
from certificate import evidence
from geometry import VIEWS
from methods import row
from models import MODELS, System
from reader import Reader
from recordings import PTBXL
from study import COV, Fitted, folder, save


def disturb(x, name):
    """The same kind of artefact, drawn independently, on two different electrodes."""
    y, k = inject(x, name, 9)
    z, q = inject(x, name, 19)
    same = q == k
    if same.any():                                                  # the second electrode has to differ: draw again for these recordings
        for turn in range(29, 200, 10):
            w, p = inject(x, name, turn)
            use = same & (p != k)
            z[use], q[use] = w[use], p[use]
            same = q == k
            if not same.any():
                break
    assert (q != k).all()
    return y + z - x, k, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--names", nargs="+", default=["em_-6", "step_-6", "other_-6", "flat"])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    d, f = PTBXL(), folder(a.arch, a.seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    S = System(a.arch, a.seed, np.load(COV))
    S.threshold = float(np.load(f / "arrays" / "fold8.npz")["threshold"])
    x, base, rows = d.signals("test"), np.load(f / "arrays" / "test_clean.npz"), []
    dec, H0 = F.cut(base["margin"]) > 0, base["H"]
    for name in a.names:
        t0, path = time.time(), f / "arrays" / f"two_{name}.npz"
        if not path.exists():
            y, k, q = disturb(x, name)
            free = [np.flatnonzero(~(np.isin(k, v) & np.isin(q, v))) for v in VIEWS]
            save(path, H=S.features(y, free, H0), views=S.decoder_views(y), observed=S.margin(y), fixed=S.margin(S.repair(y)), alarm=S.alarm(y)[1], k=k, q=q)
        z = np.load(path)
        res, _, _ = F.methods(F.reader(z["H"]), evidence(z["views"]), F.cut(z["observed"]), F.cut(z["fixed"]), alarm=1 - z["alarm"][:, 0] > S.threshold)
        rows += [dict(artefact=name, method=m, **row(p, n, dec)) for m, (p, n) in res.items()]
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(f / "two.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(t[["artefact", "method", "certified_positive", "certified_negative", "wrong_positive", "wrong_positive_low", "wrong_negative", "wrong_negative_low", "missed", "false"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
