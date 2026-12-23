"""Run time of one recording on this computer, median over repetitions: deployed classifier, front end with repair, certificate with all views."""
import argparse
import platform
import time

import numpy as np
import pandas as pd
import torch

from certificate import evidence
from geometry import VIEWS
from models import System
from recordings import OUT, PTBXL
from study import COV, Fitted, folder


def median_ms(f, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        out.append(1000 * (time.perf_counter() - t))
    return float(np.median(out[n // 5:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["cnn", "resnet"], default="cnn")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    d, f = PTBXL(), folder(a.arch, 0)
    F = Fitted(f / "arrays", d)
    S = System(a.arch, 0, np.load(COV))
    S.threshold = float(np.load(f / "arrays" / "fold8.npz")["threshold"])
    y = d.signals("test")[:1]
    C = F.methods.C

    def certificate():
        yc = torch.from_numpy(y - y.mean(axis=2, keepdims=True))
        with torch.no_grad():                                       # the 45 views are one batch
            H = S.hidden(torch.einsum("vlm,mt->vlt", torch.from_numpy(np.stack(S.matrices)), yc[0])).numpy()[:, None]
        return C.issue(F.reader(H), evidence(S.decoder_views(y)))

    slow, fast = C.issue(F.reader(S.features(y)), evidence(S.decoder_views(y))), certificate()
    assert all(np.array_equal(p, q) for p, q in zip(slow, fast))
    rows = [("deployed classifier", median_ms(lambda: S.margin(y), a.n)), ("front end with repair and classifier", median_ms(lambda: S.margin(S.repair(y)), a.n)), ("certificate, all labels", median_ms(certificate, a.n))]
    t = pd.DataFrame(rows, columns=["step", "ms_per_recording"])
    t["arch"], t["machine"] = a.arch, f"{platform.processor()}, torch {torch.__version__}, {a.threads} threads"
    t.to_csv(OUT / f"run_time_{a.arch}.csv", index=False)
    print(t.round(1).to_string(index=False), f"\nviews {len(VIEWS)}, weights of the reader {F.reader.W.size:,}")


if __name__ == "__main__":
    main()
