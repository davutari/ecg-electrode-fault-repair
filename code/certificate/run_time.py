"""Run time of one recording on this computer, median over repetitions, and the memory of what every method keeps: deployed classifier, repair, margins, one view per electrode, certificate.
Usage: run_time.py --arch cnn --threads 1        writes run_time_<arch>_<threads>.csv
"""
import argparse
import platform
import time

import numpy as np
import pandas as pd
import torch

from certificate import evidence
from geometry import VIEWS
from models import MODELS, System
from reader import Reader
from recordings import OUT, PTBXL
from study import COV, Fitted, folder


def quantiles_ms(f, n):
    out = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        out.append(1000 * (time.perf_counter() - t))
    return np.quantile(out[n // 5:], [0.5, 0.1, 0.9])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    d, f = PTBXL(), folder(a.arch, 0)
    F, S = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz")), System(a.arch, 0, np.load(COV))
    S.threshold, y, C, r = F.threshold, d.signals("test")[:1], F.methods.C, F.reader
    one = F.methods.rules["one view per electrode"]

    def features(views):
        yc = torch.from_numpy(y - y.mean(axis=2, keepdims=True))
        with torch.no_grad():                                       # the views are one batch
            return S.hidden(torch.einsum("vlm,mt->vlt", torch.from_numpy(np.stack(S.matrices[:views])), yc[0])).numpy()[:, None]

    def certificate():
        return C.issue(r(features(45)), evidence(S.decoder_views(y)))

    def views_only():
        x, h = (features(9) - r.mu) / r.sd, np.zeros((45, 1, len(r.b)))
        h[:9] = r.a + r.b * (np.einsum("vnf,vfl->vnl", x, r.W[:9, :-1]) + r.W[:9, None, -1]) / r.s[:9, None]
        return one.issue(h, np.zeros((9, 1, 9), np.float32))

    slow, fast = C.issue(r(S.features(y)), evidence(S.decoder_views(y))), certificate()
    assert all(np.array_equal(p, q) for p, q in zip(slow, fast))
    full = one.issue(r(S.features(y)), np.zeros((9, 1, 9), np.float32))
    assert all(np.array_equal(p, q) for p, q in zip(full, views_only()))
    net, dec = [sum(p.numel() for p in m.parameters()) for m in (S.classifier, S.decoder)]
    kept, use = r.W.size + 3 * len(r.b) + r.s.size + 2 * len(r.mu), len(r.b)
    rows = [("deployed classifier", lambda: S.margin(y), net), ("output margin", lambda: F.cut(S.margin(y)), net + 4 * use), ("repair and classifier, with or without a margin", lambda: S.margin(S.repair(y)), net + dec + 4 * use),
            ("one view per electrode", views_only, net + kept // 5 + 18 * use), ("certificate, all labels", certificate, net + dec + kept + 18 * use)]
    out = []
    for name, g, size in rows:
        m, lo, hi = quantiles_ms(g, a.n)
        out.append(dict(step=name, median_ms=m, p10_ms=lo, p90_ms=hi, numbers_kept=size, megabytes=4 * size / 1e6))
    t = pd.DataFrame(out).assign(arch=a.arch, threads=a.threads, machine=f"{platform.processor()}, torch {torch.__version__}")
    t.to_csv(OUT / f"run_time_{a.arch}_{a.threads}.csv", index=False)
    print(t.drop(columns="machine").round(2).to_string(index=False), f"\nviews {len(VIEWS)}, weights of the reader {r.W.size:,}")


if __name__ == "__main__":
    main()
