"""The residual network, outputs for the 11,795 fitting recordings of PTB-XL in parts that run side by side. The numbers are those of `study.py prepare`, which is part of the frozen protocol and computes them in one piece.

check   ten recordings of folds 8 and 9 again, against the stored outputs
part    the outputs of part i of n
join    the union of the parts under the name that study.py expects
Usage: network_parts.py check | part <i> <n> | join <n>  [--arch resnet] [--seed 0] [--threads 1]
"""
import argparse
import time

import numpy as np
import torch

from models import MODELS, System
from recordings import PTBXL
from study import COV, folder, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "part", "join"])
    ap.add_argument("numbers", type=int, nargs="*")
    ap.add_argument("--arch", choices=list(MODELS), default="resnet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0, f = time.time(), folder(a.arch, a.seed) / "arrays"
    name = lambda i, n: f / f"fit_{i}_of_{n}.npz"
    if a.step == "join":
        n = a.numbers[0]
        parts = [np.load(name(i, n)) for i in range(n)]
        rows = np.concatenate([q["rows"] for q in parts])
        assert np.array_equal(rows, np.arange(len(PTBXL().parts["fit"])))
        save(f / "fit.npz", H=np.concatenate([q["H"] for q in parts], axis=1), margin=np.concatenate([q["margin"] for q in parts]))
        for q in parts:
            q.close()
        for i in range(n):
            name(i, n).unlink()
        print(f"{len(rows)} recordings, {time.time() - t0:.0f} s")
        return
    S, d = System(a.arch, a.seed, np.load(COV)), PTBXL()
    if a.step == "check":
        for part, file in (("fold8", "fold8.npz"), ("test", "test_clean.npz")):
            x, q = d.signals(part), np.load(f / file)
            i = np.linspace(0, len(x) - 1, 10).astype(int)
            gaps = [np.abs(S.features(x[i]).astype(np.float32) - q["H"][:, i].astype(np.float32)).max(), np.abs(S.margin(x[i]) - q["margin"][i]).max(), np.abs(S.decoder_views(x[i]) - q["views"][:, i]).max()]
            print(part, q["H"].shape, "largest differences, last layer, margin, decoder:", *(f"{g:.1e}" for g in gaps), f"{time.time() - t0:.0f} s", flush=True)
            assert max(gaps) < 0.05
        return
    i, n = a.numbers
    if name(i, n).exists() or (f / "fit.npz").exists():
        return
    x = d.signals("fit")
    rows = np.array_split(np.arange(len(x)), n)[i]
    x = x[rows].copy()
    save(name(i, n), rows=rows, H=S.features(x), margin=S.margin(x))
    print(f"part {i} of {n}: {len(rows)} recordings, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
