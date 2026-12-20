"""Step 27: external test with several faulty electrodes on SPH (Shandong Provincial Hospital, Liu et al 2022).

SPH: 25 770 recordings of 24 666 patients, 500 Hz, not used anywhere else in this work. Sample: the first recording of
every patient by record name, of which 6000 are drawn without replacement (numpy default_rng(0)); labels with at least
10 positives in the sample. Nothing is refitted or tuned on SPH. Faults: recorded noise from the held-out halves on
1, 2 or 3 distinct electrodes, each with its own segment, generator [23, kind == "ma", snr + 6, count]
(multilabel.faulty_sets), for electrode motion at -6 dB, muscle artefact at 0 dB and electrode motion at 12 dB, and
the clean recordings. Compared: the augmented classifier alone, the front end with three passes, the multi-label
decoder with the joint repair of the named set (one pass) and the joint repair of the true set; seeds 0-2 pair
decoders and classifiers. Paired bootstrap over recordings (1000 resamples, mean over seeds). The sample, the faults
and the comparisons were fixed before SPH was first read, and SPH was then read once; this script reproduces that run.

  python sph_test.py smoke   code path on 200 PTB-XL fold-9 records, one seed, no bootstrap (SPH is not read)
  python sph_test.py run     SPH -> results/sph_test.csv
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from classifier_headroom import predict as classify
from config import PROCESSED, RESULTS
from front_end import FrontEnd
from isolation_linear import load
from multilabel import faulty_sets
from repair_noise_seeds import macro_auc

N_SPH, SEED0 = 6000, 23
CONDITIONS = [("clean", 0, 0)] + [(kind, snr, f) for kind, snr in (("em", -6), ("ma", 0), ("em", 12)) for f in (1, 2, 3)]
METHODS = ["augmented", "front_end_3", "joint", "joint_true"]
CONTRASTS = [("joint", "front_end_3"), ("joint", "augmented"), ("front_end_3", "augmented"), ("joint", "joint_true")]


def sph_sample():
    meta = pd.read_parquet(PROCESSED / "sph_meta.parquet")
    first = meta.assign(i=np.arange(len(meta))).sort_values("record").drop_duplicates("patient", keep="first")
    idx = np.sort(np.random.default_rng(0).choice(np.sort(first["i"].values), N_SPH, replace=False))
    return meta.iloc[idx], idx


def main(mode):
    t0 = time.time()
    torch.set_num_threads(8)
    seeds = (0, 1, 2) if mode == "run" else (0,)
    fe = FrontEnd(seeds=seeds, multilabel=True)
    if mode == "run":
        meta, idx = sph_sample()
        x = load(idx, np.load(PROCESSED / "sph_X.npy", mmap_mode="r"))
    else:
        meta, x = fe.val_meta.iloc[:200], fe.y_val[:200]
    keep = meta[fe.classes].values.sum(axis=0) >= 10
    labels = meta[fe.classes].values.astype(int)[:, keep]
    n = len(x)
    boot = np.random.default_rng(0).integers(0, n, (1000 if mode == "run" else 0, n))
    print(f"{mode}: {n} records, {int(keep.sum())} labels  {time.time() - t0:.0f} s", flush=True)
    rows = []
    for kind, snr, count in CONDITIONS:
        if kind == "clean":
            y, true = x.copy(), [set() for _ in range(n)]
        else:
            y, true = faulty_sets(x, fe.banks, kind, snr, count, SEED0)
        y_true = fe.joint(y, true)
        probs = {m: [] for m in METHODS}
        exact, nonempty = [], []
        for s in seeds:
            reps = {"augmented": y, "front_end_3": fe.soft_repair(s, y, passes=3)[0], "joint_true": y_true}
            reps["joint"], named = fe.joint_repair(s, y)
            exact.append(np.mean([a == b for a, b in zip(named, true)]))
            nonempty.append(np.mean([len(a) > 0 for a in named]))
            for m in METHODS:
                probs[m].append(classify(fe.models[s][2], reps[m])[:, keep])
        auc = {m: float(np.mean([macro_auc(labels, p) for p in ps])) for m, ps in probs.items()}
        res = {"noise": kind, "snr_db": snr, "faulty_electrodes": count, "n": n, "labels": int(keep.sum()),
               **{f"auc_{m}": v for m, v in auc.items()}, "exact_joint": float(np.mean(exact)),
               "nonempty_joint": float(np.mean(nonempty))}
        if len(boot):
            bs = {m: np.array([[macro_auc(labels[i], p[i]) for i in boot] for p in ps]).mean(axis=0)
                  for m, ps in probs.items()}
            for a, b in CONTRASTS:
                q = np.quantile(bs[a] - bs[b], [0.025, 0.975])
                res[f"{a}_minus_{b}"] = auc[a] - auc[b]
                res[f"{a}_minus_{b}_lo"], res[f"{a}_minus_{b}_hi"] = float(q[0]), float(q[1])
        rows.append(res)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if not k.endswith(("_lo", "_hi"))},
              f"{time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    if mode == "run":
        d.to_csv(RESULTS / "sph_test.csv", index=False)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")
