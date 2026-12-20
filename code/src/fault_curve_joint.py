"""Step 26: several faulty electrodes on PTB-XL fold 9, multi-label decoder with joint repair (multilabel.py).

Same faults as fault_curve.py (recorded em / ma noise from the held-out halves, each faulty electrode with its own
segment at the given SNR, electrodes distinct, generator [17, kind == "ma", snr + 6, count]) and the same classifiers
(augreal, seeds 0-2, each paired with the decoders of its seed). Compared in every condition: the augmented classifier
alone; the front end of fault_curve.py with three passes; the multi-label decoder with the joint repair of the named
set, one pass; and the joint repair of the true set. Paired bootstrap over records (1000 resamples, mean over seeds).
Also the share of records whose set the decoder names exactly, the share with a non-empty set, the mean size of the
named sets and the signal-to-error ratio over the eight leads (as repair_fidelity.py; median over records, mean over
seeds). Writes results/fault_curve_joint.csv.

  python fault_curve_joint.py          all conditions
  python fault_curve_joint.py smoke    code path on 300 records, one seed, no bootstrap, nothing written
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from config import RESULTS
from front_end import FrontEnd
from multilabel import faulty_sets
from repair_fidelity import ser
from repair_noise_seeds import macro_auc

CONDITIONS = [("clean", 0, 0)] + [(kind, snr, f) for kind, snr in (("em", -6), ("em", 0), ("ma", 0)) for f in (1, 2, 3)]
METHODS = ["augmented", "front_end_3", "joint", "joint_true"]
CONTRASTS = [("joint", "augmented"), ("joint", "front_end_3"), ("joint", "joint_true"), ("front_end_3", "augmented")]


def main(smoke=False):
    t0 = time.time()
    torch.set_num_threads(8)
    seeds = (0,) if smoke else (0, 1, 2)
    fe = FrontEnd(seeds=seeds, multilabel=True)
    x, labels = fe.y_val, fe.labels
    if smoke:
        x, labels = x[:300], labels[:300]
    n = len(x)
    boot = np.random.default_rng(0).integers(0, n, (0 if smoke else 1000, n))
    rows = []
    for kind, snr, count in CONDITIONS:
        if kind == "clean":
            y, true = x.copy(), [set() for _ in range(n)]
        else:
            y, true = faulty_sets(x, fe.banks, kind, snr, count, 17)
        y_true = fe.joint(y, true)
        probs = {m: [] for m in METHODS}
        exact, nonempty, size, sers = [], [], [], {m: [] for m in METHODS}
        for s in seeds:
            reps = {"augmented": y, "front_end_3": fe.soft_repair(s, y, passes=3)[0], "joint_true": y_true}
            reps["joint"], named = fe.joint_repair(s, y)
            exact.append(np.mean([a == b for a, b in zip(named, true)]))
            nonempty.append(np.mean([len(a) > 0 for a in named]))
            size.append(np.mean([len(a) for a in named if a]) if any(named) else 0.0)
            for m in METHODS:
                probs[m].append(fe.classify(s, reps[m]))
                if kind != "clean":
                    sers[m].append(float(np.median(ser(x, reps[m]))))
        auc = {m: float(np.mean([macro_auc(labels, p) for p in ps])) for m, ps in probs.items()}
        res = {"noise": kind, "snr_db": snr, "faulty_electrodes": count, **{f"auc_{m}": v for m, v in auc.items()},
               "exact_joint": float(np.mean(exact)), "nonempty_joint": float(np.mean(nonempty)),
               "size_joint": float(np.mean(size))}
        if len(boot):
            bs = {m: np.array([[macro_auc(labels[b], p[b]) for b in boot] for p in ps]).mean(axis=0)
                  for m, ps in probs.items()}
            for a, b in CONTRASTS:
                q = np.quantile(bs[a] - bs[b], [0.025, 0.975])
                res[f"{a}_minus_{b}"] = auc[a] - auc[b]
                res[f"{a}_minus_{b}_lo"], res[f"{a}_minus_{b}_hi"] = float(q[0]), float(q[1])
        if kind != "clean":
            res.update({f"ser_{m}": float(np.mean(v)) for m, v in sers.items()})
        rows.append(res)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if not k.endswith(("_lo", "_hi"))},
              f"{time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    if not smoke:
        d.to_csv(RESULTS / "fault_curve_joint.csv", index=False)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


if __name__ == "__main__":
    main(smoke=len(sys.argv) > 1 and sys.argv[1] == "smoke")
