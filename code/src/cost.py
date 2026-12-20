"""Step 21: size and computing time of the front end and of the classifiers (CPU, 8 threads).

Parameters of the decoder, the multi-label decoder, the small CNN and the residual network; time per record for the
decoders, one repair pass and one joint repair pass (linear algebra only; one to three faulty electrodes drawn at
random for every record, with the matrices of the sets already computed in the warm-up run), the two front ends and the
two classifiers, in batches of 512 records of PTB-XL fold 9 and for a single record, and the time to compute the
matrices of one set of three electrodes. Median of 5 repetitions after one warm-up run.
Writes results/cost.csv.
"""
import platform
import time

import numpy as np
import pandas as pd
import torch

from classifier_headroom import build
from config import RESULTS
from front_end import EXP, FrontEnd
from isolation_cnn import predict
from multilabel import joint_matrices, predict_sigmoid


def timed(f, reps=5):
    f()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


def main():
    fe = FrontEnd(seeds=(0,), multilabel=True)
    dec, thr, clf = fe.models[0]
    mdec = fe.multi[0][0]
    res = build("resnet", len(fe.classes))
    res.load_state_dict(torch.load(EXP / "classifier_augreal_resnet.pt"))
    count = lambda m: sum(p.numel() for p in m.parameters())
    y = fe.y_val[:512]
    one = fe.y_val[:1]
    rng = np.random.default_rng(0)
    k = rng.integers(0, 9, len(y))
    sets = [set(rng.choice(9, int(rng.integers(1, 4)), replace=False).tolist()) for _ in range(len(y))]
    rows = [{"part": "decoder", "parameters": count(dec)}, {"part": "classifier, small CNN", "parameters": count(clf)},
            {"part": "multi-label decoder", "parameters": count(mdec)},
            {"part": "joint repair (covariance 8 x 8)", "parameters": 64},
            {"part": "classifier, residual network", "parameters": count(res)},
            {"part": "repair (9 matrices 8 x 8, 9 scalars)", "parameters": 9 * 64 + 9}]
    tasks = {"decoder": lambda x: predict(dec, x),
             "repair, one pass": lambda x: fe.remove(x, k[:len(x)]),
             "front end, two passes": lambda x: fe.soft_repair(0, x),
             "multi-label decoder": lambda x: predict_sigmoid(mdec, x),
             "joint repair, one pass": lambda x: fe.joint(x, sets[:len(x)]),
             "multi-label front end, one pass": lambda x: fe.joint_repair(0, x),
             "classifier, small CNN": lambda x: fe.classify(0, x),
             "classifier, residual network": lambda x: torch.sigmoid(res.eval()(torch.from_numpy(x))).detach().numpy()}
    for name, f in tasks.items():
        with torch.no_grad():
            batch = timed(lambda: f(y)) / len(y)
            single = timed(lambda: f(one))
        rows.append({"part": name, "ms_per_record_batch512": 1000 * batch, "ms_single_record": 1000 * single})
        print(rows[-1], flush=True)
    rows.append({"part": "matrices of one set of three electrodes", "ms_single_record":
                 1000 * timed(lambda: joint_matrices((0, 4, 8), fe.cov))})
    print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d["machine"] = f"{platform.processor()}, torch {torch.__version__}, {torch.get_num_threads()} threads"
    d.to_csv(RESULTS / "cost.csv", index=False)
    print("FINAL TABLE")
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
