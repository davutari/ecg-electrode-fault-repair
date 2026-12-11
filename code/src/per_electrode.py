"""Step 18: loss and recovery by faulty electrode.

Every record of PTB-XL fold 9 receives recorded electrode-motion noise (held-out half of the records) on the same
electrode k, for each of the nine electrodes, at -6 and 0 dB. Augmented classifier alone against the front end of
front_end.py (wide decoder, soft repair, two passes), seeds 0-2. Also: share of records in which the first pass
names electrode k. Gain with a paired bootstrap over records (1000 resamples, mean over seeds).
Writes results/per_electrode.csv.
"""
import numpy as np
import pandas as pd

from config import RESULTS
from front_end import ELECTRODES, SEEDS, FrontEnd, paired_gain
from repair_noise_seeds import macro_auc


def main():
    fe = FrontEnd()
    n = len(fe.y_val)
    boot = np.random.default_rng(0).integers(0, n, (1000, n))
    clean = np.mean([macro_auc(fe.labels, fe.classify(s, fe.y_val)) for s in SEEDS])
    rows = []
    for snr in (-6, 0):
        for k, name in enumerate(ELECTRODES):
            y, _ = fe.on_electrode("em", snr, np.full(n, k), np.random.default_rng([41, snr + 6, k]))
            base, rep, named, detected = [], [], [], []
            for s in SEEDS:
                yr, first = fe.soft_repair(s, y)
                base.append(fe.classify(s, y))
                rep.append(fe.classify(s, yr))
                named.append((first == k).mean())
                detected.append((first >= 0).mean())
            gain, lo, hi = paired_gain(fe.labels, rep, base, boot)
            res = {"noise": "em", "snr_db": snr, "electrode": name, "clean": clean,
                   "augmented": np.mean([macro_auc(fe.labels, p) for p in base]),
                   "front_end": np.mean([macro_auc(fe.labels, p) for p in rep]),
                   "gain": gain, "gain_lo": lo, "gain_hi": hi,
                   "detected": np.mean(detected), "named_correctly": np.mean(named)}
            rows.append(res)
            print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in res.items()}, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "per_electrode.csv", index=False)
    print("FINAL TABLE")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
