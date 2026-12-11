"""Step 24: does the per-recording residual variance of step 23 change the accuracy behind the front end?

Front end of front_end.py (wide decoder, two passes) with the soft gain computed from
  population  v_k of the training covariance (the method of the paper),
  scaled      v_k times the energy of the record in the directions orthogonal to a_k, relative to its mean over the
              training records (step 23: higher signal-to-error ratio at 0 to 6 dB, more changes on clean records).
Test faults of the main table (FrontEnd.final_faults, the generator of repair_noise_seeds.py), PTB-XL fold 9,
augmented classifier, seeds 0-2. Gain of the scaled variant over the population variant with a paired bootstrap over
records (1000 resamples, as in front_end.paired_gain).
Writes results/repair_gain_variant.csv.
"""
import numpy as np
import pandas as pd

from config import RESULTS
from front_end import SEEDS, FrontEnd, paired_gain
from isolation_cnn import predict
from isolation_learned import A32
from isolation_linear import A
from repair_noise_seeds import macro_auc


class ScaledFrontEnd(FrontEnd):
    def __init__(self):
        super().__init__()
        a2 = (A ** 2).sum(axis=0)
        self.proj = [np.eye(8) - np.outer(A[:, j], A[:, j]) / a2[j] for j in range(9)]
        self.free_mean = np.array([np.trace(self.proj[j] @ self.cov) for j in range(9)])

    def remove_scaled(self, y, k):
        """Soft repair of electrode k[i] in record i with the residual variance scaled to the record."""
        y = y.copy()
        mean = y.mean(axis=2, keepdims=True)
        for j in range(9):
            sel = k == j
            if not sel.any():
                continue
            yc = (y - mean)[sel]
            e = np.einsum("l,nlt->nt", self.u[j], yc - np.einsum("lm,nmt->nlt", self.r[j], yc))
            free = np.einsum("nlt,nlt->n", np.einsum("lm,nmt->nlt", self.proj[j], yc), yc) / yc.shape[2]
            v = self.v[j] * free / self.free_mean[j]
            s2 = np.maximum(e.var(axis=1) - v, 0)
            y[sel] = yc - A32[:, j][None, :, None] * (s2 / (s2 + v))[:, None, None] * e[:, None, :] + mean[sel]
        return y.astype(np.float32)

    def soft_repair_scaled(self, seed, y, passes=2):
        dec, thr, _ = self.models[seed]
        for _ in range(passes):
            p = predict(dec, y)
            k = np.where(1 - p[:, 0] > thr, p[:, 1:10].argmax(axis=1), -1)
            y = self.remove_scaled(y, k)
        return y


def main():
    fe = ScaledFrontEnd()
    n = len(fe.y_val)
    boot = np.random.default_rng(0).integers(0, n, (1000, n))
    rows = []
    for kind, snr, count in (("clean", 0, 0), ("em", -6, 1), ("em", 0, 1), ("em", 6, 1), ("ma", -6, 1), ("ma", 0, 1),
                             ("em", 0, 2), ("ma", 0, 2)):
        y = fe.final_faults(kind, snr, count)
        base, pop, scaled = [], [], []
        for s in SEEDS:
            base.append(fe.classify(s, y))
            pop.append(fe.classify(s, fe.soft_repair(s, y)[0]))
            scaled.append(fe.classify(s, fe.soft_repair_scaled(s, y)))
        auc = {name: np.mean([macro_auc(fe.labels, p) for p in preds])
               for name, preds in (("augmented", base), ("front_end", pop), ("front_end_scaled", scaled))}
        gain, lo, hi = paired_gain(fe.labels, scaled, pop, boot)
        res = {"noise": kind, "snr_db": snr if kind != "clean" else np.nan, "faulty_electrodes": count, **auc,
               "scaled_minus_population": gain, "lo": lo, "hi": hi}
        rows.append(res)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "repair_gain_variant.csv", index=False)
    print("FINAL TABLE")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
