"""Step 23: why the soft repair stays below the hard repair at 0 to 6 dB (signal level, oracle electrode, no classifier).

The soft gain g = s2 / (s2 + v_k) is the Wiener gain for a fault of variance s2 and a clean residual of variance v_k
along a_k. The method uses for v_k the mean over the training records. A single record has its own residual variance,
which this script compares with v_k, together with three gains for the true electrode:
  population  v_k of the training covariance (the method of the paper; reproduces repair_fidelity.csv),
  scaled      v_k times the energy of the record in the directions orthogonal to a_k, relative to the mean of that
              energy over the training records; computable from the faulty record, since the fault does not reach
              these directions,
  best        the least-squares gain <e, e_hat> / <e_hat, e_hat> with the true fault e: the best scalar gain for the
              record, not computable in practice (upper bound).
PTB-XL fold 9, recorded electrode motion and muscle artefact (held-out half, the draws of repair_fidelity.py) on
every electrode in turn, -12 to 24 dB; clean records: the population and scaled gains without a fault (false alarm
on every record), with the share of records that the repair changes at all, and the front end (decoder of seed 0,
two passes) with either gain: alarms, records changed and their signal-to-error ratio.
Writes results/repair_variance_check.csv and results/repair_variance_ratio.csv.
"""
import numpy as np
import pandas as pd

from config import RESULTS
from front_end import ELECTRODES, FrontEnd
from isolation_cnn import predict
from isolation_learned import A32
from isolation_linear import A
from repair_fidelity import ser, summary


def main():
    fe = FrontEnd(seeds=(0,), classifiers=False)
    y0 = fe.y_val
    n = len(y0)
    a2 = (A ** 2).sum(axis=0)
    proj = [np.eye(8) - np.outer(A[:, j], A[:, j]) / a2[j] for j in range(9)]       # onto the complement of a_j
    free_mean = np.array([np.trace(proj[j] @ fe.cov) for j in range(9)])            # mean fault-free energy

    def parts(y, j):
        """Centred record, its mean, the fault estimate e_hat and the scaled residual variance of every record."""
        mean = y.mean(axis=2, keepdims=True)
        yc = (y - mean).astype(np.float64)
        e_hat = np.einsum("l,nlt->nt", fe.u[j], yc - np.einsum("lm,nmt->nlt", fe.r[j], yc))
        free = np.einsum("nlt,nlt->n", np.einsum("lm,nmt->nlt", proj[j], yc), yc) / yc.shape[2]
        return yc, mean, e_hat, fe.v[j] * free / free_mean[j]

    def repaired(yc, mean, e_hat, j, g):
        return (yc - A32[:, j][None, :, None] * g[:, None, None] * e_hat[:, None, :] + mean).astype(np.float32)

    def wiener(e_hat, v):
        s2 = np.maximum(e_hat.var(axis=1) - v, 0)
        return s2 / (s2 + v)

    rows, ratio = [], []
    for j, name in enumerate(ELECTRODES):                       # clean records: residual variance and false alarms
        yc, mean, e_hat, v_scaled = parts(y0, j)
        r_var = e_hat.var(axis=1)                               # without a fault, e_hat is the clean residual
        ratio.append({"electrode": name, "v_k": fe.v[j], **{f"residual/v_k {q}": np.quantile(r_var / fe.v[j], q)
                                                             for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                      "mean residual/v_k": np.mean(r_var / fe.v[j]),
                      "corr(log residual, log scaled v)": np.corrcoef(np.log(r_var), np.log(v_scaled))[0, 1]})
        for method, g in (("population", wiener(e_hat, fe.v[j])), ("scaled", wiener(e_hat, v_scaled))):
            x = ser(y0, repaired(yc, mean, e_hat, j, g))
            rows.append({"noise": "clean", "snr_db": np.nan, "electrode": name, "method": method,
                         "changed": float(np.mean(g > 0)), **summary(x),
                         "median_changed": float(np.median(x[g > 0])) if (g > 0).any() else np.nan})

    def front_end(y, scaled):
        """Two passes of the decoder of seed 0 and the soft repair; alarms and records changed (gain above zero)."""
        dec, thr, _ = fe.models[0]
        out, alarm, changed = y.copy(), np.zeros(n, bool), np.zeros(n, bool)
        for _ in range(2):
            p = predict(dec, out)
            k = np.where(1 - p[:, 0] > thr, p[:, 1:10].argmax(axis=1), -1)
            alarm |= k >= 0
            for j in range(9):
                sel = np.flatnonzero(k == j)
                if len(sel):
                    yc, mean, e_hat, v_scaled = parts(out[sel], j)
                    g = wiener(e_hat, v_scaled if scaled else fe.v[j])
                    out[sel] = repaired(yc, mean, e_hat, j, g)
                    changed[sel] |= g > 0
        return out, alarm, changed

    for method, scaled in (("front end, population", False), ("front end, scaled", True)):   # clean records
        yr, alarm, changed = front_end(y0, scaled)
        x = ser(y0, yr)
        rows.append({"noise": "clean", "snr_db": np.nan, "electrode": "decoder", "method": method,
                     "alarms": float(alarm.mean()), "changed": float(changed.mean()), **summary(x),
                     "median_changed": float(np.median(x[changed])) if changed.any() else np.nan})
    for kind in ("em", "ma"):
        for snr in (-12, -6, 0, 6, 12, 18, 24):
            for j, name in enumerate(ELECTRODES):
                kk = np.full(n, j)
                y, e = fe.on_electrode(kind, snr, kk, np.random.default_rng([53, kind == "ma", snr + 12, j]))
                yc, mean, e_hat, v_scaled = parts(y, j)
                ec = e - e.mean(axis=1, keepdims=True)
                gains = {"population": wiener(e_hat, fe.v[j]), "scaled": wiener(e_hat, v_scaled),
                         "best": np.einsum("nt,nt->n", ec, e_hat) / np.einsum("nt,nt->n", e_hat, e_hat)}
                for method, g in gains.items():
                    rows.append({"noise": kind, "snr_db": snr, "electrode": name, "method": method,
                                 "mean_gain": float(np.mean(g)), **summary(ser(y0, repaired(yc, mean, e_hat, j, g)))})
            print(kind, snr, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "repair_variance_check.csv", index=False)
    pd.DataFrame(ratio).to_csv(RESULTS / "repair_variance_ratio.csv", index=False)
    print("FINAL TABLE")
    print(pd.DataFrame(ratio).round(3).to_string(index=False))
    g = d[d.noise != "clean"].assign(group=lambda x: np.where(x.electrode.isin(["RA", "LA", "LL"]), "limb", "chest"))
    print(g.groupby(["noise", "group", "snr_db", "method"])["median"].mean().unstack("method").round(1).to_string())
    print(d[d.noise == "clean"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
