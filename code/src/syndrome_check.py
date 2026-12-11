"""First check of the idea: how much redundancy do the stored 12-lead ECGs carry, and which faults does it expose?

1. Exact parity relations (Einthoven, Goldberger): size of the syndrome on clean records of every database.
2. Dipole redundancy: share of the energy of the 8 independent leads outside a rank-3 subspace.
3. Two fault models on PTB-XL: noise added to one stored lead, and noise added to one electrode (left arm).

Writes results/syndrome_check.csv.
"""
import argparse

import numpy as np
import pandas as pd

from config import EXTERNAL_SOURCES, INDEPENDENT, PROCESSED, RESULTS, TRAIN_SOURCE

# Rows: III = II - I, aVR = -(I + II)/2, aVL = I - II/2, aVF = II - I/2.  H @ x = 0 for a consistent record.
H = np.zeros((4, 12), dtype=np.float32)
H[0, [0, 1, 2]] = [1, -1, 1]
H[1, [0, 1, 3]] = [0.5, 0.5, 1]
H[2, [0, 1, 4]] = [-1, 0.5, 1]
H[3, [0, 1, 5]] = [0.5, -1, 1]

# Effect of a potential e added to the left-arm electrode on the 12 leads (Wilson terminal = mean of RA, LA, LL).
LA_SIGNATURE = np.array([1, 0, -1, -0.5, 1, -0.5] + [-1 / 3] * 6, dtype=np.float32)


def rms(a, axis=None):
    return np.sqrt(np.mean(np.square(a), axis=axis))


def syndrome_ratio(x):
    """x: (n, 12, t). RMS of the syndrome relative to the RMS of the limb leads, per record."""
    s = np.einsum("pl,nlt->npt", H, x)
    return rms(s, axis=(1, 2)) / (rms(x[:, :6], axis=(1, 2)) + 1e-9)


def rank3_residual(x):
    """Share of the energy of the 8 independent leads that a rank-3 (single dipole) model does not explain."""
    out = np.empty(len(x), dtype=np.float32)
    for i, rec in enumerate(x[:, INDEPENDENT]):
        sv = np.linalg.svd(rec - rec.mean(axis=1, keepdims=True), compute_uv=False)
        out[i] = (sv[3:] ** 2).sum() / ((sv ** 2).sum() + 1e-12)
    return out


def sample(source, n, rng):
    arr = np.load(PROCESSED / f"{source}_X.npy", mmap_mode="r")
    idx = np.sort(rng.choice(len(arr), size=min(n, len(arr)), replace=False))
    return np.asarray(arr[idx], dtype=np.float32)


def row(source, condition, x):
    sr, rr = syndrome_ratio(x), rank3_residual(x)
    return {"source": source, "condition": condition, "n": len(x),
            "syndrome_ratio_median": np.median(sr), "syndrome_ratio_p95": np.percentile(sr, 95),
            "rank3_residual_median": np.median(rr), "rank3_residual_p95": np.percentile(rr, 95)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = []
    for source in [TRAIN_SOURCE] + EXTERNAL_SOURCES:
        x = sample(source, args.n, rng)
        rows.append(row(source, "clean", x))
        if source != TRAIN_SOURCE:
            continue
        # Noise with the RMS of the record's own lead I, band-limited by a moving average (electrode-motion like).
        noise = rng.standard_normal((len(x), x.shape[2] + 9)).astype(np.float32)
        noise = np.stack([np.convolve(v, np.ones(10) / 10, mode="valid") for v in noise])
        noise *= (rms(x[:, 0], axis=1) / rms(noise, axis=1))[:, None]
        lead_fault = x.copy()
        lead_fault[:, 4] += noise                                   # stored lead aVL only
        rows.append(row(source, "noise on stored lead aVL", lead_fault))
        electrode_fault = x + LA_SIGNATURE[None, :, None] * noise[:, None, :]
        rows.append(row(source, "noise on electrode LA", electrode_fault))

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "syndrome_check.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
