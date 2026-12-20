"""Multi-label fault decoder and joint soft repair, for recordings with one or more faulty electrodes.

The decoder has the architecture and the inputs of the wide decoder (isolation_wide.py) with nine sigmoid outputs, one
per electrode (train_multilabel.py). The electrodes whose output exceeds a threshold theta, set on PTB-XL fold 8
(tune_multilabel.py), form the faulty set F; if more than four pass, the four most probable are kept. The joint repair
is the soft repair of front_end.py with the signature a_k replaced by the matrix A_F of the signatures of the set. The
directions B_F orthogonal to the columns of A_F carry no fault and predict the component of the leads in span(A_F):

    R_F = C B_F^T (B_F C B_F^T)^-1 B_F,     e = A_F^+ (y - R_F y),     V_F = A_F^+ (I - R_F) C (I - R_F)^T A_F^+T,

e (f x T) is the estimated fault content of the f electrodes plus the prediction error, whose covariance is V_F. It is
removed with a matrix Wiener gain,

    S = [e e^T / T - V_F]_+ ,     G = S (S + V_F)^-1 ,     y_rep = y - A_F G e,

where [.]_+ sets negative eigenvalues to zero. For one electrode this is the soft repair of eq. (soft) in front_end.py.
Recordings with an empty set are left unchanged; the leads are centred before the repair and their means restored.
"""
import numpy as np
import torch
from scipy.linalg import null_space

from isolation_learned import A32
from isolation_linear import A
from isolation_real_noise import segments

MAX_SIZE = 4


def predict_sigmoid(model, y, batch=512):
    """(n, 9) probabilities that each electrode is faulty."""
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(y[i:i + batch]))).numpy()
                               for i in range(0, len(y), batch)])


def select(p, theta, max_size=MAX_SIZE):
    """Boolean (n, 9) masks of the faulty sets: outputs above theta, at most the max_size most probable."""
    m = p > theta
    over = m.sum(axis=1) > max_size
    if over.any():
        mm = np.zeros((int(over.sum()), 9), bool)
        np.put_along_axis(mm, np.argsort(-p[over], axis=1)[:, :max_size], True, axis=1)
        m[over] = mm
    return m


def sets_of(masks):
    return [set(np.flatnonzero(row).tolist()) for row in masks]


def joint_matrices(cols, cov):
    """A_F, R_F, A_F^+ and V_F of the set cols for the lead covariance cov."""
    af = A[:, list(cols)]
    b = null_space(af.T).T
    r = cov @ b.T @ np.linalg.inv(b @ cov @ b.T) @ b
    p = np.linalg.pinv(af)
    m = np.eye(8) - r
    v = p @ m @ cov @ m.T @ p.T
    return af, r, p, v


class JointRepair:
    """Joint soft repair of the faulty set of each recording; the matrices of a set are computed on its first use."""

    def __init__(self, cov):
        self.cov, self.cache = cov, {}

    def __call__(self, y, sets):
        y = y.astype(np.float64)
        mean = y.mean(axis=2, keepdims=True)
        yc = y - mean
        out = yc.copy()
        keys = [tuple(sorted(int(k) for k in s)) for s in sets]
        for key in set(keys):
            if not key:
                continue
            idx = np.array([i for i, q in enumerate(keys) if q == key])
            if key not in self.cache:
                self.cache[key] = joint_matrices(key, self.cov)
            af, r, p, v = self.cache[key]
            z = yc[idx]
            e = np.einsum("fl,nlt->nft", p, z - np.einsum("lm,nmt->nlt", r, z))
            for a, i in enumerate(idx):
                s = e[a] @ e[a].T / e.shape[2] - v
                w, q = np.linalg.eigh((s + s.T) / 2)
                s = (q * np.maximum(w, 0)) @ q.T
                g = s @ np.linalg.inv(s + v)
                out[i] = z[a] - af @ g @ e[a]
        return (out + mean).astype(np.float32)


def faulty_sets(x, banks, kind, snr, count, seed0):
    """Recorded noise on count distinct electrodes of every recording, each with its own segment at the given SNR
    relative to the recording's RMS; the generator [seed0, kind == "ma", snr + 6, count] is that of fault_curve.py
    (seed0 = 17 on fold 9). Returns the faulty recordings and the true sets."""
    n, t = len(x), x.shape[2]
    scale = np.sqrt(np.mean(x ** 2, axis=(1, 2)))
    rng = np.random.default_rng([seed0, kind == "ma", snr + 6, count])
    order = np.argsort(rng.random((n, 9)), axis=1)
    y = x.copy()
    for c in range(count):
        e = segments(banks[kind], n, t, rng) * (scale * 10 ** (-snr / 20))[:, None]
        y = y + A32[:, order[:, c]].T[:, :, None] * e[:, None, :]
    return y.astype(np.float32), [set(int(k) for k in row) for row in order[:, :count]]
