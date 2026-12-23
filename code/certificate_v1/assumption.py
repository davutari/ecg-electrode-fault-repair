"""Test of the assumption that at most one electrode is disturbed, applied before the certificate.

If electrode F is disturbed and no other, the view without F is a view of a clean ECG, whatever F records. Two scores say how much a view looks like a clean one: the log-odds of any disturbance from the
fault decoder, and the energy between the beats, in coordinates in which clean ECGs have unit covariance. Electrode S is excluded as the only disturbed one if a score of the view without S reaches its critical
value on clean recordings; each score has half of the level, and the critical values follow the rule of the certificate.

- The electrodes that are not excluded contain the disturbed one with probability at least 1 - alpha, for every artefact on one electrode.
- The recording is withheld if all nine are excluded; for every artefact on one electrode this happens with probability at most alpha.
- A single electrode can make only one of the eight independent leads flat, unless two leads of the ECG are proportional. A recording with two or more flat leads is withheld as well.
"""
import numpy as np
from scipy.linalg import null_space

from certificate import critical
from geometry import A

FLAT = 0.01                                                         # mV, standard deviation of a lead without a signal


def alarm(decoder_views):
    """(9, n) log-odds of any disturbance in the view without S."""
    p = np.clip(decoder_views[:, :, 0].astype(np.float64), 1e-9, 1 - 1e-9)
    return np.log1p(-p) - np.log(p)


def energy(x, cov):
    """(9, n) logarithm of the median over time of the squared length of the view without S, whitened with the lead covariance of clean ECGs; x (n, 8, T) in mV."""
    x, out = np.asarray(x, np.float32), []
    x = x - x.mean(axis=2, keepdims=True)
    for s in range(9):
        N = null_space(A[:, [s]].T).T
        W = (np.linalg.cholesky(np.linalg.inv(N @ cov @ N.T)).T @ N).astype(np.float32)
        out.append(np.log(np.median((np.einsum("lm,nmt->nlt", W, x) ** 2).sum(axis=1), axis=1) + 1e-12))
    return np.stack(out).astype(np.float64)


def flat_leads(x):
    """Number of independent leads without a signal, x (n, 8, T) in mV."""
    return (np.asarray(x, np.float32).std(axis=2) < FLAT).sum(axis=1)


class OneElectrode:
    def __init__(self, decoder_views, x, cov, alpha=0.05):
        """Clean calibration recordings x with the class probabilities of the fault decoder on their nine views; cov: lead covariance of clean ECGs."""
        self.cov, q = cov, self.scores(decoder_views, x, cov)
        self.cut = np.array([[critical(v, alpha / len(q) * (q.shape[2] + 1) - 1) for v in s] for s in q])[:, :, None]

    @staticmethod
    def scores(decoder_views, x, cov):
        return np.stack([alarm(decoder_views), energy(x, cov)])

    def excluded(self, decoder_views, x):
        """(9, n): S cannot be the only disturbed electrode."""
        return (self.scores(decoder_views, x, self.cov) >= self.cut).any(axis=0)

    def withheld(self, decoder_views, x):
        return self.excluded(decoder_views, x).all(axis=0) | (flat_leads(x) > 1)


if __name__ == "__main__":
    from geometry import add
    rng = np.random.default_rng(0)
    c = rng.normal(size=(8, 12))
    c = c @ c.T / 12
    L = np.linalg.cholesky(c)
    level, seen = [], []
    for turn in range(150):                                         # recordings of different size; the disturbed electrode records noise of any size
        x = (np.exp(0.4 * rng.normal(size=(260, 1, 1))) * np.einsum("lm,nmt->nlt", L, rng.normal(size=(260, 8, 60)))).astype(np.float32)
        p = 1 / (1 + np.exp(rng.normal(size=(9, 260)) + rng.normal(size=260)))
        v = np.stack([p, 1 - p], axis=2)
        t, f, y, w = OneElectrode(v[:, :200], x[:200], c, 0.1), turn % 9, x[200:], v[:, 200:].copy()
        e = 30 * rng.normal(size=(60, 60))
        y = add(y, np.full(60, f), e)
        w[np.arange(9) != f, :, 0] = 1e-9
        out = t.excluded(w, y)
        assert np.abs(energy(y, c)[f] - energy(x[200:], c)[f]).max() < 1e-2 and out[np.arange(9) != f].all() and (t.withheld(w, y) == out[f]).all()
        level.append(out[f].mean())
        w[f, :, 0] = v[f, 200:, 0]
        seen.append(t.withheld(w, add(y, np.full(60, (f + 4) % 9), e[::-1].copy())).mean())
    assert 0.06 < np.mean(level) <= 0.105 and np.mean(seen) > 0.99, (np.mean(level), np.mean(seen))
    x = np.ones((3, 8, 50)) * np.sin(np.arange(50))
    x[1, 2] = 0
    x[2, 2:4] = 5
    assert flat_leads(x).tolist() == [0, 1, 2]
    print(f"tests passed: one electrode, withheld {np.mean(level):.3f} at 0.1; two electrodes, withheld {np.mean(seen):.3f}")
