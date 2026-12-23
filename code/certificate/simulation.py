"""Simulated sensor arrays with known laws: level, certified and guaranteed shares, and the limit of Theorem 3 with the exact likelihood ratio.

Sources s ~ N(0, C), readings x = B s + noise, a sensor (or electrode) F adds an arbitrary value to what it reaches; the decision of the unchanged system is D = 1 if w'x > t on the undisturbed readings.
Everything is Gaussian, so the log-odds of D = 1 given a view are exact, and the best test of level alpha / P(D = 0) between "D = 1" and "D = 0" on the view without two sensors is known: Theorem 3 as it stands,
with nothing estimated but its value on a large sample.

array    m sensors, each reaches its own reading only (redundant sensors of one quantity)
ecg      the eight independent leads and the nine electrodes of geometry.py: a limb electrode reaches every precordial lead; lead covariance of PTB-XL, decision on a random direction
Usage: simulation.py [--draws 20]       writes results/certificate/simulation.csv
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.stats import norm

from certificate import HIGH, LOW, critical
from recordings import OUT


class World:
    """One decision, sensors with the columns of `reach`: what sensor j adds is reach[:, j] times an arbitrary number. Readings N(0, C)."""

    def __init__(self, C, reach, w, share):
        self.C, self.A, self.m, self.L = C, reach, reach.shape[1], np.linalg.cholesky(C)
        self.w, self.sd = w, np.sqrt(w @ C @ w)
        self.t = norm.isf(share) * self.sd                          # P(D = 1) = share
        self.views = [(j,) for j in range(self.m)] + list(itertools.combinations(range(self.m), 2))
        self.at = {frozenset(v): i for i, v in enumerate(self.views)}
        self.read = [self._view(v) for v in self.views]
        self.odds = np.log(share / (1 - share))

    def _view(self, v):
        """Projection b that the sensors in v do not reach, coefficients of E(w'x | b x) and the standard deviation that is left."""
        b = null_space(self.A[:, list(v)].T).T
        S = b @ self.C @ b.T
        g = np.linalg.solve(S, b @ self.C @ self.w)
        return b, g, np.sqrt(max(self.w @ self.C @ self.w - g @ S @ g, 1e-12))

    def draw(self, n, rng):
        x = rng.normal(size=(n, len(self.C))) @ self.L.T
        return x, x @ self.w > self.t

    def h(self, x):
        """Exact log-odds of D = 1 given every view, (views, n)."""
        out = []
        for b, g, s in self.read:
            z = (x @ b.T @ g - self.t) / s
            out.append(norm.logsf(-z) - norm.logsf(z))
        return np.stack(out)

    def lam(self, x, size):
        """Exact log-likelihood ratio "sensor j is disturbed by N(0, size^2)" against "nothing is", read from the view without S, (S, n, j)."""
        out = np.zeros((self.m, len(x), self.m))
        for s in range(self.m):
            b, _, _ = self.read[s]
            y, S = x @ b.T, b @ self.C @ b.T
            for j in range(self.m):
                a = b @ self.A[:, j]
                if j != s and a @ a > 1e-12:
                    q = np.linalg.solve(S, a)
                    k = a @ q * size ** 2
                    out[s, :, j] = 0.5 * (y @ q) ** 2 * size ** 2 / (1 + k) - 0.5 * np.log1p(k)
        return out


def statistic(W, h, lam, sign, m=LOW, M=HIGH):
    return np.stack([np.max([sign * h[W.at[frozenset((s, j))]] + (0 if j == s else np.clip(lam[s][:, j], -m, M)) for j in range(W.m)], axis=0) for s in range(W.m)])


def study(W, name, rng, n, alpha=0.05, draws=20, size=5.0, big=40000):
    """Average over calibration samples. known: largest share of positive decisions certified under a strong disturbance; guaranteed: whatever the sensor reports; limit: Theorem 3."""
    scale, rows = np.sqrt(np.trace(W.C) / len(W.C)) * size, []
    x0, d0 = W.draw(big, rng)
    h0 = W.h(x0)
    limit = []
    for f in range(W.m):                                            # Theorem 3 for a disturbed sensor f: worst suspect S, exact ratio, level alpha / P(D = 0)
        power = []
        for s in range(W.m):
            if s != f:
                t = h0[W.at[frozenset((s, f))]]                     # monotone in the likelihood ratio of D = 1 against D = 0
                power.append((t[d0] >= np.quantile(t[~d0], 1 - min(alpha / (~d0).mean(), 1))).mean())
        limit.append(min(power))
    for turn in range(draws):
        x, d = W.draw(n, rng)
        y, e = W.draw(4000, rng)
        f = rng.integers(0, W.m, len(y))
        z = y + W.A[:, f].T * rng.normal(0, scale, (len(y), 1))
        i, r = np.arange(len(y)), dict(world=name, sensors=W.m, calibration=n, alpha=alpha, limit=float(np.mean(limit)))
        hc, hy, hz = W.h(x), W.h(y), W.h(z)
        for rule, ev in (("certificate", True), ("views alone", False)):
            zero = lambda q: np.zeros((W.m, len(q), W.m))
            lc, ly, lz = [W.lam(q, scale) if ev else zero(q) for q in (x, y, z)]
            m, M = (LOW, HIGH) if ev else (0.0, 0.0)
            tc = statistic(W, hc, lc, 1, m, M)
            c = np.array([critical(np.where(d, -np.inf, q), alpha * (n + 1) - 1) for q in tc])[:, None]
            ty, tz = statistic(W, hy, ly, 1, m, M), statistic(W, hz, lz, 1, m, M)
            g = ty[f, i] >= c[f, 0]
            for s in range(W.m):
                pair = np.stack([hy[W.at[frozenset((s, q))]] for q in range(W.m)])[f, i]
                g &= (f == s) | (pair - m >= c[s, 0])
            p = (tz >= c).all(axis=0)
            assert (p >= g).all()
            r |= {f"guaranteed, {rule}": g[e].mean(), f"disturbed, {rule}": p[e].mean(), f"wrong, {rule}": (ty[f, i] >= c[f, 0])[~e].sum() / len(e)}
        c = np.array([critical(np.where(d, -np.inf, q), alpha * (n + 1) - 1) for q in hc[: W.m]])[:, None]
        r["disturbed, one view per sensor"] = (hz[: W.m] >= c).all(axis=0)[e].mean()
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    a = ap.parse_args()
    t0, rng, rows = time.time(), np.random.default_rng(0), []

    def array(m, noise):
        """m sensors read one quantity with independent noise."""
        return World(np.ones((m, m)) + noise ** 2 * np.eye(m), np.eye(m), np.ones(m) / m, 0.2)

    for noise in (0.05, 0.1, 0.2, 0.5, 1.0):
        rows += study(array(9, noise), f"nine sensors, noise {noise:g}", rng, 800, draws=a.draws)
    for m in (5, 7, 13, 17):
        rows += study(array(m, 0.5), f"{m} sensors, noise 0.5", rng, 800, draws=a.draws)
    for n, alpha in ((100, 0.05), (400, 0.05), (3200, 0.05), (800, 0.02), (800, 0.10), (800, 0.20)):
        rows += study(array(9, 0.5), f"nine sensors, noise 0.5, n {n}, alpha {alpha:g}", rng, n, alpha, draws=a.draws)
    from geometry import A
    from study import COV
    C = np.load(COV)
    for k in range(4):                                              # the ECG: decisions on random directions of the lead space, unit variance per principal axis
        v = np.linalg.cholesky(np.linalg.inv(C)) @ rng.normal(size=8)
        rows += study(World(C, A, v, 0.2), f"ECG leads, direction {k + 1}", rng, 800, draws=a.draws)
    U, S, _ = np.linalg.svd(C)
    for k in range(3):                                              # and on the three main axes of the leads, where the electrodes are redundant
        rows += study(World(C, A, U[:, k], 0.2), f"ECG leads, principal axis {k + 1}", rng, 800, draws=a.draws)
    t = pd.DataFrame(rows).groupby(["world", "sensors", "calibration", "alpha"], sort=False).mean().reset_index()
    t.to_csv(OUT / "simulation.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")
    assert (t[[c for c in t if c.startswith("wrong")]].max(axis=1) < t.alpha * 1.15).all()
    assert all((t[f"guaranteed, {q}"] <= t.limit + 0.02).all() for q in ("certificate", "views alone"))


if __name__ == "__main__":
    main()
