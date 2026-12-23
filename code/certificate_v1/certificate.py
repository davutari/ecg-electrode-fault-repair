"""Certificate of the decisions of a classifier when one electrode, not known which, recorded something arbitrary.

Null hypothesis H(S,l): only electrode S is disturbed and the decision for label l on the clean recording is negative. Statistic, a generalised likelihood
ratio over the electrode j that is disturbed instead of S:

    T(S,l) = max over j != S of [ h(S+j,l) + clip(lambda_j(S), -m, M) ]

h(V,l): log-odds of a positive clean decision given the view without V; lambda_j(S): log-odds "electrode j is disturbed" against "nothing is", read from the view
without S. A decision is certified positive if H(S,l) is refuted for all nine S; the negative certificate uses -h.

Critical values come from n clean recordings. For each of them the largest T(S,l) is taken over the labels whose clean decision is negative (positive certificate) or, with -h, positive
(negative certificate): the value a wrong certificate would need. The critical value is the smallest one that at most alpha (n + 1) - 1 of these n maxima reach.

Level (Theorem 1): all terms are views without S, so the statistic of the disturbed electrode is that of the clean recording, whatever was recorded. The probability that a recording
receives a wrong certificate of a kind, for any of its labels, is at most alpha. The labels may depend on each other in any way.
Strict version, per="label": every label has critical values of its own; a positive decision is certified negative with probability at most alpha, and there is at most alpha wrong positive
certificate per positive decision, label by label. A label needs at least 1 / alpha positive calibration decisions, otherwise it stays open.
Bound (Theorem 2): T(S,l) >= h(S+F,l) - m for the disturbed electrode F, a clean view; the share certified for every artefact is measured on clean recordings.
"""
import numpy as np

from geometry import OTHER, PAIR


def critical(values, allowed):
    """Smallest v with at most `allowed` of the values at or above it; infinite if not even zero values are allowed."""
    k = int(np.floor(allowed + 1e-9))
    if k < 0:
        return np.inf
    return np.nextafter(np.sort(values)[::-1][k], np.inf) if k < len(values) else -np.inf


def evidence(decoder_views):
    """lambda_j(S), (9 S, n, 9 j), from the class probabilities (none, nine electrodes, ...) of a fault decoder on the nine views without one electrode."""
    q = np.clip(decoder_views.astype(np.float64), 1e-9, 1)
    return np.log(q[:, :, 1:10]) - np.log(q[:, :, :1])


def statistic(h, lam, sign, m, M):
    """T(S,l), (9 S, n, L). h: (45 views, n, L). lam None: no evidence term."""
    weight = lambda s, j: 0.0 if lam is None else np.clip(lam[s][:, j], -m, M)[:, None]
    return np.stack([np.max([sign * h[PAIR[s, j]] + weight(s, j) for j in OTHER[s]], axis=0) for s in range(9)])


def needed(t, wrong):
    """Largest statistic of each recording among the labels for which the certificate would be wrong; -inf without such a label. t: (..., n, L), wrong: (n, L)."""
    return np.where(wrong, t, -np.inf).max(axis=-1)


class Certificate:
    def __init__(self, h, lam, decision, alpha=0.05, m=2.0, M=2.0, chosen="fixed", per="recording"):
        """Clean calibration recordings, one per patient: h, lam and the decisions to be certified, (n, L).

        chosen: "fixed", the disturbed electrode does not depend on the recording, one critical value per electrode; "any", it may be chosen with knowledge of everything, one common
        critical value."""
        self.m, self.M = (m, M) if lam is not None else (0.0, 0.0)
        self.alpha, self.allowed = alpha, alpha * (len(decision) + 1) - 1                      # calibration recordings allowed at or above the critical value
        tp, tn = statistic(h, lam, 1, self.m, self.M), statistic(h, lam, -1, self.m, self.M)
        if chosen == "any":
            tp, tn = [np.tile(q.max(axis=0), (9, 1, 1)) for q in (tp, tn)]
        L, count = decision.shape[1], decision.sum(axis=0)
        if per == "recording":
            c = [[[critical(needed(t[s], wrong), self.allowed)] * L for s in range(9)] for t, wrong in ((tp, ~decision), (tn, decision))]
        else:
            c = [[[critical(t[s][wrong[:, l], l], alpha * (count[l] + more) - 1) for l in range(L)] for s in range(9)] for t, wrong, more in ((tp, ~decision, 0), (tn, decision, 1))]
        self.c_positive, self.c_negative = np.array(c[0]), np.array(c[1])                      # (9 S, L)

    def refuted(self, h, lam):
        """Hypotheses refuted, two arrays (9 S, n, L). An electrode S that is not refuted is one on which the finding depends."""
        tp, tn = statistic(h, lam, 1, self.m, self.M), statistic(h, lam, -1, self.m, self.M)
        return tp >= self.c_positive[:, None], tn >= self.c_negative[:, None]

    def issue(self, h, lam):
        rp, rn = self.refuted(h, lam)
        p, n = rp.all(axis=0), rn.all(axis=0)
        return p & ~n, n & ~p

    def guaranteed(self, h, lam):
        """Clean recordings: certified whatever electrode F records? Two arrays (9 F, n, L)."""
        rp, rn = self.refuted(h, lam)
        p, n = [], []
        for f in range(9):
            q = h[[PAIR[s, f] for s in OTHER[f]]]
            p.append(rp[f] & (q - self.m >= self.c_positive[OTHER[f]][:, None]).all(axis=0))
            n.append(rn[f] & (-q - self.m >= self.c_negative[OTHER[f]][:, None]).all(axis=0))
        return np.stack(p), np.stack(n)


def _test():
    """Simulated views: level kept and bound never undercut, whatever the disturbed views and the evidence say; level kept with dependent labels and few recordings."""
    rng = np.random.default_rng(0)

    def draw(n):
        x = rng.normal(-2.2, 1.5, (n, 3))
        return x > 0, np.stack([2 * (x + rng.normal(0, 0.5, x.shape)) for _ in range(45)]), rng.normal(-5, 1.5, (9, n, 9))

    (dc, hc, lc), (d, h, lam) = draw(6000), draw(6000)
    n = np.arange(len(d))
    for chosen in ("fixed", "any"):
        C = Certificate(hc, lc, dc, chosen=chosen)
        gp, gn = C.guaranteed(h, lam)
        for size in (0.0, 3.0, 50.0):
            k = rng.integers(0, 9, len(d)) if chosen == "fixed" else statistic(h, lam, 1, C.m, C.M).max(axis=2).argmax(axis=0)
            y, ly = h.copy(), lam.copy()
            for a in range(9):
                for b in OTHER[a]:
                    hit = (k != a) & (k != b)
                    if a < b:
                        y[PAIR[a, b], hit] += size * rng.normal(size=(hit.sum(), 3))
                ly[a, k != a] += size * rng.normal(size=((k != a).sum(), 9))
            p, q = C.issue(y, ly)
            rp, rn = C.refuted(y, ly)
            assert (rp.all(axis=0) >= gp[k, n]).all() and (rn.all(axis=0) >= gn[k, n]).all()
            missed, false = (q & d).any(axis=1).mean(), (p & ~d).any(axis=1).mean()
            assert missed < 0.06 and false < 0.06, (missed, false)
            print(f"{chosen:<6} artefact {size:>4}: recordings with a wrong negative certificate {missed:.3f}, positive {false:.3f}; certified {(p & d).sum() / d.sum():.3f} and {(q & ~d).sum() / (~d).sum():.3f}")

    C = Certificate(hc, lc, dc, per="label")
    p, q = C.issue(h, lam)
    rp, rn = C.refuted(h, lam)
    each = [(r & w).sum(axis=1).max(axis=0) / d.sum(axis=0) for r, w in ((rp, ~d), (rn, d))]
    print("per label, hypothesis of the disturbed electrode, largest over electrodes: wrong positive per positive decision", each[0].round(3), "positive decisions certified negative", each[1].round(3))
    assert max(each[0].max(), each[1].max()) < 0.075

    def labels(n, K=18, rho=0.95):
        z = np.sqrt(rho) * rng.normal(size=(n, 1)) + np.sqrt(1 - rho) * rng.normal(size=(n, K))
        return z > 1.3, np.sqrt(rho) * rng.standard_t(3, size=(n, 1)) + np.sqrt(1 - rho) * rng.normal(size=(n, K)) + 1.5 * (z > 1.3)

    for n in (19, 60, 300):
        wrong, turns = np.zeros(2), 4000
        for _ in range(turns):
            (d, t), (e, u) = labels(n), labels(8)
            cp, cn = [critical(needed(q, w), 0.05 * (n + 1) - 1) for q, w in ((t, ~d), (-t, d))]
            wrong += (needed(u, ~e) >= cp).mean(), (needed(-u, e) >= cn).mean()
        wrong /= turns
        print(f"18 dependent labels, {n} calibration recordings, alpha 0.05: recordings with a wrong positive certificate {wrong[0]:.4f}, negative {wrong[1]:.4f}")
        assert (wrong < 0.0535).all() and wrong[0] > 0.03
    print("test passed")


if __name__ == "__main__":
    _test()
