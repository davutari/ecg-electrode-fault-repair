"""All ways to issue a decision for a recording that may be disturbed, calibrated on the same recordings at the same level.

certificate              this work
without evidence term    the same with lambda = 0: the views have to refute every suspect alone
without pair views       the same with the view without S alone in every term: nothing is guaranteed for every waveform
one view per electrode   both removed: a decision is issued if all nine views without one electrode support it
electrode known          only the hypothesis of the electrode that is known to be disturbed is tested
output margin            confidence of the deployed classifier; repaired margin: the same behind detection and repair. Both need artefacts for their calibration: nine kinds are injected into every
                         calibration recording and the largest value over the kinds counts, so that the level holds for each of them.
   , one artefact        calibrated with electrode motion at -6 dB only
   , artefact unseen     the artefact that is read, in all its strengths, is left out of the calibration
quality gate             decision of the deployed classifier, all of them withheld if the fault decoder raises an alarm (5 % alarms on clean recordings)
no protection            decision of the deployed classifier
"""
import numpy as np
from scipy.stats import norm

from artefacts import KINDS
from certificate import HIGH, LOW, Certificate, critical, needed
from reader import logistic

ONE = "em_-6"                                                       # the single artefact of the narrow calibration
VIEW_RULES = ["certificate", "without evidence term", "without pair views", "one view per electrode"]


class Methods:
    def __init__(self, h, lam, d, observed, fixed, d_a, observed_a, fixed_a, alpha=0.05, m=LOW, M=HIGH, chosen="fixed", per="recording", nothing=True, kinds=KINDS):
        """Critical values: h, lam, decisions d and the margins under every injected artefact without and with repair, (kinds, n, L); the same margins of the recordings that fit the scale: d_a,
        observed_a, fixed_a."""
        make = lambda e, pairs: Certificate(h, e, d, alpha, m, M, chosen, per, pairs, nothing or not pairs)
        self.rules = dict(zip(VIEW_RULES, (make(lam, True), make(None, True), make(lam, False), make(None, False))))
        self.C, self.d, self.d_a, self.kinds = self.rules["certificate"], d, d_a, list(kinds)
        self.margins, self.known = {"output margin": (observed, observed_a), "repaired margin": (fixed, fixed_a)}, {}

    def margin(self, name, kinds):
        """Offset, slope and the two critical values of a margin calibrated with the given artefacts."""
        key = name, tuple(kinds)
        if key not in self.known:
            i = [self.kinds.index(k) for k in kinds]
            cal, fit = self.margins[name]
            off, slope = logistic(np.concatenate(fit[i]), np.tile(self.d_a, (len(i), 1)).astype(float))
            v = off + slope * cal[i]
            self.known[key] = off, slope, critical(needed(v, ~self.d[None]).max(axis=0), self.C.allowed), critical(needed(-v, self.d[None]).max(axis=0), self.C.allowed)
        return self.known[key]

    def __call__(self, h, lam, observed, fixed, known=None, alarm=None, artefact=None):
        """Dict method -> (certified positive, certified negative), and the hypotheses that the certificate refutes. known: disturbed electrode, alarm: recordings with an alarm of the fault decoder,
        artefact: name of the injected artefact, for the calibration without it."""
        split = lambda p, n: (p & ~n, n & ~p)
        rp, rn = self.C.refuted(h, lam)
        out = {q: split(rp.all(axis=0), rn.all(axis=0)) if C is self.C else C.issue(h, lam) for q, C in self.rules.items()}
        if known is not None:
            i = np.arange(h.shape[1])
            out["electrode known"] = split(rp[known, i], rn[known, i])
        sets = {"": self.kinds, ", one artefact": [ONE]}
        if artefact in self.kinds:
            sets[", artefact unseen"] = [k for k in self.kinds if k.split("_")[0] != artefact.split("_")[0]]
        for name, x in (("output margin", observed), ("repaired margin", fixed)):
            for label, kinds in sets.items():
                off, slope, cp, cn = self.margin(name, kinds)
                q = off + slope * x
                out[name + label] = split(q >= cp, -q >= cn)
        if alarm is not None:
            out["quality gate"] = (observed > 0) & ~alarm[:, None], (observed <= 0) & ~alarm[:, None]
        out["no protection"] = observed > 0, observed <= 0
        return out, rp, rn


def units(num, den, unit=None):
    """Sums per independent unit: recording, or patient if unit is given."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    num, den = (num if num.ndim == 1 else num.sum(axis=1)), (den if den.ndim == 1 else den.sum(axis=1))
    if unit is None:
        return num, den
    _, g = np.unique(unit, return_inverse=True)
    return np.bincount(g, num), np.bincount(g, den)


def share(num, den, unit=None, z=1.96):
    """Share with two-sided 95 % limits (linearised standard error of a ratio over recordings or patients)."""
    num, den = units(num, den, unit)
    if den.sum() == 0:
        return np.nan, np.nan, np.nan
    q = num.sum() / den.sum()
    se = np.sqrt(((num - q * den) ** 2).sum()) / den.sum()
    return q, max(q - z * se, 0.0), min(q + z * se, 1.0)


def ratio(num, den=None, weight=1.0):
    """Ratio of two weighted sums over recordings and its influence values (linearised); without den the weighted mean."""
    num, den = weight * np.asarray(num, float), weight * (np.ones(len(num)) if den is None else np.asarray(den, float))
    q = num.sum() / den.sum()
    return q, (num - q * den) / den.sum()


def compare(a, b, paired=False, limit=0.0, z=1.645):
    """a, b, a - b, the upper one-sided 95 % limit of the difference and the limit it has to stay below; a and b as returned by ratio, of the same recordings (paired) or of different ones."""
    (x, u), (y, v) = a, b
    se = np.sqrt(((u - v) ** 2).sum()) if paired else np.sqrt((u ** 2).sum() + (v ** 2).sum())
    return x, y, x - y, x - y + z * se, limit


def difference(a, b, paired=True, z=1.96):
    """Difference of two ratios with two-sided 95 % limits and p-value (normal approximation)."""
    (x, u), (y, v) = a, b
    se = np.sqrt(((u - v) ** 2).sum()) if paired else np.sqrt((u ** 2).sum() + (v ** 2).sum())
    return dict(difference=x - y, low=x - y - z * se, up=x - y + z * se, p=2 * norm.sf(abs(x - y) / se) if se > 0 else 1.0)


def holm(p):
    """Adjusted p-values of Holm."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1.0)
    return out


def row(p, n, d, unit=None):
    """Certified shares and errors of one method. certified_*: per decision of that sign; macro_*: mean over the labels; wrong_*: recordings with at least one wrong certificate of the kind; missed, false: wrong
    negative and wrong positive certificates per positive decision; contradicted: wrong ones among the positive certificates; complete: recordings without an open decision; open_*: open decisions per recording."""
    out, one = {}, np.ones((len(d), 1), bool)
    some, still = lambda q: q.any(axis=1, keepdims=True), ~p & ~n
    for name, a, b in (("certified_positive", p & d, d), ("certified_negative", n & ~d, ~d), ("wrong_positive", some(p & ~d), one), ("wrong_negative", some(n & d), one), ("wrong_any", some((p & ~d) | (n & d)), one),
                       ("missed", n & d, d), ("false", p & ~d, d), ("contradicted", p & ~d, p), ("complete", ~some(still), one)):
        out[name], out[name + "_low"], out[name + "_up"] = share(a, b, unit)
    out["open_per_recording"], out["findings"], out["issued_positive"] = still.sum(axis=1).mean(), int(d.sum()), int(p.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, a, b in (("macro_positive", p & d, d), ("macro_negative", n & ~d, ~d)):
            out[name] = np.nanmean(np.where(b.sum(axis=0) > 0, a.sum(axis=0) / b.sum(axis=0), np.nan))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    a, b = rng.random((4000, 3)) < 0.3, rng.random((4000, 3)) < 0.5
    q, lo, up = share(a & b, b)
    assert lo < 0.3 < up and abs(q - 0.3) < 0.03
    r = difference(ratio((a & b).sum(axis=1), b.sum(axis=1)), ratio((~a & b).sum(axis=1), b.sum(axis=1)))
    assert r["low"] < -0.4 < r["up"] and r["p"] < 1e-6
    n, L, K = 400, 4, 3
    x = rng.normal(-1, 2, (3, n, L))                                # clean margins of three groups: scale, critical values, reading
    noise = lambda s: s * rng.normal(size=(K, n, L)) * np.array([1.0, 2.0, 0.5])[:, None, None]
    obs, h = [q[None] + noise(1.0) for q in x], [np.repeat(q[None], 45, axis=0) + 0.5 * rng.normal(size=(45, n, L)) for q in x]
    names = ["em_-6", "ma_-6", "flat"]
    M = Methods(h[1], np.full((9, n, 9), -5.0), x[1] > 0, obs[1], obs[1], x[0] > 0, obs[0], obs[0], kinds=names)
    for i, name in enumerate(names):
        out, _, _ = M(h[2], np.full((9, n, 9), -5.0), obs[2][i], obs[2][i], np.zeros(n, int), np.zeros(n, bool), name)
        w = {m: row(*q, x[2] > 0)["wrong_negative"] for m, q in out.items()}
        assert w["output margin"] < 0.08 and w["certificate"] < 0.08, w
    assert len(out) == 13 and M.margin("output margin", names)[2] >= M.margin("output margin", ["em_-6"])[2] - 1.0
    print("test passed:", ", ".join(out))
