"""All ways to issue a decision for a recording that may be disturbed, calibrated on the same clean recordings at the same level.

certificate              this work
without evidence term    the same with M = m = 0: the views have to refute every suspect alone
one view per electrode   a decision is issued if all nine views without one electrode support it
electrode known          only the hypothesis of the electrode that is known to be disturbed is tested
output margin            confidence of the deployed classifier; repaired margin: the same behind detection and repair. Both are calibrated with an injected artefact
quality gate             decision of the deployed classifier, all of them withheld if the fault decoder raises an alarm (5 % alarms on clean recordings)
no protection            decision of the deployed classifier
"""
import numpy as np

from certificate import Certificate, critical, needed
from reader import logistic


class Methods:
    def __init__(self, h, lam, d, observed, fixed, d_a, observed_a, fixed_a, alpha=0.05, m=2.0, M=2.0, chosen="fixed", per="recording"):
        """Critical values: h, lam, decisions d, margins under the injected artefact without and with repair, all (n, L) or (views, n, L); the same margins of the
        recordings that fit the scale: d_a, observed_a, fixed_a."""
        self.C, self.C0 = Certificate(h, lam, d, alpha, m, M, chosen, per), Certificate(h, None, d, alpha, chosen=chosen, per=per)
        value = lambda t, wrong: critical(needed(t, wrong), self.C.allowed)
        self.one = np.array([value(h[s], ~d) for s in range(9)])[:, None, None], np.array([value(-h[s], d) for s in range(9)])[:, None, None]
        self.margin = {}
        for name, cal, fit in (("output margin", observed, observed_a), ("repaired margin", fixed, fixed_a)):
            off, slope = logistic(fit, d_a.astype(float))
            q = off + slope * cal
            self.margin[name] = off, slope, value(q, ~d), value(-q, d)

    def __call__(self, h, lam, observed, fixed, known=None, alarm=None):
        """Dict method -> (certified positive, certified negative), and the refuted hypotheses. known: disturbed electrode, alarm: recordings with an alarm of the fault decoder."""
        rp, rn = self.C.refuted(h, lam)
        split = lambda p, n: (p & ~n, n & ~p)
        out = {"certificate": split(rp.all(axis=0), rn.all(axis=0)), "without evidence term": self.C0.issue(h, None),
               "one view per electrode": split((h[:9] >= self.one[0]).all(axis=0), (-h[:9] >= self.one[1]).all(axis=0))}
        if known is not None:
            i = np.arange(h.shape[1])
            out["electrode known"] = split(rp[known, i], rn[known, i])
        for (name, (off, slope, cp, cn)), x in zip(self.margin.items(), (observed, fixed)):
            q = off + slope * x
            out[name] = split(q >= cp, -q >= cn)
        if alarm is not None:
            out["quality gate"] = (observed > 0) & ~alarm[:, None], (observed <= 0) & ~alarm[:, None]
        out["no protection"] = observed > 0, observed <= 0
        return out, rp, rn


def share(num, den, unit=None, z=1.645, signed=False):
    """Share of label decisions with one-sided 95 % limits (linearised standard error of a ratio); unit: patient of each recording; signed: difference of two shares, limits not cut at 0 and 1."""
    num, den = num.sum(axis=1).astype(float), den.sum(axis=1).astype(float)
    if unit is not None:
        _, g = np.unique(unit, return_inverse=True)
        num, den = np.bincount(g, num), np.bincount(g, den)
    if den.sum() == 0:
        return np.nan, np.nan, np.nan
    q = num.sum() / den.sum()
    se = np.sqrt(((num - q * den) ** 2).sum()) / den.sum()
    return (q, q - z * se, q + z * se) if signed else (q, max(q - z * se, 0.0), min(q + z * se, 1.0))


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


def row(p, n, d, unit=None):
    """Certified shares and errors of one method. certified_*: per decision of that sign; wrong_*: recordings with at least one wrong certificate of the kind; missed, false: wrong
    negative and wrong positive certificates per positive decision; contradicted: wrong ones among the positive certificates; complete: recordings without an open decision."""
    out, one = {}, np.ones((len(d), 1), bool)
    some = lambda q: q.any(axis=1, keepdims=True)
    for name, a, b in (("certified_positive", p & d, d), ("certified_negative", n & ~d, ~d), ("wrong_positive", some(p & ~d), one), ("wrong_negative", some(n & d), one),
                       ("missed", n & d, d), ("false", p & ~d, d), ("contradicted", p & ~d, p), ("complete", ~some(~p & ~n), one)):
        out[name], out[name + "_low"], out[name + "_up"] = share(a, b, unit)
    return out
