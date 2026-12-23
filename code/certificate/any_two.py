"""At most two disturbed electrodes, not known which: the simplest certificate of the same construction. The suspected sets are the 36 pairs, the statistic of a pair is the log-odds of the reader in the view without both.

H(S,l): all disturbed electrodes belong to the pair S and the decision on the undisturbed recording is negative. A statement is issued if all 36 hypotheses are refuted; one critical value per pair, one count per
calibration recording. If the disturbed electrodes lie in S, the view without S is that of the undisturbed recording, so the proof of Theorem 1 holds word for word: at most alpha of the recordings receive a wrong
statement of a kind, whatever one or two electrodes record. No share is guaranteed for every waveform; that would need the views without three and four electrodes. Nothing is tuned here.
Added on request of the internal review after the second protocol was frozen; post hoc on every closed part.
Usage: any_two.py synthetic|test|held|hospital [<folder of MIMIC-IV-ECG>] [--seeds 0 1 2] [--roles develop ...] [--protocol <file>]      writes results/certificate/any_two_<part>_<arch>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from artefacts import KINDS, UNSEEN
from certificate import critical, evidence, needed
from methods import row
from models import MODELS
from reader import Reader
from recordings import OUT, PTBXL
from study import Fitted, folder, sealed

TWO = ["em_-6", "step_-6", "other_-6", "flat"]


class AnyTwo:
    def __init__(self, h, d, alpha=0.05):
        allowed = alpha * (len(d) + 1) - 1
        self.c = [np.array([critical(needed(sign * q, wrong), allowed) for q in h[9:]]) for sign, wrong in ((1, ~d), (-1, d))]

    def refuted(self, h):
        return [sign * h[9:] >= c[:, None, None] for sign, c in zip((1, -1), self.c)]

    def issue(self, h):
        p, n = (q.all(axis=0) for q in self.refuted(h))
        return p & ~n, n & ~p

    def error(self, h, d):
        """Per pair: share of the recordings whose hypothesis of that pair is refuted although it is true, for any label; the bound of the error for every waveform on these two electrodes."""
        p, n = self.refuted(h)
        return (p & ~d).any(axis=2).mean(axis=1), (n & d).any(axis=2).mean(axis=1)


def line(rule, C, h, lam, d, **info):
    keep = ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "wrong_any", "open_per_recording")
    return [dict(info, rule=name, recordings=len(d), **{c: q[c] for c in keep}) for name, q in (("at most two electrodes", row(*rule.issue(h), d)), ("certificate, at most one", row(*C.issue(h, lam), d)))]


def read(rule, C, load, kinds, two, **info):
    h, lam, d = load("clean")[:3]
    e, rows = rule.error(h, d), line(rule, C, h, lam, d, disturbed="none", condition="clean", **info)
    level = [dict(info, kind=k, error=q.mean(), least=q.min(), largest=q.max()) for k, q in zip(("positive", "negative"), e)]
    for disturbed, names in (("one", kinds), ("two", two)):
        for name in names:
            q = load(name, disturbed)
            if q is not None:
                rows += line(rule, C, *q[:3], disturbed=disturbed, condition=name, **info)
    return rows, level


def synthetic(samples=60, labels=6):
    """Synthetic log-odds with known truth: error of a pair on clean recordings, and wrong statements if two electrodes set every view that they reach to the worst value."""
    from geometry import VIEWS
    rng, error, attacked = np.random.default_rng(1), [], []

    def draw(n):
        x = rng.normal(size=(n, labels)) - 1.0
        return x[None] + 0.8 * rng.normal(size=(len(VIEWS), n, labels)), x > 0

    for _ in range(samples):
        rule, (h, d) = AnyTwo(*draw(400)), draw(600)
        error.append([q.mean() for q in rule.error(h, d)])
        pair = set(rng.choice(9, 2, replace=False).tolist())
        h[[i for i, v in enumerate(VIEWS) if set(v) != pair]] = np.where(d, -50.0, 50.0)
        p, n = rule.issue(h)
        attacked.append([(p & ~d).any(axis=1).mean(), (n & d).any(axis=1).mean()])
    a, b = np.mean(error, axis=0), np.mean(attacked, axis=0)
    print("error of a pair on clean recordings", a.round(4), "wrong statements under the worst values of two electrodes", b.round(4), "level 0.05")
    assert max(a.max(), b.max()) < 0.055


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["synthetic", "test", "held", "hospital"])
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--roles", nargs="*", default=["develop"])
    ap.add_argument("--protocol")
    a = ap.parse_args()
    if a.part == "synthetic":
        return synthetic()
    rows, level = [], []
    if a.part == "held":
        sealed("held", a.protocol)
    if a.part == "hospital":
        from natural import Site, sealed as closed
        for r in a.roles:
            closed(r, a.protocol)
        for s in a.seeds:
            site = Site(a.folder, a.arch, s)
            C = site.methods.C
            clean = np.load(a.folder / f"clean_{site.tag}.npz")
            from natural import part
            crit = part(int(clean["n"]), "critical")
            H, g = clean["H"][:, crit], site.cut(clean["observed"])[crit]
            rule = AnyTwo(site.reader(H), g > 0)
            del H

            def load(name, disturbed="none"):
                if name == "clean":
                    return site.h, site.lam, site.d
                path = a.folder / f"reference-{'two-' if disturbed == 'two' else ''}{name}_{site.tag}.npz"
                if path.exists():
                    z = np.load(path)
                    return site.reader(z["H"]), evidence(z["views"]), site.d
            r, v = read(rule, C, load, KINDS, TWO, site="hospital", seed=s)
            rows, level = rows + r, level + v
            for role in a.roles:                                     # against the decision on the repeat
                z, h, lam, d = site.role(role)[:4]
                rows += line(rule, C, h, lam, d, disturbed="natural", condition=role, site="hospital", seed=s)
    else:
        d = PTBXL()
        for s in a.seeds:
            f = folder(a.arch, s)
            F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
            rule = AnyTwo(F.h, F.d)

            def load(name, disturbed="none"):
                if disturbed == "two":
                    path = f / "arrays" / f"two_{name}.npz"
                    if a.part == "held" or not path.exists():
                        return None
                    z = np.load(path)
                    return F.reader(z["H"]), evidence(z["views"]), F.cut(np.load(f / "arrays" / "test_clean.npz")["margin"]) > 0
                return F.test(f / "arrays", name, a.part)[:3] if (f / "arrays" / f"{a.part}_{name}.npz").exists() else None
            r, v = read(rule, F.methods.C, load, [*KINDS, *UNSEEN], TWO, site="ptbxl", seed=s)
            rows, level = rows + r, level + v
            if a.part == "held":
                from sites import SITES, Local
                for name in SITES:
                    L = Local(name, a.arch, s)
                    r, M = L.ways()["reader of the site"]
                    take = lambda q: (r(L.H[:, q]), L.lam[:, q], L.d[q])
                    cal = take(L.crit)
                    ro, lv = read(AnyTwo(cal[0], cal[2]), M.C, lambda name, disturbed="none": take(L.ref), [], [], site=name, seed=s)
                    rows, level = rows + ro, level + lv
    t, v = pd.DataFrame(rows), pd.DataFrame(level)
    t.to_csv(OUT / f"any_two_{a.part}_{a.arch}.csv", index=False)
    v.to_csv(OUT / f"any_two_{a.part}_{a.arch}_level.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(t.groupby(["site", "disturbed", "condition", "rule"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(v.groupby(["site", "kind"], sort=False).mean(numeric_only=True).drop(columns="seed").round(4).to_string())


if __name__ == "__main__":
    main()
