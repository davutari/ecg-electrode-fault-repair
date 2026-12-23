"""Margins with critical values from injected artefacts: two ways to calibrate them on several kinds, and what they state against the kinds in their library. The certificate needs none of these kinds.

joint   the frozen comparators of methods.py: for every calibration recording the largest value over the kinds counts, one critical value on these maxima. Bounds the recordings with a wrong statement under at
        least one of the kinds, that is, for a kind chosen with knowledge of the recording
each    the largest of the critical values of the single kinds. Bounds the recordings with a wrong statement under each kind; this is what the tables measure, so it is the calibration to compare with
The libraries: the nine kinds KINDS of the protocols; with the two slow drifts; all fifteen kinds of the study; the nine kinds without the one that is read.
Asked for in the second round of the internal review, after all data had been read; a property of the comparators, nothing is chosen. Fold 9 and the hospital are development data, fold 10 and the five databases a description.

outputs <data> --seed 0        margins of the calibration recordings under the six kinds that the frozen library lacks, one file per kind; data: ptbxl or a site
tables  --seeds 0 1 2          results/certificate/library_<arch>.csv: every data set, seed, margin, calibration, library and kind that is read; with --part one file per process, then the step join
closed  --seeds 0 1 2          results/certificate/library_closed_<arch>.csv: certificate minus every margin, mean over the six closed data sets with the limits of the second protocol
waveforms --seeds 0 1 2        results/certificate/library_waveforms_<arch>.csv: the margins under the optimised waveforms of worst_case.py
curve   --seeds 0 1 2          results/certificate/library_curve_<arch>.csv: k kinds drawn at random from the fifteen, k = 1 to 15, read on fold 9 under all fifteen
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from artefacts import KINDS, UNSEEN, inject
from certificate import critical, needed
from geometry import A
from models import MODELS
from natural import part, system
from reader import logistic
from recordings import OUT, PROCESSED, PTBXL, RESULTS
from second import limits
from sites import HOME, LEADS, SITES, selection
from study import save

ALL, ALPHA = [*KINDS, *UNSEEN], 0.05
DRIFT = [q for q in UNSEEN if q.startswith("wander")]
LIBRARIES = {"nine kinds": KINDS, "nine kinds and the drift": [*KINDS, *DRIFT], "fifteen kinds": ALL}
MARGINS = {"output margin": "observed", "repaired margin": "fixed"}
WAYS = ("joint", "each")
SETS = ["fold 9", "hospital", "fold 10", *SITES]
CLOSED = ["fold 10", *SITES]
VALUES = ["certified_positive", "certified_negative", "wrong_positive", "wrong_negative"]
HOSPITAL = RESULTS.parent / "data" / "raw" / "mimic-iv-ecg-1.0"


def place(data, arch, seed, name):
    return OUT / f"{arch}_s{seed}" / "arrays" / f"fold8-library_{name}.npz" if data == "ptbxl" else HOME / data / "arrays" / f"library-{name}_{arch}_s{seed}.npz"


def outputs(data, arch, seed, names):
    S, x = system(arch, seed), None
    for name in names:
        path, t0 = place(data, arch, seed, name), time.time()
        if path.exists():
            continue
        if x is None:                                               # recordings and random numbers as in study.py and sites.py
            if data == "ptbxl":
                x, fold = PTBXL().signals("fold8"), 8
            else:
                s = selection(data)
                rows, fold = s.row.values[part(len(s), "scale").start:part(len(s), "critical").stop], 100 + SITES[data]
                x = np.asarray(np.load(PROCESSED / f"{data}_X.npy", mmap_mode="r")[rows][:, LEADS], np.float32)
        y, _ = inject(x, name, fold, "first")
        save(path, observed=S.margin(y), fixed=S.margin(S.repair(y)))
        print(f"{data}, {arch} seed {seed}, {name}: {len(x)} recordings, {time.time() - t0:.0f} s", flush=True)


def cuts(v, d, allowed, way):
    """Critical values for positive and negative statements; v (kinds, n, L) scaled margins of the calibration recordings, d (n, L) their decisions."""
    a, b = needed(v, ~d[None]), needed(-v, d[None])
    return (critical(a.max(axis=0), allowed), critical(b.max(axis=0), allowed)) if way == "joint" else (max(critical(q, allowed) for q in a), max(critical(q, allowed) for q in b))


def each_kind(M, name, x):
    """Statements (positive, negative) of a margin of methods.Methods, calibrated so that the level holds under each kind of its library."""
    off, slope = M.margin(name, M.kinds)[:2]
    cp, cn = cuts(off + slope * M.margins[name][0], M.d, M.C.allowed, "each")
    p, n = off + slope * x >= cp, -(off + slope * x) >= cn
    return p & ~n, n & ~p


class Data:
    """Decisions and margins: scale recordings, critical recordings, reading recordings; margins (kinds, n, L). library: kinds with outputs for the calibration; read: kinds with outputs to read, the undisturbed
    recordings at the end."""

    def __init__(self, name, arch, seed):
        model, tag, ptb = OUT / f"{arch}_s{seed}", f"{arch}_s{seed}", name.startswith("fold")
        tau = np.load(model / "thresholds.npy")
        use = np.isfinite(tau)
        cut = lambda q: q[..., use] - tau[use]
        if ptb:
            a, g, w = PTBXL().in_a, cut(np.load(model / "arrays" / "fold8.npz")["margin"]), np.load(model / "arrays" / "fold8_margins.npz")
            fit, crit, more = np.flatnonzero(a), np.flatnonzero(~a), "ptbxl"
            path = lambda k: model / "arrays" / f"{'test' if name == 'fold 9' else 'held'}_{k}.npz"
            clean, rows = np.load(path("clean")), slice(None)
            d = cut(clean["margin"]) > 0
        else:
            if name == "hospital":
                f, more, path = HOSPITAL, None, lambda q: HOSPITAL / f"reference-{q}_{tag}.npz"
                clean = np.load(f / f"clean_{tag}.npz")
                n, g = int(clean["n"]), cut(clean["observed"])
            else:
                f, more, path = HOME / name / "arrays", name, lambda q: HOME / name / "arrays" / f"{q}_{tag}.npz"
                clean = np.load(f / f"clean_{tag}.npz")
                n, g = len(selection(name)), cut(clean["margin"])
            scale, c, ref = [part(n, q) for q in ("scale", "critical", "reference")]
            w, k = np.load(f / f"margins_{tag}.npz"), scale.stop - scale.start
            d, g, rows = g[ref] > 0, g[scale.start:c.stop], ref
            fit, crit = np.arange(k), np.arange(k, len(g))
        assert list(w["kinds"]) == KINDS
        self.fit, self.crit, self.g, self.d = fit, crit, g > 0, d
        extra = [q for q in UNSEEN if more and place(more, arch, seed, q).exists()]
        self.library, self.read = [*KINDS, *extra], [q for q in ALL if path(q).exists()]
        e, z = [np.load(place(more, arch, seed, q)) for q in extra], [np.load(path(q)) for q in self.read]
        self.cal = {m: np.concatenate([cut(w[key]), *[cut(q[key])[None] for q in e]]) for m, key in MARGINS.items()}
        self.x = {m: np.stack([*[cut(q[key]) for q in z], cut(clean[key])[rows]]) for m, key in MARGINS.items()}
        self.read.append("clean")
        self.allowed = ALPHA * (len(crit) + 1) - 1

    def scale(self, margin, kinds, fit=logistic):
        """Offset and slope per label from the scale recordings under the given kinds."""
        x = self.cal[margin][[self.library.index(k) for k in kinds]][:, self.fit]
        return fit(np.concatenate(x), np.tile(self.g[self.fit], (len(kinds), 1)).astype(float))

    def rule(self, margin, kinds, way, scale=None):
        """Function: margins (..., L) -> (positive, negative) statements, calibrated on the given kinds."""
        i, x = [self.library.index(k) for k in kinds], self.cal[margin]
        off, slope = scale or self.scale(margin, kinds)
        cp, cn = cuts(off + slope * x[i][:, self.crit], self.g[self.crit], self.allowed, way)

        def state(q):
            p, n = off + slope * q >= cp, -(off + slope * q) >= cn
            return p & ~n, n & ~p
        return state

    def issue(self, margin, kinds, way, rows=slice(None), scale=None):
        """(positive, negative) statements on the reading recordings under the kinds self.read[rows]."""
        return self.rule(margin, kinds, way, scale)(self.x[margin][rows])

    def values(self, p, n):
        """Per kind: positive and negative decisions stated, recordings with a wrong statement of each sign."""
        d = self.d[None]
        return dict(certified_positive=(p & d).sum(axis=(1, 2)) / d.sum(), certified_negative=(n & ~d).sum(axis=(1, 2)) / (~d).sum(), wrong_positive=(p & ~d).any(axis=2).mean(axis=1), wrong_negative=(n & d).any(axis=2).mean(axis=1))


def frozen(name, arch, seed):
    """Stored tables of the certificate and of the frozen comparators, calibration of the site."""
    f = OUT / f"{arch}_s{seed}"
    if name == "hospital":
        t = pd.read_csv(OUT / "natural" / f"injected_{arch}_s{seed}_site.csv")
    else:
        t = pd.read_csv(f / "artefacts.csv" if name == "fold 9" else f / "held_artefacts.csv" if name == "fold 10" else HOME / name / f"artefacts_{arch}_s{seed}.csv")
    return (t[t.calibration == "reader of the site"] if name in SITES else t).set_index(["method", "artefact"])


def tables(arch, seeds, sets, part=None):
    rows = []
    for s in seeds:
        for name in sets:
            t0, D, old = time.time(), Data(name, arch, s), frozen(name, arch, s)
            line = lambda m, way, lib, v, kinds: [dict(data=name, seed=s, method=m, calibration=way, library=lib, artefact=k, **{c: q[i] for c, q in v.items()}) for i, k in enumerate(kinds)]
            for m in MARGINS:
                for way in WAYS:
                    for lib, kinds in LIBRARIES.items():
                        if set(kinds) <= set(D.library):
                            v = D.values(*D.issue(m, kinds, way))
                            rows += line(m, way, lib, v, D.read)
                            if (lib, way) == ("nine kinds", "joint"):                              # the calibration of the protocols, computed again
                                ref = old.loc[m].loc[D.read]
                                assert all(np.allclose(ref[c].values.astype(float), v[c], atol=1e-9) for c in VALUES), (name, s, m)
                    for i, k in enumerate(D.read[:-1]):
                        left = [q for q in KINDS if q.split("_")[0] != k.split("_")[0]]
                        rows += line(m, way, "nine kinds without the one that is read", D.values(*D.issue(m, left, way, slice(i, i + 1))), [k])
            for m in ("certificate", "one view per electrode"):
                q = old.loc[m].loc[D.read]
                rows += line(m, "clean recordings", "none", {c: q[c].values.astype(float) for c in VALUES}, D.read)
            print(f"{name}, {arch} seed {s}: {time.time() - t0:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    if part is not None:                                            # one process per seed, joined by the step join
        t.to_csv(OUT / f"library_{arch}.part{part}.csv", index=False)
        return
    path = OUT / f"library_{arch}.csv"
    if path.exists():                                               # data sets of an earlier run stay
        old = pd.read_csv(path)
        t = pd.concat([old[~old.data.isin(sets)], t]) if "calibration" in old else t
    t.to_csv(path, index=False)
    show(t[t.data.isin(sets)])


def join(arch):
    parts = sorted(OUT.glob(f"library_{arch}.part*.csv"))
    t = pd.concat([pd.read_csv(q) for q in parts])
    assert t.groupby("seed").size().nunique() == 1 and not t.duplicated(["data", "seed", "method", "calibration", "library", "artefact"]).any()
    t.to_csv(OUT / f"library_{arch}.csv", index=False)
    for q in parts:
        q.unlink()
    show(t)


def show(t):
    """Means over the kinds; largest share of recordings with a wrong statement of one kind, mean over the seeds."""
    t, rows = t[t.artefact != "clean"], []
    for (data, m, way, lib), g in t.groupby(["data", "method", "calibration", "library"], sort=False):
        w, n = g.groupby("artefact")[["wrong_positive", "wrong_negative"]].mean(), g[g.artefact.isin(KINDS)]
        each = g.groupby(["seed", "artefact"])["wrong_positive"].mean().groupby("seed").max()
        rows.append(dict(data=data, method=m, calibration=way, library=lib, nine_positive=n.certified_positive.mean(), nine_negative=n.certified_negative.mean(), all_positive=g.certified_positive.mean(), all_negative=g.certified_negative.mean(),
                         worst_nine=w.wrong_positive[w.index.isin(KINDS)].max(), worst_positive=w.wrong_positive.max(), kind=w.wrong_positive.idxmax(), by_seed=" ".join(f"{q:.3f}" for q in each), worst_negative=w.wrong_negative.max()))
    pd.set_option("display.width", 260, "display.max_columns", 20, "display.max_rows", 300)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def closed(arch, seeds):
    """Certificate minus the margins on the six closed data sets, reader of the site and reader of PTB-XL, and the wrong shares by kind and network."""
    t = pd.read_csv(OUT / f"library_{arch}.csv")
    t = t[t.data.isin(CLOSED) & t.seed.isin(seeds) & (t.artefact != "clean")]
    far = []                                                        # certificate with the reader of PTB-XL and critical values of the site
    for s in seeds:
        for q in CLOSED:
            a = frozen("fold 10", arch, s).reset_index() if q == "fold 10" else pd.read_csv(HOME / q / f"artefacts_{arch}_s{s}.csv").query("calibration == 'reader of PTB-XL'")
            far.append(a[(a.method == "certificate") & a.artefact.isin(ALL)].assign(data=q, seed=s))
    far, rows = pd.concat(far).groupby("data")[VALUES].mean().loc[CLOSED], []
    own = t[t.method == "certificate"].groupby("data")[VALUES].mean().loc[CLOSED]
    for (m, way, lib), g in t[t.method != "certificate"].groupby(["method", "calibration", "library"], sort=False):
        q = g.groupby("data")[VALUES].mean().loc[CLOSED]
        for reader, c in (("reader of the site", own), ("reader of PTB-XL", far)):
            for k in ("certified_positive", "certified_negative"):
                a, lo, up = limits(c[k] - q[k])
                rows.append(dict(against=m, calibration=way, library=lib, reader=reader, quantity=k, certificate=c[k].mean(), other=q[k].mean(), difference=a, lower=lo, upper=up, **(c[k] - q[k]).to_dict()))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"library_closed_{arch}.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 20, "display.max_rows", 300)
    print(d.round(3).to_string(index=False))
    w = t[t.artefact.isin(DRIFT) & t.library.isin(["nine kinds", "none"])]
    print("\nwrong positive statements under the drift, by network, mean of the six data sets\n" + w.groupby(["method", "calibration", "artefact", "seed"]).wrong_positive.mean().unstack("seed").round(3).to_string())
    n = w.groupby(["method", "calibration", "artefact", "seed", "data"]).wrong_positive.mean().gt(ALPHA).groupby(["method", "calibration", "artefact", "seed"]).sum().unstack("seed")
    print("\nnumber of data sets above 0.05\n" + n.to_string())
    print("\nrange over the data sets, mean of the networks\n" + w.groupby(["method", "calibration", "artefact", "data"]).wrong_positive.mean().groupby(["method", "calibration", "artefact"]).agg(["min", "mean", "max"]).round(3).to_string())


def waveforms(arch, seeds):
    """The waveforms of worst_case.py, optimised against the decision or the certificate and not against the margins: right and wrong statements of the margins about the decision in question."""
    rows, d = [], PTBXL()
    for s in seeds:
        D, S, f, x = Data("fold 9", arch, s), system(arch, s), OUT / f"{arch}_s{s}", d.signals("test")
        use = np.isfinite(np.load(f / "thresholds.npy"))
        cut = lambda q: q[..., use] - np.load(f / "thresholds.npy")[use]
        for aim in ("remove", "create", "block"):
            z, old = np.load(f / "arrays" / f"worst_{aim}.npz"), pd.read_csv(f / f"worst_{aim}.csv").set_index("method")
            y, i = (x[z["rec"]] + A.astype(np.float32)[:, z["k"]].T[:, :, None] * z["e"][:, None, :]).astype(np.float32), np.arange(len(z["rec"]))
            q = {"output margin": cut(S.margin(y)), "repaired margin": cut(S.margin(S.repair(y)))}
            for m in MARGINS:
                for way in WAYS:
                    for lib, kinds in LIBRARIES.items():
                        p, n = D.rule(m, kinds, way)(q[m])
                        right, wrong = [v[i, z["lab"]].mean() for v in ((n, p) if aim == "create" else (p, n))]
                        rows.append(dict(aim=aim, seed=s, method=m, calibration=way, library=lib, decisions=len(i), right=right, wrong=wrong))
                        if (lib, way) == ("nine kinds", "joint"):
                            assert abs(old.certified_right[m] - right) < 1e-9 and abs(old.certified_wrong[m] - wrong) < 1e-9, (s, aim, m)
            print(f"seed {s}, {aim}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"library_waveforms_{arch}.csv", index=False)
    print(t.groupby(["aim", "method", "calibration", "library"], sort=False)[["right", "wrong"]].agg(["mean", "min", "max"]).round(3).to_string())


def early(x, d, prior=1.0, still=1e-10):
    """reader.logistic with the same Newton steps, ended as soon as no coefficient moves any more; curve() compares the statements with those of the full number of steps."""
    a, b = np.full(x.shape[1], -2.0), np.ones(x.shape[1])
    for _ in range(40):
        q = 1 / (1 + np.exp(-np.clip(a + b * x, -30, 30)))
        w, r = q * (1 - q) + 1e-9, d - q
        ga, gb = r.sum(axis=0), (r * x).sum(axis=0) - prior * (b - 1)
        haa, hab, hbb = w.sum(axis=0), (w * x).sum(axis=0), (w * x * x).sum(axis=0) + prior
        det = haa * hbb - hab ** 2
        da, db = np.clip((hbb * ga - hab * gb) / det, -2, 2), np.clip((haa * gb - hab * ga) / det, -1, 1)
        a, b = a + da, b + db
        if max(np.abs(da).max(), np.abs(db).max()) < still:
            break
    return a, b


def curve(arch, seeds, draws):
    """Libraries that grow one kind at a time in random orders of the fifteen kinds, read on fold 9 under all fifteen. A file per network; the union is written as soon as all three are there."""
    for s in seeds:
        rows, t0, D = [], time.time(), Data("fold 9", arch, s)
        every = slice(0, len(ALL))
        for turn in range(draws):
            order = [ALL[i] for i in np.random.default_rng([7, turn]).permutation(len(ALL))]
            for k in range(1, len(ALL) + 1) if turn else (len(ALL), *range(1, len(ALL))):
                kinds = order[:k]
                if k == len(ALL) and turn:                      # the full library is the same in every order
                    continue
                for m in MARGINS:
                    scale, full = D.scale(m, kinds, early), None if turn else D.scale(m, kinds)
                    for way in WAYS:
                        q = D.issue(m, kinds, way, every, scale)
                        assert turn or all((a == b).all() for a, b in zip(q, D.issue(m, kinds, way, every, full)))
                        v = D.values(*q)
                        rows.append(dict(seed=s, kinds=k, turn=turn, method=m, calibration=way, drift=len(set(kinds) & set(DRIFT)), certified_positive=v["certified_positive"].mean(), certified_negative=v["certified_negative"].mean(), worst_positive=v["wrong_positive"].max(),
                                         worst_negative=v["wrong_negative"].max()))
        pd.DataFrame(rows).to_csv(OUT / f"{arch}_s{s}" / "library_curve.csv", index=False)
        print(f"seed {s}: {time.time() - t0:.0f} s", flush=True)
    parts = [OUT / f"{arch}_s{s}" / "library_curve.csv" for s in (0, 1, 2)]
    if all(q.exists() for q in parts):
        t = pd.concat([pd.read_csv(q) for q in parts])
        t.to_csv(OUT / f"library_curve_{arch}.csv", index=False)
        print(t.groupby(["method", "calibration", "kinds"])[["certified_positive", "certified_negative", "worst_positive", "worst_negative"]].mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["outputs", "tables", "join", "closed", "waveforms", "curve"])
    ap.add_argument("data", nargs="?", choices=["ptbxl", *SITES])
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--names", nargs="+", default=[*DRIFT, *[q for q in UNSEEN if q not in DRIFT]])
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--part", type=int, help="tables: write a part, to be joined")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.step == "outputs":
        outputs(a.data, a.arch, a.seed, a.names)
    elif a.step == "tables":
        tables(a.arch, a.seeds, [q.replace("_", " ") if q.startswith("fold") else q for q in a.sets], a.part)
    elif a.step == "join":
        join(a.arch)
    elif a.step == "closed":
        closed(a.arch, a.seeds)
    elif a.step == "waveforms":
        waveforms(a.arch, a.seeds)
    else:
        curve(a.arch, a.seeds, a.draws)
