"""Five further databases from other hospitals: is the level kept after calibration with clean ECGs of the site, what happens without it, and how many ECGs does it take?

One recording per patient, drawn once with a fixed seed; the parts have the shares of natural.PARTS. Target: the decision of the unchanged classifier on the recording as it is stored, with the thresholds of PTB-XL.
No diagnosis is used. Artefacts are added to the reference part, for the calibration of the comparators to the scale and critical parts (first halves of the noise records).

outputs  <site> --seed 0 --protocol <file>     recordings, views, margins under every artefact (long, resumable)
tables   <site> --seed 0                       all tables of a site
test                                           both steps on 400 recordings of cpsc_2018_extra, a database that is not among the five, in a temporary folder
Arrays stay in results/certificate/sites/<site>/arrays and are not part of the release; the list of recordings is.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from artefacts import KINDS, UNSEEN
from certificate import Certificate, critical, evidence, needed
from methods import Methods, row, share
from models import MODELS
from natural import PARTS, part, system
from reader import Reader
from recordings import OUT, PROCESSED, PTBXL
from study import Fitted, against, as_it_is, bound, disturbed, margins, save, sealed

SITES = {"georgia": 41, "chapman_shaoxing": 42, "ningbo": 43, "cpsc_2018": 44, "sph": 45}       # number of the random generator
SIZE = 3600
HOME = OUT / "sites"
LEADS = [0, 1, 6, 7, 8, 9, 10, 11]


def selection(site):
    """Recordings of a site in random order: complete, no lead without a signal, no copy of another recording, one per patient."""
    path = HOME / site / "recordings.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"record": str})
    meta, out = pd.read_parquet(PROCESSED / f"{site}_meta.parquet"), pd.read_csv(PROCESSED / "excluded.csv")
    copies = set(out.record[out.source == site].astype(str))
    rows = np.flatnonzero(~meta.record.astype(str).isin(copies).values & ~meta.fingerprint.duplicated().values)
    rng, X, keep, seen = np.random.default_rng(SITES[site]), np.load(PROCESSED / f"{site}_X.npy", mmap_mode="r"), [], set()
    for i in rng.permutation(rows):
        x, who = np.asarray(X[i][LEADS], np.float32), meta.patient.iloc[i]
        if who not in seen and np.isfinite(x).all() and x.std(axis=1).min() > 0.01:
            keep.append(i), seen.add(who)
        if len(keep) == SIZE:
            break
    t = pd.DataFrame(dict(row=keep, record=meta.record.astype(str).values[keep], patient=meta.patient.values[keep], age=meta.age.values[keep], sex=meta.sex.values[keep]))
    t["part"] = np.concatenate([np.repeat(q, part(len(t), q).stop - part(len(t), q).start) for q in PARTS])
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(path, index=False)
    return t


def outputs(site, arch, seed, names):
    t0, s, f = time.time(), selection(site), HOME / site / "arrays"
    f.mkdir(exist_ok=True)
    x, tag, S = np.asarray(np.load(PROCESSED / f"{site}_X.npy", mmap_mode="r")[s.row.values][:, LEADS], np.float32), f"{arch}_s{seed}", system(arch, seed)
    a, scale, crit, ref = [part(len(s), q) for q in PARTS]
    if not (f / f"clean_{tag}.npz").exists():
        save(f / f"clean_{tag}.npz", **as_it_is(S, x))
        print(f"{site}, {tag}: {len(x)} recordings, {time.time() - t0:.0f} s", flush=True)
    if not (f / f"margins_{tag}.npz").exists():
        save(f / f"margins_{tag}.npz", **margins(S, x[scale.start : crit.stop], 100 + SITES[site]))
    z = np.load(f / f"clean_{tag}.npz")
    base, m = z["H"][:, ref], z["margin"][ref]
    for name in names:
        path, t0 = f / f"{name}_{tag}.npz", time.time()
        if not path.exists():
            save(path, **disturbed(S, x[ref], name, SITES[site], base, m)[0])
            print(f"{site}, {tag}, {name}: {time.time() - t0:.0f} s", flush=True)


class Local:
    """A site: outputs of its recordings and three ways to calibrate."""

    def __init__(self, site, arch="cnn", seed=0, alpha=0.05):
        self.f, self.tag, model = HOME / site / "arrays", f"{arch}_s{seed}", OUT / f"{arch}_s{seed}"
        tau = np.load(model / "thresholds.npy")
        use = np.isfinite(tau)
        self.cut, z, w = lambda q: q[..., use] - tau[use], np.load(self.f / f"clean_{self.tag}.npz"), np.load(self.f / f"margins_{self.tag}.npz")
        assert list(w["kinds"]) == KINDS
        self.H, g, self.lam = z["H"], self.cut(z["margin"]), evidence(z["views"])
        self.d, self.fixed, self.g = g > 0, self.cut(z["fixed"]), g
        self.a, self.scale, self.crit, self.ref = [part(len(g), q) for q in PARTS]
        away = Reader.load(model / "reader.npz")                    # reader of PTB-XL
        self.readers = {"reader of the site": Reader.fit([(self.H[:, self.a], g[self.a])], self.H[:, self.scale], g[self.scale]), "reader of PTB-XL": away.scaled(self.H[:, self.scale], g[self.scale])}
        self.far, self.away = Fitted(model / "arrays", PTBXL(), alpha, reader=away), away
        obs, fix, k = self.cut(w["observed"]), self.cut(w["fixed"]), self.scale.stop - self.scale.start
        make = lambda r: Methods(r(self.H[:, self.crit]), self.lam[:, self.crit], self.d[self.crit], obs[:, k:], fix[:, k:], self.d[self.scale], obs[:, :k], fix[:, :k], alpha)
        self.methods = {q: make(r) for q, r in self.readers.items()}
        self.alarm = float(np.quantile(1 - z["alarm"][self.scale.start : self.crit.stop, 0], 0.95))
        self.seen = 1 - z["alarm"][self.ref, 0] > self.alarm

    def ways(self):
        """Calibration -> (reader, methods)."""
        return {q: (r, self.methods[q]) for q, r in self.readers.items()} | {"everything from PTB-XL": (self.away, self.far.methods)}


def sizes(L, r, numbers=(50, 100, 200, 400, 800), draws=200, alpha=0.05):
    """Critical values from n ECGs of the site drawn at random, reading on the others: error of the disturbed electrode, any artefact, and guaranteed share. The reader is fixed."""
    i = np.r_[L.crit, L.ref]
    h, lam, d, rows = r(L.H[:, i]), L.lam[:, i], L.d[i], []
    base = Certificate(h, lam, d, alpha)
    t = base.statistics(h, lam)
    worst = [needed(t[0], ~d), needed(t[1], d)]                     # (9, N)
    for n in numbers:
        out, more = [], []
        for turn in range(draws):
            order = np.random.default_rng([n, turn]).permutation(len(d))
            c, e = order[:n], order[n:]
            cuts = [np.array([critical(q, alpha * (n + 1) - 1) for q in w[:, c]]) for w in worst]
            out.append([(w[:, e] >= cut[:, None]).mean() for w, cut in zip(worst, cuts)])
            if turn < 20:
                base.c_positive, base.c_negative = [np.tile(cut[:, None], (1, d.shape[1])) for cut in cuts]
                gp, gn = base.guaranteed(h[:, e], lam[:, e])
                more.append([(gp & d[e]).sum() / (9 * d[e].sum()), (gn & ~d[e]).sum() / (9 * (~d[e]).sum())])
        q, g = np.array(out), np.array(more)
        rows.append(dict(recordings=n, wrong_positive=q[:, 0].mean(), wrong_positive_p95=np.quantile(q[:, 0], 0.95), wrong_negative=q[:, 1].mean(), wrong_negative_p95=np.quantile(q[:, 1], 0.95),
                         guaranteed_positive=g[:, 0].mean(), guaranteed_positive_sd=g[:, 0].std(), guaranteed_negative=g[:, 1].mean(), guaranteed_negative_sd=g[:, 1].std()))
    return pd.DataFrame(rows)


def tables(site, arch, seed):
    t0, L = time.time(), Local(site, arch, seed)
    ref, d, n = L.ref, L.d[L.ref], np.arange(L.ref.stop - L.ref.start)
    level, rows, grow, res = [], [], [], {}
    for way, (r, M) in L.ways().items():
        h, lam = r(L.H[:, ref]), L.lam[:, ref]
        level += [bound(M.rules[q], h, lam, d).assign(calibration=way, rule=q) for q in ("certificate", "one view per electrode")]
        if way != "everything from PTB-XL":
            grow.append(sizes(L, r).assign(calibration=way))
        guard = M.C.guaranteed(h, lam)
        for name in ["clean", *KINDS, *UNSEEN]:
            path = L.f / f"{name}_{L.tag}.npz"
            if name != "clean" and not path.exists():
                continue
            if name == "clean":
                out = M(h, lam, L.g[ref], L.fixed[ref], alarm=L.seen)[0]
            else:
                z = np.load(path)
                out = M(r(z["H"]), evidence(z["views"]), L.cut(z["observed"]), L.cut(z["fixed"]), z["k"], 1 - z["alarm"][:, 0] > L.alarm, name)[0]
                assert (out["certificate"][0] >= guard[0][z["k"], n]).all() and (out["certificate"][1] >= guard[1][z["k"], n]).all(), "Theorem 2 violated"
            rows += [dict(calibration=way, artefact=name, method=q, **row(p, s, d)) for q, (p, s) in out.items()]
            if way == "reader of the site":
                res[name] = out
    found = [q for q in KINDS if q in res]
    paired = pd.concat([against({q: res[q] for q in v}, {q: d for q in v}).assign(recordings=e) for e, v in (("clean", ["clean"]), ("artefacts of the calibration", found), ("artefacts never seen", [q for q in UNSEEN if q in res])) if v])
    f, out = HOME / site, dict(level=pd.concat(level), artefacts=pd.DataFrame(rows), sizes=pd.concat(grow), paired=paired)
    for q, t in out.items():
        t.assign(site=site, seed=seed).to_csv(f / f"{q}_{L.tag}.csv", index=False)
    pd.set_option("display.width", 240, "display.max_columns", 40)
    b = out["level"]
    print(f"{site}, {L.tag}: {len(d)} reference ECGs, {int(d.sum())} positive decisions; {time.time() - t0:.0f} s\n" + b[b.electrode == "all"][["calibration", "rule", "guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_positive_low", "wrong_positive_up", "wrong_negative", "wrong_negative_low", "wrong_negative_up"]].round(3).to_string(index=False))
    t = out["artefacts"]
    for col in ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative"):
        w = t[t.calibration == "reader of the site"]
        print(f"\n{col}\n" + w.pivot(index="method", columns="artefact", values=col).loc[list(dict.fromkeys(w.method)), ["clean", *found, *[q for q in UNSEEN if q in res]]].round(3).to_string())
    print(out["sizes"].round(3).to_string(index=False))


def _test():
    import tempfile
    from pathlib import Path
    global HOME, SIZE
    with tempfile.TemporaryDirectory() as t:
        HOME, SIZE, SITES["cpsc_2018_extra"] = Path(t), 400, 40
        outputs("cpsc_2018_extra", "cnn", 0, ["em_-6", "wander_-6"])
        tables("cpsc_2018_extra", "cnn", 0)
        s = pd.read_csv(HOME / "cpsc_2018_extra" / "recordings.csv")
        assert len(s) == SIZE and s.record.is_unique and s.patient.is_unique
        b = pd.read_csv(HOME / "cpsc_2018_extra" / "level_cnn_s0.csv")
        b = b[(b.electrode == "all") & (b.rule == "certificate") & (b.calibration != "everything from PTB-XL")]
        assert (b[["wrong_positive_low", "wrong_negative_low"]] < 0.05).all().all(), b
    print("test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["outputs", "tables", "test"])
    ap.add_argument("site", choices=list(SITES), nargs="?")
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--names", nargs="+", default=[*KINDS, *UNSEEN])
    ap.add_argument("--protocol")
    ap.add_argument("--threads", type=int, default=6)
    g = ap.parse_args()
    torch.set_num_threads(g.threads)
    if g.step == "outputs":
        sealed("held", g.protocol)
        outputs(g.site, g.arch, g.seed, g.names)
    elif g.step == "test":
        _test()
    else:
        tables(g.site, g.arch, g.seed)
