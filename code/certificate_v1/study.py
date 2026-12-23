"""PTB-XL study: outputs of the views for every part and artefact (long, resumable), then all tables (minutes).

prepare    --arch cnn --seed 0                       fitting recordings, fold 8 and clean fold 9
artefacts  --arch cnn --seed 0 --names em_-6 flat    fold 9 with one artefact on one random electrode per recording
tables     --arch cnn --seed 0                       reader, critical values, tables in results/certificate/<arch>_s<seed>/
Arrays stay in results/certificate/<arch>_s<seed>/arrays and are not part of the release.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from artefacts import KINDS, inject
from certificate import critical, evidence, needed
from geometry import A, ELECTRODES, OTHER, PAIR, VIEWS
from methods import Methods, row, share
from models import System
from reader import Reader
from recordings import OUT, PTBXL, RESULTS

COV = RESULTS / "novelty" / "integrity_cov.npy"                     # covariance of the leads, folds 1 to 7 without quality notes


def save(path, **arrays):
    """Write completely or not at all."""
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def folder(arch, seed):
    f = OUT / f"{arch}_s{seed}"
    (f / "arrays").mkdir(parents=True, exist_ok=True)
    return f


def prepare(arch, seed):
    t0, d, f = time.time(), PTBXL(), folder(arch, seed) / "arrays"
    S = System(arch, seed, np.load(COV))
    if not (f / "fold8.npz").exists():
        x = d.signals("fold8")
        alarm, _ = S.alarm(x)
        S.threshold = float(np.quantile(alarm[d.in_a], 0.95))       # 5 % alarms on clean recordings
        y, k = inject(x, "em_-6", 8, "first")
        save(f / "fold8.npz", H=S.features(x), views=S.decoder_views(x), margin=S.margin(x), injected=S.margin(y), injected_fixed=S.margin(S.repair(y)), threshold=S.threshold, k=k)
        print(f"fold 8: {len(x)} recordings, {time.time() - t0:.0f} s", flush=True)
    if not (f / "test_clean.npz").exists():
        x = d.signals("test")
        S.threshold = float(np.load(f / "fold8.npz")["threshold"])
        m = S.margin(x)
        save(f / "test_clean.npz", H=S.features(x), views=S.decoder_views(x), margin=m, observed=m, fixed=S.margin(S.repair(x)), alarm=S.alarm(x)[1], k=np.full(len(x), -1))
        print(f"clean fold 9: {len(x)} recordings, {time.time() - t0:.0f} s", flush=True)
    if not (f / "fit.npz").exists():
        x = d.signals("fit")
        save(f / "fit.npz", H=S.features(x), margin=S.margin(x))
        print(f"fitting recordings: {len(x)}, {time.time() - t0:.0f} s", flush=True)


def artefacts(arch, seed, names):
    d, f = PTBXL(), folder(arch, seed) / "arrays"
    S = System(arch, seed, np.load(COV))
    S.threshold = float(np.load(f / "fold8.npz")["threshold"])
    x, base = d.signals("test"), np.load(f / "test_clean.npz")
    H, views, margin = base["H"], base["views"], base["margin"]
    for name in names:
        path, t0 = f / f"test_{name}.npz", time.time()
        if path.exists():
            continue
        y, k = inject(x, name, 9)
        rows = [np.flatnonzero(~np.isin(k, v)) for v in VIEWS]
        h = S.features(y, rows, H)
        few = np.arange(0, len(x), 25)                              # the views without the disturbed electrode must not have changed
        own = np.array([[q in v for q in k[few]] for v in VIEWS])
        gap = float(np.abs(S.features(y[few]).astype(np.float32) - h[:, few].astype(np.float32))[own].max())
        assert gap < 0.05, gap
        save(path, H=h, views=S.decoder_views(y), margin=margin, observed=S.margin(y), fixed=S.margin(S.repair(y)), alarm=S.alarm(y)[1], k=k)
        print(f"{name}: {len(x)} recordings, invariance gap {gap:.1e}, {time.time() - t0:.0f} s", flush=True)


def thresholds(margin, labels, frequent):
    """Log-odds threshold with the largest F1 per label; NaN for rare labels."""
    out = np.full(margin.shape[1], np.nan)
    for j in np.flatnonzero(frequent):
        out[j] = max(np.quantile(margin[:, j], np.linspace(0.5, 0.999, 200)), key=lambda t: f1_score(labels[:, j], margin[:, j] > t))
    return out


class Fitted:
    """Thresholds and scale from half A of fold 8, reader from the fitting recordings, critical values from half B."""

    def __init__(self, f, d, alpha=0.05, m=2.0, M=2.0, chosen="fixed", reader=None):
        z = np.load(f / "fold8.npz")
        a, b, lab = d.in_a, ~d.in_a, d.labels[d.parts["fold8"]]
        tau = thresholds(z["margin"][a], lab[a], d.frequent)
        self.use = use = np.isfinite(tau)
        self.threshold = float(z["threshold"])
        self.tau, self.cut = tau, lambda q: q[:, use] - tau[use]
        H, g = z["H"], self.cut(z["margin"])
        if reader is None:
            q = np.load(f / "fit.npz")
            reader = Reader.fit([(q["H"], self.cut(q["margin"]))], H[:, a], g[a])
        self.reader, lam = reader, evidence(z["views"])
        self.h, self.lam, self.d = reader(H[:, b]), lam[:, b], g[b] > 0
        obs, fix = self.cut(z["injected"]), self.cut(z["injected_fixed"])
        self.methods = Methods(self.h, self.lam, self.d, obs[b], fix[b], g[a] > 0, obs[a], fix[a], alpha, m, M, chosen)

    def alarm(self, f, name):
        """Recordings with an alarm of the fault decoder."""
        return 1 - np.load(f / f"test_{name}.npz")["alarm"][:, 0] > self.threshold

    def test(self, f, name):
        z = np.load(f / f"test_{name}.npz")
        return self.reader(z["H"]), evidence(z["views"]), self.cut(z["margin"]) > 0, self.cut(z["observed"]), self.cut(z["fixed"]), z["k"]


def tables(arch, seed, alpha=0.05):
    t0, d, f = time.time(), PTBXL(), folder(arch, seed)
    F = Fitted(f / "arrays", d, alpha)
    F.reader.save(f / "reader.npz")
    np.save(f / "thresholds.npy", F.tau)
    C, names = F.methods.C, np.array(d.classes)[F.use]
    lab = d.labels[d.parts["test"]][:, F.use]
    h0, l0, d0, _, _, _ = F.test(f / "arrays", "clean")
    f1 = np.mean([f1_score(lab[:, j], d0[:, j]) for j in range(len(names))])
    print(f"{arch} seed {seed}: critical values from {len(F.d)} recordings with {int(F.d.sum())} positive decisions, share {F.d.mean():.3f}, alpha {alpha}, at most {int(C.allowed)} recordings at or above a critical value; macro F1 {f1:.3f}; {time.time() - t0:.0f} s")
    gp, gn = C.guaranteed(h0, l0)
    found = sorted((p.stem[5:] for p in (f / "arrays").glob("test_*.npz") if p.stem != "test_clean" and ".part" not in p.name), key=lambda q: (KINDS.index(q) if q in KINDS else 99, q))
    rows, lists, by_electrode, by_label, n = [], [], [], [], np.arange(len(d0))
    for name in ["clean", *found]:
        h, lam, dec, obs, fix, k = F.test(f / "arrays", name)
        res, rp, rn = F.methods(h, lam, obs, fix, None if name == "clean" else k, F.alarm(f / "arrays", name))
        if name != "clean":
            assert (rp.all(axis=0) >= gp[k, n]).all() and (rn.all(axis=0) >= gn[k, n]).all(), "Theorem 2 violated"
        rows += [dict(artefact=name, method=q, **row(p, s, dec), precision_against_diagnosis=(p & lab).sum() / max(p.sum(), 1)) for q, (p, s) in res.items()]
        p, s = res["certificate"]
        still, left = ~p & ~s, np.where(dec, ~rp, ~rn)
        if name != "clean":
            lists.append(dict(artefact=name, open_share=still.mean(), open_per_recording=still.sum(axis=1).mean(), recordings_without_open=(~still.any(axis=1)).mean(),
                              list_length=left.sum(axis=0)[still].mean(), disturbed_in_list=left[k, n][still].mean()))
            by_electrode += [dict(artefact=name, electrode=e, **row(p[k == q], s[k == q], dec[k == q])) for q, e in enumerate(ELECTRODES)]
            by_label += [dict(artefact=name, label=names[j], positive=int(dec[:, j].sum()), **row(p[:, [j]], s[:, [j]], dec[:, [j]])) for j in range(len(names))]
    rp0, rn0 = C.refuted(h0, l0)                                    # the hypothesis of the disturbed electrode is the same on the clean recording and under every artefact
    bound = [dict(electrode=e, guaranteed_positive=(gp[q] & d0).sum() / d0.sum(), guaranteed_negative=(gn[q] & ~d0).sum() / (~d0).sum(),
                  largest_positive=(rp0[q] & d0).sum() / d0.sum(), largest_negative=(rn0[q] & ~d0).sum() / (~d0).sum(),
                  largest_wrong_positive=(rp0[q] & ~d0).any(axis=1).mean(), largest_wrong_negative=(rn0[q] & d0).any(axis=1).mean(),
                  largest_missed=(rn0[q] & d0).sum() / d0.sum(), largest_false=(rp0[q] & ~d0).sum() / d0.sum(),
                  limit_positive=min(((h0[PAIR[s, q]] >= critical(needed(F.h[PAIR[s, q]], ~F.d), C.allowed)) & d0).sum() / d0.sum() for s in OTHER[q]),
                  limit_negative=min(((-h0[PAIR[s, q]] >= critical(needed(-F.h[PAIR[s, q]], F.d), C.allowed)) & ~d0).sum() / (~d0).sum() for s in OTHER[q])) for q, e in enumerate(ELECTRODES)]
    out = {"artefacts": rows, "lists": lists, "electrodes": by_electrode, "labels": by_label, "bound": bound}
    for name, r in out.items():
        pd.DataFrame(r).to_csv(f / f"{name}.csv", index=False)
    t, b = pd.DataFrame(rows), pd.DataFrame(bound)
    pd.set_option("display.width", 230, "display.max_columns", 30)
    for col in ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "missed", "false", "complete"):
        print(f"\n{col}\n" + t.pivot(index="method", columns="artefact", values=col)[["clean", *found]].round(3).to_string())
    print("\nover all artefacts, from the clean recordings: guaranteed and largest shares, largest errors, limit of Theorem 3; mean over electrodes\n" + b.drop(columns="electrode").mean().round(3).to_string())
    print(pd.DataFrame(lists).round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")


def _test():
    """All steps on a few recordings in a temporary folder."""
    import tempfile
    from pathlib import Path
    global OUT, PTBXL
    Small = PTBXL

    class PTBXL_(Small):
        def __init__(self):
            super().__init__()
            pick = np.random.default_rng(0)
            for name, n in (("fit", 500), ("fold8", 400), ("test", 80)):
                q = np.sort(pick.choice(len(self.parts[name]), n, replace=False))
                self.parts[name] = self.parts[name][q]
                if name == "fold8":
                    self.in_a = self.in_a[q]
            self.frequent &= self.labels[self.parts["fold8"][self.in_a]].sum(axis=0) >= 5

    PTBXL = PTBXL_
    with tempfile.TemporaryDirectory() as t:
        OUT = Path(t)
        prepare("cnn", 0)
        artefacts("cnn", 0, ["em_-6", "flat"])
        tables("cnn", 0)
        r = pd.read_csv(OUT / "cnn_s0" / "artefacts.csv").set_index(["artefact", "method"])
        for q in ("em_-6", "flat"):                                 # few recordings: only gross errors are excluded
            assert r.loc[(q, "certificate"), "wrong_negative_low"] < 0.05 and r.loc[(q, "certificate"), "wrong_positive_low"] < 0.05
            assert r.loc[(q, "certificate"), "certified_negative"] > 0.3
        assert r.loc[("clean", "no protection"), "missed"] == 0
    print("test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "artefacts", "tables", "test"])
    ap.add_argument("--arch", choices=["cnn", "resnet"], default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--names", nargs="+", default=KINDS)
    ap.add_argument("--threads", type=int, default=4)
    g = ap.parse_args()
    torch.set_num_threads(g.threads)
    if g.step == "prepare":
        prepare(g.arch, g.seed)
    elif g.step == "artefacts":
        artefacts(g.arch, g.seed, g.names)
    elif g.step == "test":
        _test()
    else:
        tables(g.arch, g.seed)
