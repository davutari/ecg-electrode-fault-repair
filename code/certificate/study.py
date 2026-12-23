"""PTB-XL study: outputs of the views for every part and artefact (long, resumable), then all tables (minutes).

prepare    --arch cnn --seed 0                       fitting recordings, fold 8 with the margins under every artefact, clean fold 9
artefacts  --arch cnn --seed 0 --names em_-6 flat    fold 9 with one artefact on one random electrode per recording
noted      --arch cnn --seed 0                       recordings with a quality note, real disturbances
tables     --arch cnn --seed 0                       reader, critical values, tables in results/certificate/<arch>_s<seed>/
--part held reads fold 10 in place of fold 9 and asks for --protocol <file> with the frozen protocol.
Arrays stay in results/certificate/<arch>_s<seed>/arrays and are not part of the release.
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from artefacts import KINDS, UNSEEN, inject
from certificate import evidence
from geometry import ELECTRODES, VIEWS
from methods import Methods, difference, holm, ratio, row, share
from models import MODELS, System
from reader import Reader
from recordings import OUT, PTBXL, RESULTS

COV = RESULTS / "novelty" / "integrity_cov.npy"                     # covariance of the leads, all recordings of folds 1 to 7
RIVALS = ["without evidence term", "without pair views", "one view per electrode", "output margin", "repaired margin"]
FOLD = {"test": 9, "held": 10}


def sealed(part, protocol):
    if part == "held":
        assert protocol, "fold 10 is closed until the protocol is frozen: --protocol <file>"
        print("protocol SHA-256", hashlib.sha256(Path(protocol).read_bytes()).hexdigest(), flush=True)


def save(path, **arrays):
    """Write completely or not at all."""
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def folder(arch, seed):
    f = OUT / f"{arch}_s{seed}"
    (f / "arrays").mkdir(parents=True, exist_ok=True)
    return f


def margins(S, x, fold):
    """Margins of the classifier under every artefact, without and with repair, (kinds, n, 21): calibration of the comparators."""
    out = [], []
    for name in KINDS:
        y, _ = inject(x, name, fold, "first")
        out[0].append(S.margin(y)), out[1].append(S.margin(S.repair(y)))
    return dict(observed=np.stack(out[0]), fixed=np.stack(out[1]), kinds=np.array(KINDS))


def as_it_is(S, x):
    """All outputs for recordings without an injected artefact."""
    m = S.margin(x)
    return dict(H=S.features(x), views=S.decoder_views(x), margin=m, observed=m, fixed=S.margin(S.repair(x)), alarm=S.alarm(x)[1], k=np.full(len(x), -1))


def prepare(arch, seed):
    t0, d, f = time.time(), PTBXL(), folder(arch, seed) / "arrays"
    S = System(arch, seed, np.load(COV))
    if not (f / "fold8.npz").exists():
        x = d.signals("fold8")
        alarm, _ = S.alarm(x)
        S.threshold = float(np.quantile(alarm[d.in_a], 0.95))       # 5 % alarms on clean recordings
        save(f / "fold8.npz", H=S.features(x), views=S.decoder_views(x), margin=S.margin(x), threshold=S.threshold)
        print(f"fold 8: {len(x)} recordings, {time.time() - t0:.0f} s", flush=True)
    S.threshold = float(np.load(f / "fold8.npz")["threshold"])
    if not (f / "fold8_margins.npz").exists():
        save(f / "fold8_margins.npz", **margins(S, d.signals("fold8"), 8))
        print(f"fold 8, margins under {len(KINDS)} artefacts, {time.time() - t0:.0f} s", flush=True)
    if not (f / "test_clean.npz").exists():
        x = d.signals("test")
        save(f / "test_clean.npz", **as_it_is(S, x))
        print(f"clean fold 9: {len(x)} recordings, {time.time() - t0:.0f} s", flush=True)
    if not (f / "fit.npz").exists():
        x = d.signals("fit")
        save(f / "fit.npz", H=S.features(x), margin=S.margin(x))
        print(f"fitting recordings: {len(x)}, {time.time() - t0:.0f} s", flush=True)


def disturbed(S, x, name, fold, base, margin):
    """All outputs for recordings with one artefact. The views without the disturbed electrode are taken from the clean recording, base; on every 25th recording they are computed and compared."""
    y, k = inject(x, name, fold)
    h = S.features(y, [np.flatnonzero(~np.isin(k, v)) for v in VIEWS], base)
    few = np.arange(0, len(x), 25)
    own = np.array([[q in v for q in k[few]] for v in VIEWS])
    gap = float(np.abs(S.features(y[few]).astype(np.float32) - h[:, few].astype(np.float32))[own].max())
    assert gap < 0.05, gap
    return dict(H=h, views=S.decoder_views(y), margin=margin, observed=S.margin(y), fixed=S.margin(S.repair(y)), alarm=S.alarm(y)[1], k=k), gap


def loaded(arch, seed, f):
    S = System(arch, seed, np.load(COV))
    S.threshold = float(np.load(f / "fold8.npz")["threshold"])
    return S


def artefacts(arch, seed, names, part="test"):
    t0, d, f = time.time(), PTBXL(), folder(arch, seed) / "arrays"
    S, x = loaded(arch, seed, f), d.signals(part)
    if not (f / f"{part}_clean.npz").exists():
        save(f / f"{part}_clean.npz", **as_it_is(S, x))
        print(f"clean recordings of the part {part}: {len(x)}, {time.time() - t0:.0f} s", flush=True)
    base = np.load(f / f"{part}_clean.npz")
    H, margin = base["H"], base["margin"]
    for name in names:
        path, t0 = f / f"{part}_{name}.npz", time.time()
        if not path.exists():
            out, gap = disturbed(S, x, name, FOLD[part], H, margin)
            save(path, **out)
            print(f"{name}: {len(x)} recordings, invariance gap {gap:.1e}, {time.time() - t0:.0f} s", flush=True)


def noted(arch, seed, part="test"):
    """Recordings that carry a quality note of the cardiologists."""
    t0, d, f = time.time(), PTBXL(), folder(arch, seed) / "arrays"
    if not (f / f"{part}_noted.npz").exists():
        x = d.signals(f"noted_{part}")
        save(f / f"{part}_noted.npz", **as_it_is(loaded(arch, seed, f), x))
        print(f"recordings with a quality note, part {part}: {len(x)}, {time.time() - t0:.0f} s", flush=True)


def best_f1(m, y):
    """Threshold on m with the largest F1 of m > threshold against y, exact: halfway between two neighbouring values, all recordings may be positive.
    Version 1 searched the upper half of the values only, which no label present in most recordings can do with (sinus rhythm: half of them missed)."""
    i = np.argsort(-m, kind="stable")
    s, hit = m[i], np.cumsum(np.asarray(y, bool)[i])
    f = 2 * hit / (np.arange(1, len(s) + 1) + hit[-1])
    f[:-1][s[:-1] == s[1:]] = -1                                    # no threshold between equal values
    k = int(np.argmax(f))
    return (s[k] + s[k + 1]) / 2 if k + 1 < len(s) else s[-1] - 1


def thresholds(margin, labels, frequent):
    """Log-odds threshold with the largest F1 per label; NaN for rare labels."""
    out = np.full(margin.shape[1], np.nan)
    for j in np.flatnonzero(frequent):
        out[j] = best_f1(margin[:, j], labels[:, j])
    return out


class Fitted:
    """Thresholds and scale from half A of fold 8, reader from the fitting recordings, critical values from half B.
    target: what is certified, the "decision" of the classifier or the "diagnosis"; the second needs diagnoses of the calibration recordings, and the level then covers the errors of the classifier as well."""

    def __init__(self, f, d, alpha=0.05, reader=None, target="decision", **kw):
        z, w = np.load(f / "fold8.npz"), np.load(f / "fold8_margins.npz")
        a, b, lab = d.in_a, ~d.in_a, d.labels[d.parts["fold8"]]
        tau = thresholds(z["margin"][a], lab[a], d.frequent)
        self.use = use = np.isfinite(tau)
        self.threshold = float(z["threshold"])
        self.tau, self.cut = tau, lambda q: q[..., use] - tau[use]
        H, g = z["H"], self.cut(z["margin"])
        self.diagnoses = {p: d.labels[d.parts[p]][:, use] for p in ("test", "held", "noted_test", "noted_held")} if target == "diagnosis" else None
        truth = g > 0 if target == "decision" else lab[:, use]
        if reader is None:
            q = np.load(f / "fit.npz")
            reader = Reader.fit([(q["H"], self.cut(q["margin"]))], H[:, a], g[a])
        self.reader, lam = reader if target == "decision" else reader.scaled(H[:, a], g[a], truth[a]), evidence(z["views"])
        self.h, self.lam, self.d = self.reader(H[:, b]), lam[:, b], truth[b]
        obs, fix = self.cut(w["observed"]), self.cut(w["fixed"])
        assert list(w["kinds"]) == KINDS
        self.methods = Methods(self.h, self.lam, self.d, obs[:, b], fix[:, b], truth[a], obs[:, a], fix[:, a], alpha, **kw)

    def alarm(self, f, name, part="test"):
        """Recordings with an alarm of the fault decoder."""
        return 1 - np.load(f / f"{part}_{name}.npz")["alarm"][:, 0] > self.threshold

    def test(self, f, name, part="test"):
        """h, lambda, what is to be certified, margins without and with repair, disturbed electrode."""
        z = np.load(f / f"{part}_{name}.npz")
        truth = self.cut(z["margin"]) > 0 if self.diagnoses is None else self.diagnoses[f"noted_{part}" if name == "noted" else part]
        return self.reader(z["H"]), evidence(z["views"]), truth, self.cut(z["observed"]), self.cut(z["fixed"]), z["k"]


def suspects(p, n, rp, rn, d, k, prob):
    """Open findings: electrodes that could not be excluded, share of the lists with the disturbed one, chance for lists of the same length, and the same number of first guesses of the fault decoder."""
    still, left, i = ~p & ~n, np.where(d, ~rp, ~rn), np.arange(len(d))
    length = left.sum(axis=0)
    rank = (prob[:, 1:10] > prob[i, 1 + k][:, None]).sum(axis=1)[:, None]                          # electrodes that the decoder puts before the disturbed one
    return dict(open_per_recording=still.sum(axis=1).mean(), complete=(~still.any(axis=1)).mean(), list_length=length[still].mean(), disturbed_in_list=left[k, i][still].mean(), chance=length[still].mean() / 9,
                in_first_guesses=(rank < length)[still].mean())


def bound(C, h, lam, d, unit=None):
    """Over all artefacts, from clean recordings alone: guaranteed and largest certified shares, and the errors of the hypothesis of the disturbed electrode, which sees the same on the clean recording and
    under every artefact. One row per electrode and one for an electrode drawn at random."""
    (rp, rn), (gp, gn), one = C.refuted(h, lam), C.guaranteed(h, lam), np.ones(len(d))
    rows = []
    for e, pick in [*((q, [i]) for i, q in enumerate(ELECTRODES)), ("all", range(9))]:
        r, mean = dict(electrode=e), lambda q: np.mean([q[i] for i in pick], axis=0)
        for name, num, den in (("guaranteed_positive", mean(gp & d).sum(axis=1), d.sum(axis=1)), ("guaranteed_negative", mean(gn & ~d).sum(axis=1), (~d).sum(axis=1)),
                               ("largest_positive", mean(rp & d).sum(axis=1), d.sum(axis=1)), ("largest_negative", mean(rn & ~d).sum(axis=1), (~d).sum(axis=1)),
                               ("wrong_positive", mean((rp & ~d).any(axis=2)), one), ("wrong_negative", mean((rn & d).any(axis=2)), one), ("wrong_any", mean(((rp & ~d) | (rn & d)).any(axis=2)), one),
                               ("missed", mean(rn & d).sum(axis=1), d.sum(axis=1)), ("false", mean(rp & ~d).sum(axis=1), d.sum(axis=1))):
            r[name], r[name + "_low"], r[name + "_up"] = share(num, den, unit)
        rows.append(r)
    return pd.DataFrame(rows)


def against(res, d, unit=None, rivals=RIVALS):
    """Certificate minus every other method on the same recordings, all conditions together: certified shares and recordings with a wrong certificate; paired limits over recordings, p-values after Holm.
    res: condition -> method -> (p, n), d: condition -> decisions."""
    unit = {q: np.arange(len(v)) for q, v in d.items()} if unit is None else unit
    who = np.unique(np.concatenate(list(unit.values())), return_inverse=True)[1]
    pool = lambda f: np.bincount(who, np.concatenate([f(q) for q in d]))
    rows = []
    for name, num, den in (("certified_positive", lambda q, m: (res[q][m][0] & d[q]).sum(axis=1), lambda q: d[q].sum(axis=1)), ("certified_negative", lambda q, m: (res[q][m][1] & ~d[q]).sum(axis=1), lambda q: (~d[q]).sum(axis=1)),
                           ("wrong_positive", lambda q, m: (res[q][m][0] & ~d[q]).any(axis=1), lambda q: np.ones(len(d[q]))), ("wrong_negative", lambda q, m: (res[q][m][1] & d[q]).any(axis=1), lambda q: np.ones(len(d[q])))):
        side = {m: ratio(pool(lambda q: num(q, m).astype(float)), pool(den)) for m in ["certificate", *rivals]}
        rows += [dict(quantity=name, against=m, certificate=side["certificate"][0], other=side[m][0], **difference(side["certificate"], side[m])) for m in rivals]
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def tables(arch, seed, alpha=0.05, part="test"):
    t0, d, f, pre = time.time(), PTBXL(), folder(arch, seed), "" if part == "test" else part + "_"
    F = Fitted(f / "arrays", d, alpha, Reader.load(f / "reader.npz") if part != "test" else None)
    if part == "test":
        F.reader.save(f / "reader.npz")
        np.save(f / "thresholds.npy", F.tau)
    C, names = F.methods.C, np.array(d.classes)[F.use]
    lab = d.labels[d.parts[part]][:, F.use]
    h0, l0, d0, _, _, _ = F.test(f / "arrays", "clean", part)
    f1 = np.mean([f1_score(lab[:, j], d0[:, j]) for j in range(len(names))])
    print(f"{arch} seed {seed}: critical values from {len(F.d)} recordings with {int(F.d.sum())} positive decisions, share {F.d.mean():.3f}, alpha {alpha}, at most {int(C.allowed)} recordings at or above a critical value; macro F1 {f1:.3f}; {time.time() - t0:.0f} s")
    gp, gn = C.guaranteed(h0, l0)
    found, others = ([q for q in kinds if (f / "arrays" / f"{part}_{q}.npz").exists()] for kinds in (KINDS, UNSEEN))
    rows, lists, by_electrode, by_label, results, n = [], [], [], [], {}, np.arange(len(d0))
    for name in ["clean", *found, *others]:
        h, lam, dec, obs, fix, k = F.test(f / "arrays", name, part)
        res, rp, rn = F.methods(h, lam, obs, fix, None if name == "clean" else k, F.alarm(f / "arrays", name, part), name)
        if name != "clean":
            for q in ("certificate", "without evidence term"):
                g = F.methods.rules[q].guaranteed(h0, l0)
                assert (res[q][0] >= g[0][k, n]).all() and (res[q][1] >= g[1][k, n]).all(), "Theorem 2 violated"
        results[name] = res
        rows += [dict(artefact=name, method=q, **row(p, s, dec), precision_against_diagnosis=(p & lab).sum() / max(p.sum(), 1)) for q, (p, s) in res.items()]
        p, s = res["certificate"]
        if name != "clean":
            lists.append(dict(artefact=name, **suspects(p, s, rp, rn, dec, k, np.load(f / "arrays" / f"{part}_{name}.npz")["alarm"])))
            by_electrode += [dict(artefact=name, electrode=e, **row(p[k == q], s[k == q], dec[k == q])) for q, e in enumerate(ELECTRODES)]
            by_label += [dict(artefact=name, label=names[j], positive=int(dec[:, j].sum()), **row(p[:, [j]], s[:, [j]], dec[:, [j]])) for j in range(len(names))]
    b = pd.concat([bound(F.methods.rules[q], h0, l0, d0).assign(rule=q) for q in ("certificate", "without evidence term", "one view per electrode")])
    sets = {"clean": ["clean"], f"{len(found)} artefacts of the calibration": found, f"{len(others)} artefacts never seen": others}
    paired = pd.concat([against({q: results[q] for q in v}, {q: d0 for q in v}).assign(recordings=name) for name, v in sets.items() if v])
    out = {"artefacts": rows, "lists": lists, "electrodes": by_electrode, "labels": by_label, "bound": b, "paired": paired}
    for name, r in out.items():
        pd.DataFrame(r).to_csv(f / f"{pre}{name}.csv", index=False)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    order = list(dict.fromkeys(t.method))
    for col in ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "complete", "open_per_recording"):
        print(f"\n{col}\n" + t.pivot(index="method", columns="artefact", values=col).loc[order, ["clean", *found, *others]].round(3).to_string())
    print("\nover all artefacts, from the clean recordings\n" + b[["rule", "electrode", *[c for c in b if c[-3:] not in ("low", "_up") and c not in ("rule", "electrode")]]].round(3).to_string(index=False))
    print("\ncertificate minus the other method, paired\n" + paired[["recordings", "quantity", "against", "certificate", "other", "difference", "low", "up", "p_holm"]].round(4).to_string(index=False))
    print(pd.DataFrame(lists).round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")


def _test():
    """All steps on a few recordings in a temporary folder."""
    import tempfile
    global OUT, PTBXL
    Small = PTBXL

    class PTBXL_(Small):
        def __init__(self):
            super().__init__()
            pick = np.random.default_rng(0)
            for name, n in (("fit", 500), ("fold8", 400), ("test", 80), ("noted_test", 60)):
                q = np.sort(pick.choice(len(self.parts[name]), n, replace=False))
                self.parts[name] = self.parts[name][q]
                if name == "fold8":
                    self.in_a = self.in_a[q]
            self.frequent &= self.labels[self.parts["fold8"][self.in_a]].sum(axis=0) >= 5

    PTBXL = PTBXL_
    with tempfile.TemporaryDirectory() as t:
        OUT = Path(t)
        prepare("cnn", 0)
        artefacts("cnn", 0, ["em_-6", "flat", "wander_-6"])
        noted("cnn", 0)
        tables("cnn", 0)
        f, d = OUT / "cnn_s0", PTBXL()
        r = pd.read_csv(f / "artefacts.csv").set_index(["artefact", "method"])
        F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"), target="diagnosis")
        for name in ("clean", "noted", "wander_-6"):                # the diagnosis in place of the decision
            h, lam, truth, obs, fix, _ = F.test(f / "arrays", name)
            res = F.methods(h, lam, obs, fix)[0]
            q = row(*res["certificate"], truth)
            assert len(truth) == h.shape[1] and q["wrong_positive_low"] < 0.05 and q["wrong_negative_low"] < 0.05, q
        for q in ("em_-6", "flat", "wander_-6"):                    # few recordings: only gross errors are excluded
            assert r.loc[(q, "certificate"), "wrong_negative_low"] < 0.05 and r.loc[(q, "certificate"), "wrong_positive_low"] < 0.05
            assert r.loc[(q, "certificate"), "certified_negative"] > 0.3
        assert r.loc[("clean", "no protection"), "missed"] == 0
    print("test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "artefacts", "noted", "tables", "test"])
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--names", nargs="+", default=KINDS)
    ap.add_argument("--part", choices=list(FOLD), default="test")
    ap.add_argument("--protocol")
    ap.add_argument("--threads", type=int, default=4)
    g = ap.parse_args()
    torch.set_num_threads(g.threads)
    sealed(g.part, g.protocol)
    if g.step == "prepare":
        prepare(g.arch, g.seed)
    elif g.step == "artefacts":
        artefacts(g.arch, g.seed, g.names, g.part)
    elif g.step == "noted":
        noted(g.arch, g.seed, g.part)
    elif g.step == "test":
        _test()
    else:
        tables(g.arch, g.seed, part=g.part)
