"""Natural repeats in MIMIC-IV-ECG: really disturbed ECGs against the clean ECG that the staff recorded from the same patient minutes apart.

The certificate states the decision of the unchanged classifier on the undisturbed version of the same ECG. Reader, scale and critical values come from single clean ECGs of the site; no
diagnosis is used. For a real artefact the undisturbed version does not exist. The repeat is an imperfect reference: decisions also differ between two clean ECGs of a patient, which is
measured on clean pairs. If (undisturbed version, repeat) is exchangeable with the clean pairs, then for every artefact of one electrode F

    P(a positive certificate contradicts the repeat) <= P(H(F,l) is refuted on a clean ECG although its repeat is negative for l, for some l)          ceiling
    share of the findings of the repeat that are certified >= share of them that is certified on the clean ECG whatever F records                      floor

and the same for negative certificates: a certificate needs the refutation of H(F,l), which does not see the artefact.

Benchmark for both: the decisions of the unchanged classifier on an undisturbed ECG against its repeat. Clean pairs are weighted to the time gaps of the disturbed pairs.

outputs  <folder> --role clean|develop|whole|reversal|confirm    raw outputs of the unchanged models, one file per role, model and seed; clean: also the margins under every artefact
repeats  <folder> --role develop|confirm                         the same for the clean repeats, as ECGs of their own: level on the patients in question
injected <folder> --names em_-6 flat ...                         the artefacts of the PTB-XL study on the clean reference ECGs, target the decision on the same ECG
read     <folder> --role develop --reader site|transfer|both     reading of a role
tables   <folder>                                                reading of the injected artefacts
The role confirm is closed: it asks for --protocol <file> with the frozen protocol and prints its SHA-256.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from artefacts import KINDS
from certificate import evidence
from geometry import ELECTRODES
from methods import Methods, compare, ratio, row
from models import MODELS, System
from reader import Reader
from recordings import OUT
from study import COV, disturbed, margins, save

GAPS = [-1, 1, 3, 10]                                               # minutes; longer gaps count to the last bin
MARGIN = 0.05                                                       # H1: allowed excess over the natural disagreement, equal to alpha
SECOND = ("warning", "several", "apart")                            # roles of the second set, other patients: a warning that names no lead, leads of several electrodes, clean pairs 11 to 60 min apart
PARTS = {"reader": (0.0, 0.40), "scale": (0.40, 0.50), "critical": (0.50, 0.70), "reference": (0.70, 1.0)}    # clean pairs, one per patient, in the random order of the selection


def home(folder, role):
    return folder / "second" if role in SECOND else folder


def sealed(role, protocol):
    if role == "confirm" or role in SECOND:
        assert protocol, f"the role {role} is closed until the protocol is frozen: --protocol <file>"
        print("protocol SHA-256", hashlib.sha256(Path(protocol).read_bytes()).hexdigest())


def pairs(folder, role, quiet=False):
    """Pairs of a role with usable records; repeats and clean pairs must be complete, and the two ECGs must not be copies of one recording."""
    folder = home(folder, role)
    s, m = pd.read_csv(folder / "selection.csv", dtype={"subject": str}, keep_default_na=False), pd.read_csv(folder / "meta.csv")
    at = {r: i for i, r in enumerate(m.record)}
    s = s[s.role == role].copy()
    s["i"], s["j"] = s.record.map(at), s.record_repeat.map(at)
    ok, lost = m.ok.values.astype(bool), m.lost.fillna(1).values
    good = ok[s.i] & ok[s.j] & (lost[s.j] == 0) & ((lost[s.i] == 0) | (role not in ("clean", "apart")))
    X = np.load(folder / "X.npy", mmap_mode="r")
    copy = np.array([(np.abs(X[i].astype(np.float32) - X[j].astype(np.float32)).max(axis=1) < 2e-3).sum() >= 6 for i, j in zip(s.i, s.j)])
    if not quiet:
        print(f"{role}: {len(s)} pairs; unreadable or incomplete {(~good).sum()}, copies of one recording {(good & copy).sum()}, used {(good & ~copy).sum()}")
    return s[good & ~copy].reset_index(drop=True)


def part(n, name):
    a, b = PARTS[name]
    return slice(int(round(a * n)), int(round(b * n)))


def system(arch, seed):
    S = System(arch, seed, np.load(COV))
    S.threshold = float(np.load(OUT / f"{arch}_s{seed}" / "arrays" / "fold8.npz")["threshold"])
    return S


def outputs(folder, role, arch, seed):
    """observed: margins of the classifier on the first ECG of each pair, margin: on the repeat, fixed: behind the repair."""
    t0, s = time.time(), pairs(folder, role)
    n = len(s)
    if role == "clean":                                             # the pairs of the reader enter in both orders, the exchanged ones at the end
        turned = s.iloc[part(n, "reader")].rename(columns={"i": "j", "j": "i"})
        s = pd.concat([s, turned]).reset_index(drop=True)
    X = np.load(home(folder, role) / "X.npy", mmap_mode="r")
    first, repeat = np.asarray(X[s.i.values], np.float32), np.asarray(X[s.j.values], np.float32)
    S = system(arch, seed)
    out = dict(pair=s["pair"].values, n=n, margin=S.margin(repeat), observed=S.margin(first), fixed=S.margin(S.repair(first)), alarm=S.alarm(first)[1])
    save(folder / f"{role}_{arch}_s{seed}.npz", H=S.features(first), views=S.decoder_views(first), **out)
    if role == "clean" and not (folder / f"margins_{arch}_s{seed}.npz").exists():      # calibration of the comparators: every artefact on the ECGs of the scale and of the critical values
        save(folder / f"margins_{arch}_s{seed}.npz", **margins(S, first[np.r_[part(n, "scale"), part(n, "critical")]], 98))
    print(f"{role}, {arch} seed {seed}: {len(first)} ECGs, {time.time() - t0:.0f} s", flush=True)


def repeats(folder, role, arch, seed):
    t0, s, S = time.time(), pairs(folder, role), system(arch, seed)
    x = np.asarray(np.load(home(folder, role) / "X.npy", mmap_mode="r")[s.j.values], np.float32)
    save(folder / f"repeat-{role}_{arch}_s{seed}.npz", pair=s["pair"].values, H=S.features(x), views=S.decoder_views(x), margin=S.margin(x), alarm=S.alarm(x)[1])
    print(f"repeats of {role}, {arch} seed {seed}: {len(x)} ECGs, {time.time() - t0:.0f} s", flush=True)


def injected(folder, names, arch, seed):
    s = pairs(folder, "clean", quiet=True)
    r = part(len(s), "reference")
    x = np.asarray(np.load(folder / "X.npy", mmap_mode="r")[s.i.values[r]], np.float32)
    z, S = np.load(folder / f"clean_{arch}_s{seed}.npz"), system(arch, seed)
    base, margin = z["H"][:, r], z["observed"][r]
    for name in names:
        t0, path = time.time(), folder / f"reference-{name}_{arch}_s{seed}.npz"
        if not path.exists():
            save(path, **disturbed(S, x, name, 99, base, margin)[0])
            print(f"{name}: {len(x)} ECGs, {time.time() - t0:.0f} s", flush=True)


class Site:
    """Reader, scale and critical values from the first ECG of the clean pairs; the repeats enter the reference values only.
    tau: thresholds of the deployed classifier (log-odds, NaN: label not used). Further arguments go to Methods."""

    def __init__(self, folder, arch="cnn", seed=0, which="site", alpha=0.05, tau=None, **kw):
        model = OUT / f"{arch}_s{seed}"
        tau = np.load(model / "thresholds.npy") if tau is None else tau
        self.folder, self.tag, self.use = folder, f"{arch}_s{seed}", np.isfinite(tau)
        self.cut = lambda q: q[..., self.use] - tau[self.use]
        z = np.load(folder / f"clean_{self.tag}.npz")
        n, H, g = int(z["n"]), z["H"], self.cut(z["observed"])
        a, scale, crit, ref = [part(n, q) for q in PARTS]
        both = np.r_[a, n : len(g)]
        if which == "transfer":
            self.reader = Reader.load(model / "reader.npz").scaled(H[:, scale], g[scale])
        else:
            blocks = [(H[:, both], g[both])]
            if which == "both":
                q = np.load(model / "arrays" / "fit.npz")
                blocks.append((q["H"], self.cut(q["margin"])))
            self.reader = Reader.fit(blocks, H[:, scale], g[scale])
        w, k = np.load(folder / f"margins_{self.tag}.npz"), scale.stop - scale.start           # recordings of the scale first, then those of the critical values
        assert list(w["kinds"]) == KINDS
        lam, d, obs, fix = evidence(z["views"]), g > 0, self.cut(w["observed"]), self.cut(w["fixed"])
        inputs = self.reader(H[:, crit]), lam[:, crit], d[crit], obs[:, k:], fix[:, k:], d[scale], obs[:, :k], fix[:, :k]
        self.at = lambda level: Methods(*inputs, level, **kw)       # the same site at another level
        self.methods = self.at(alpha)
        self.h, self.lam, self.d, self.again = self.reader(H[:, ref]), lam[:, ref], d[ref], self.cut(z["margin"])[ref] > 0
        self.observed, self.fixed = g[ref], self.cut(z["fixed"])[ref]
        self.first, self.second = d[:n], self.cut(z["margin"])[:n] > 0                         # decisions on both ECGs of all clean pairs
        self.alarm = float(np.quantile(1 - z["alarm"][np.r_[scale, crit], 0], 0.95))            # fault decoder at 5 % alarms on clean ECGs
        self.seen = 1 - z["alarm"][ref, 0] > self.alarm
        gap = pairs(folder, "clean", quiet=True)
        assert (gap["pair"].values == z["pair"][:n]).all()
        self.bin, self.ref = np.clip(np.digitize(gap.gap.values, GAPS, right=True), 1, len(GAPS) - 1), ref
        self.sizes = {q: v.stop - v.start for q, v in zip(PARTS, (a, scale, crit, ref))}

    def role(self, name):
        """Raw outputs, h, lambda, target decisions, margins without and with repair, alarms."""
        z = np.load(self.folder / f"{name}_{self.tag}.npz")
        return z, self.reader(z["H"]), evidence(z["views"]), self.cut(z["margin"]) > 0, self.cut(z["observed"]), self.cut(z["fixed"]), 1 - z["alarm"][:, 0] > self.alarm

    def like(self, gap):
        """Weight of every clean pair that gives the clean pairs the time gaps of the given pairs."""
        q = np.clip(np.digitize(gap, GAPS, right=True), 1, len(GAPS) - 1)
        share = lambda v: np.bincount(v, minlength=len(GAPS)) / len(v)
        return (share(q) / np.maximum(share(self.bin), 1e-12))[self.bin]

    def limits(self, weight):
        """Per clean reference ECG, for an electrode with the given distribution: contradicted refutations (ceiling, positive and negative) and guaranteed decisions of the repeat (floor)."""
        C, e = self.methods.C, self.again
        rp, rn = C.refuted(self.h, self.lam)
        gp, gn = C.guaranteed(self.h, self.lam)
        over = lambda q: np.einsum("f,fn->n", weight, q)
        return (over((rp & ~e).any(axis=2)), over((rn & e).any(axis=2))), ((over((gp & e).sum(axis=2)), e.sum(axis=1)), (over((gn & ~e).sum(axis=2)), (~e).sum(axis=1)))


def clean_side(site, gap, weight):
    """What the clean pairs say about disturbed pairs with these time gaps and this distribution of the electrode; no disturbed ECG enters."""
    w, count = site.like(gap), lambda q: q.sum(axis=1)
    r, a, b = w[site.ref], site.first, site.second
    (cp, cn), (fp, fn) = site.limits(weight)
    return dict(undisturbed=(ratio(count(a & ~b), count(a), w), ratio(count(~a & b), count(b), w)), floor=(ratio(*fp, r), ratio(*fn, r)), ceiling=(ratio(cp, None, r), ratio(cn, None, r)))


def hypotheses(res, d, seen, clean):
    """H1 to H3 of the protocol, the comparison on visible disturbances and the ceiling; each has a part for positive and one for negative certificates, and both must hold.
    d: decisions on the repeat, seen: disturbances that the fault decoder detects, clean: result of clean_side."""
    (p, n), (u, v), one, count = res["certificate"], res["no protection"], res["one view per electrode"], lambda q: q.sum(axis=1)
    contradicted = lambda x, y: (ratio(count(x & ~d), count(x)), ratio(count(y & d), count(d)))    # findings that the repeat does not show; findings of the repeat that were excluded
    share = lambda q, e, i=slice(None): ratio(count(q & e)[i], count(e)[i])
    mine = contradicted(p, n)
    H = {"H1 against an undisturbed ECG": [compare(x, y, limit=MARGIN) for x, y in zip(mine, clean["undisturbed"])],
         "H2 against the guaranteed share": [compare(x, y) for x, y in zip(clean["floor"], (share(p, d), share(n, ~d)))],
         "H3 against no protection": [compare(x, y, paired=True) for x, y in zip(mine, contradicted(u, v))],
         "visible: one view per electrode against the certificate": [compare(share(one[0], d, seen), share(p, d, seen), paired=True), compare(share(one[1], ~d, seen), share(n, ~d, seen), paired=True)],
         "ceiling of Theorem 1": [compare(x, y, limit=MARGIN) for x, y in zip((ratio((p & ~d).any(axis=1)), ratio((n & d).any(axis=1))), clean["ceiling"])]}
    return pd.DataFrame([dict(hypothesis=q, certificates=c, smaller=x[0], larger=x[1], difference=x[2], upper=x[3], limit=x[4], holds=x[3] < x[4]) for q, v in H.items() for c, x in zip(("positive", "negative"), v)])


def read(folder, role, arch="cnn", seed=0, which="site", alpha=0.05, quiet=False, tau=None, **kw):
    site = Site(folder, arch, seed, which, alpha, tau, **kw)
    z, h, lam, d, obs, fix, seen = site.role(role)
    s = pairs(folder, role, quiet)
    assert (s["pair"].values == z["pair"]).all()
    named = (s.electrode != "").all()
    k = s.electrode.map(ELECTRODES.index).values if named else None
    res, rp, rn = site.methods(h, lam, obs, fix, k, seen)
    t = pd.DataFrame([dict(method=q, **row(a, b, d)) for q, (a, b) in res.items()])
    t["method"] = t.method.replace({"electrode known": "electrode named by the cart"})
    clean, _, _ = site.methods(site.h, site.lam, site.observed, site.fixed, alarm=site.seen)
    r = pd.DataFrame([dict(reference=e, method=q, **row(a, b, x)) for e, x in (("same ECG", site.d), ("repeat", site.again)) for q, (a, b) in clean.items()])
    tests = hypotheses(res, d, seen, clean_side(site, s.gap.values, np.bincount(k, minlength=9) / len(k) if named else np.full(9, 1 / 9)))
    info = dict(role=role, model=f"{arch} seed {seed}", fitted_on=which, alpha=alpha, **kw, pairs=len(d), findings=int(d.sum()), visible=int(seen.sum()),
                **{f"clean_{q}": w for q, w in site.sizes.items()}, allowed=int(site.methods.C.allowed))
    if not quiet:
        pd.set_option("display.width", 230, "display.max_columns", 30)
        print(info)
        cols = ["certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "contradicted", "missed", "complete"]
        print(t[["method", *cols]].round(3).to_string(index=False))
        print("clean ECGs of the reference\n" + r[["reference", "method", *cols]].round(3).to_string(index=False))
        print("comparisons: `smaller` minus `larger`, upper one-sided 95 % limit of the difference against `limit`\n" + tests.round(4).to_string(index=False))
    return t, r, info, tests, dict(res=res, rp=rp, rn=rn, d=d, pairs=s, k=k, seen=seen, site=site, z=z)


def tables(folder, arch="cnn", seed=0, which="site", alpha=0.05, **kw):
    """Artefacts injected into the clean reference ECGs; the target is the decision on the same ECG, as in the PTB-XL study."""
    site, rows = Site(folder, arch, seed, which, alpha, **kw), []
    gp, gn = site.methods.C.guaranteed(site.h, site.lam)
    i = np.arange(len(site.d))
    rows += [dict(artefact="clean", method=q, **row(a, b, site.d)) for q, (a, b) in site.methods(site.h, site.lam, site.observed, site.fixed, alarm=site.seen)[0].items()]
    for name in KINDS:
        f = folder / f"reference-{name}_{site.tag}.npz"
        if f.exists():
            z, h, lam, d, obs, fix, seen = site.role(f"reference-{name}")
            assert (d == site.d).all()
            res, rp, rn = site.methods(h, lam, obs, fix, z["k"], seen, name)
            assert (res["certificate"][0] >= gp[z["k"], i]).all() and (res["certificate"][1] >= gn[z["k"], i]).all(), "Theorem 2 violated"
            rows += [dict(artefact=name, method=q, **row(a, b, d)) for q, (a, b) in res.items()]
    t = pd.DataFrame(rows)
    g = (gp & site.d).sum() / (9 * site.d.sum()), (gn & ~site.d).sum() / (9 * (~site.d).sum())
    print(f"{arch} seed {seed}, {len(site.d)} clean reference ECGs, {int(site.d.sum())} positive decisions; guaranteed for every waveform {g[0]:.3f} and {g[1]:.3f}")
    for c in ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative"):
        print(c + "\n" + t.pivot(index="method", columns="artefact", values=c)[["clean", *[q for q in KINDS if q in set(t.artefact)]]].round(3).to_string())
    return t


def store(name, protocol=None, info=None, **parts):
    """Tables, settings and the SHA-256 of the protocol in results/certificate/natural."""
    f = OUT / "natural"
    f.mkdir(parents=True, exist_ok=True)
    for q, t in parts.items():
        t.to_csv(f / f"{name}{'' if q == 'main' else '_' + q}.csv", index=False)
    out = {"protocol_sha256": hashlib.sha256(Path(protocol).read_bytes()).hexdigest() if protocol else None, "read": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {})}
    (f / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written:", f / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["outputs", "repeats", "injected", "read", "tables"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--role", default="develop")
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reader", choices=["site", "transfer", "both"], default="site")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--chosen", choices=["fixed", "any"], default="fixed")
    ap.add_argument("--per", choices=["recording", "label"], default="recording")
    ap.add_argument("--first", action="store_true", help="statistic of the first protocol: m = M = 2, without the case that no other electrode is disturbed")
    ap.add_argument("--names", nargs="+", default=KINDS)
    ap.add_argument("--protocol")
    ap.add_argument("--threads", type=int, default=6)
    g = ap.parse_args()
    torch.set_num_threads(g.threads)
    sealed(g.role, g.protocol)
    tag = f"{g.arch}_s{g.seed}_{g.reader}" + ("" if g.chosen == "fixed" else "_any") + ("" if g.per == "recording" else "_per_label") + ("" if g.alpha == 0.05 else f"_alpha{g.alpha:g}") + ("_first" if g.first else "")
    more = dict(chosen=g.chosen, per=g.per) | (dict(m=2.0, M=2.0, nothing=False) if g.first else {})
    if g.step == "outputs":
        outputs(g.folder, g.role, g.arch, g.seed)
    elif g.step == "repeats":
        repeats(g.folder, g.role, g.arch, g.seed)
    elif g.step == "injected":
        injected(g.folder, g.names, g.arch, g.seed)
    elif g.step == "tables":
        store(f"injected_{tag}", main=tables(g.folder, g.arch, g.seed, g.reader, g.alpha, **more))
    else:
        t, r, info, tests, _ = read(g.folder, g.role, g.arch, g.seed, g.reader, g.alpha, **more)
        store(f"{g.role}_{tag}", g.protocol, info, main=t, clean_reference=r, hypotheses=tests)
