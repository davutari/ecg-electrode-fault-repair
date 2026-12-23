"""Checks that the first round of the internal review asked for. Stored outputs, except `exact`, which runs the networks. Nothing here selects anything.

exact      certificates computed with every view run on the disturbed recording, against those with the untouched views copied from the clean one; the hypothesis of the disturbed electrode against the clean recording
strength   size of the artefacts in the lead that shows them best and at the electrode, beside real disturbances
heldout    reader fitted on recordings that the classifier was not trained on, against as many of its training recordings
networks   agreement of the certificates of the three training seeds
quiet      critical values without the calibration ECGs on which the fault decoder raises an alarm; alarm threshold with and without the reference part
issued     share of wrong ones among the issued statements: allowed by the level and measured
use        per 100 ECGs that the method is applied to: all ECGs, after an alarm, after a statement of the cart
bundle     bundle branch block on clean ECGs of the hospital against the cart: coverage, selective error, retention and detection as in Barbierato 2026
level      guaranteed share and error of the disturbed electrode at the hospital, also for the other networks
tie        decisions that Theorem 2 excludes because the opposite hypothesis of the disturbed electrode is refuted as well
proportions  ECGs with a statement on their quality in the proportions of MIMIC-IV-ECG: one electrode, limb leads interchanged, whole recording and, with protocol 2, several electrodes and warnings without a lead; without and with the test
undisturbed  the same columns for two undisturbed ECGs of one patient, second set of pairs included
twin         N1 and N2 without the pair of which one ECG also lies among the clean ECGs of the first set under another patient identifier
             of the assumption; the rule for two electrodes beside them
lost       disturbed ECGs with lost samples or without a signal in leads that the named electrode does not explain
faults     agreement with the repeat by the kind of fault that the raw record shows: a lead without signal, lost samples, neither
Usage: checks.py <step> <folder of MIMIC-IV-ECG> [--seeds 0 1 2] [--protocol <file of protocol 1>]       writes results/certificate/checks/<step>_<arch>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agreement import count, quality, unexplained
from artefacts import KINDS, UNSEEN, inject
from certificate import Certificate, evidence
from geometry import ELECTRODES, OTHER, PAIR, VIEWS
from labels import cart
from models import MODELS
from methods import difference
from natural import Site, pairs, part, read, sealed
from reader import Reader
from recordings import OUT, PTBXL
from study import COV, Fitted, bound, folder, loaded

SHOWN = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7])                       # of the eight leads: I for the arms, II for the leg, its own lead for a precordial electrode
NAMED, ECGS = 17008, 800035                                         # ECGs with a quality statement that one electrode explains, all ECGs (mimic_pairs.py)
quartiles = lambda q, name: {f"{name}_{e}": v for e, v in zip(("q1", "median", "q3"), np.quantile(q, [0.25, 0.5, 0.75]) if len(q) else [np.nan] * 3)}


def fitted(arch, seed, d):
    f = folder(arch, seed)
    return f / "arrays", Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))


def exact(home, arch, seeds, n=300, names=("em_-6", "other_-6", "flat", "moved")):
    d, rows = PTBXL(), []
    for s in seeds:
        (f, F), x = fitted(arch, s, d), d.signals("test")[:n]
        S, C, z, i = loaded(arch, s, f), F.methods.C, np.load(f / "test_clean.npz"), np.arange(n)
        clean = C.refuted(F.reader(z["H"][:, :n]), evidence(z["views"][:, :n]))
        for name in names:
            y, k = inject(x, name, 9)
            lam = evidence(S.decoder_views(y))
            full, copied = F.reader(S.features(y)), F.reader(S.features(y, [np.flatnonzero(~np.isin(k, v)) for v in VIEWS], z["H"][:, :n]))
            a, b, r = C.issue(full, lam), C.issue(copied, lam), C.refuted(full, lam)
            rows.append(dict(seed=s, artefact=name, recordings=n, statements=int(2 * a[0].size), different=int(sum((p != q).sum() for p, q in zip(a, b))), largest_gap_log_odds=float(np.abs(full - copied).max()),
                             tests_of_the_disturbed_electrode=int(2 * a[0].size), tests_that_differ_from_the_clean_recording=int(sum((p[k, i] != q[k, i]).sum() for p, q in zip(r, clean)))))
    return pd.DataFrame(rows)


def strength(home, arch, seeds, protocol):
    d, cov, rows = PTBXL(), np.load(COV), []
    x = d.signals("test")

    def rms(q, lead):
        v = q[np.arange(len(q)), lead].astype(np.float64)
        return v.std(axis=1)

    def add(data, kind, y, x, k):
        own, e = rms(y, SHOWN[k]), unexplained(y, k, cov) / unexplained(x, k, cov)
        live = own > 0.01
        rows.append(dict(data=data, kind=kind, recordings=len(x), without_signal=(~live).mean(), **quartiles((own / rms(x, SHOWN[k]))[live], "lead"), **quartiles(e, "electrode"), more_than_twice=(own / rms(x, SHOWN[k]) > 2).mean()))

    for name in [*KINDS, *UNSEEN, "em_6", "em_12", "em_-12", "em_-18"]:
        y, k = inject(x, name, 9)
        add("PTB-XL, fold 9, injected", name, y, x, k)
    X = np.load(home / "X.npy", mmap_mode="r")
    for role in ("develop", "confirm"):
        sealed(role, protocol)
        s = pairs(home, role, quiet=True)
        k = s.electrode.map(ELECTRODES.index).values
        add("MIMIC-IV-ECG, disturbed ECG over its repeat", role, np.asarray(X[s.i.values], np.float32), np.asarray(X[s.j.values], np.float32), k)
    c = pairs(home, "clean", quiet=True)
    c = c.iloc[part(len(c), "reference")]
    add("MIMIC-IV-ECG, clean ECG over its repeat", "clean", np.asarray(X[c.i.values], np.float32), np.asarray(X[c.j.values], np.float32), np.random.default_rng(5).choice(k, len(c)))
    return pd.DataFrame(rows)


def heldout(home, arch, seeds, turns=5, names=("em_-6", "other_-6", "flat")):
    d, rows = PTBXL(), []
    for s in seeds:
        f, F = fitted(arch, s, d)
        z, q, w, a = np.load(f / "test_clean.npz"), np.load(f / "fit.npz"), np.load(f / "fold8.npz"), d.in_a
        H9, g9, Hf, gf, scale = z["H"], F.cut(z["margin"]), q["H"], F.cut(q["margin"]), (w["H"][:, a], F.cut(w["margin"])[a])
        for turn in range(turns):
            rng = np.random.default_rng([7, s, turn])
            p = rng.permutation(len(g9))
            i, e = p[: len(p) // 2], p[len(p) // 2 :]
            j = rng.choice(len(gf), len(i), replace=False)
            for name, H, g in (("recordings the classifier has not seen", H9[:, i], g9[i]), ("training recordings of the classifier", Hf[:, j], gf[j])):
                R = Fitted(f, d, reader=Reader.fit([(H, g)], *scale))
                h, lam, dec = R.test(f, "clean")[:3]
                b, share = bound(R.methods.C, h[:, e], lam[:, e], dec[e]), []
                for v in names:
                    h, lam, dec = R.test(f, v)[:3]
                    t, u = R.methods.C.issue(h[:, e], lam[:, e])
                    share.append(((t & dec[e]).sum() / dec[e].sum(), (u & ~dec[e]).sum() / (~dec[e]).sum()))
                rows.append(dict(seed=s, turn=turn, reader=name, fitting_recordings=len(i), **b[b.electrode == "all"][["guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"]].iloc[0].to_dict(),
                                 certified_positive=np.mean(share, axis=0)[0], certified_negative=np.mean(share, axis=0)[1]))
    return pd.DataFrame(rows)


def networks(home, arch, seeds):
    """Decisions that all networks share: how many of the networks certify them. Statements of one network that another contradicts."""
    assert len(seeds) == 3
    d, rows = PTBXL(), []

    def add(data, kind, issued, dec):
        p, n, e = [np.stack([q[i] for q in issued]) for i in (0, 1)] + [np.stack(dec)]
        for sign, c, same in (("positive", p, e.all(axis=0)), ("negative", n, ~e.any(axis=0))):
            votes = c.sum(axis=0)[same]
            rows.append(dict(data=data, recordings=kind, kind=sign, decisions_shared=int(same.sum()), share_of_all=same.sum() / np.mean([(q if sign == "positive" else ~q).sum() for q in e]), **{f"certified_by_{v}": (votes == v).mean() for v in range(4)}))
        some = p.any(axis=0) | n.any(axis=0)
        rows[-1]["contradiction_between_networks"] = rows[-2]["contradiction_between_networks"] = (p.any(axis=0) & n.any(axis=0)).sum() / some.sum()

    F = [fitted(arch, s, d) for s in seeds]
    for name in ["clean", *KINDS]:
        t = [q.test(f, name) for f, q in F]
        add("PTB-XL, fold 9", name, [q.methods.C.issue(*v[:2]) for (_, q), v in zip(F, t)], [v[2] for v in t])
    S = [Site(home, arch, s) for s in seeds]
    add("MIMIC-IV-ECG", "clean", [q.methods.C.issue(q.h, q.lam) for q in S], [q.d for q in S])
    t = [q.role("develop") for q in S]
    add("MIMIC-IV-ECG", "disturbed, development pairs", [q.methods.C.issue(*v[1:3]) for q, v in zip(S, t)], [v[4] > 0 for v in t])
    return pd.DataFrame(rows)


def quiet(home, arch, seeds):
    rows = []
    for s in seeds:
        site = Site(home, arch, s)
        z, n = np.load(home / f"clean_{site.tag}.npz"), len(pairs(home, "clean", quiet=True))
        crit, a = part(n, "critical"), 1 - z["alarm"][:, 0]
        h, lam, d, keep = site.reader(z["H"][:, crit]), evidence(z["views"][:, crit]), site.cut(z["observed"])[crit] > 0, a[crit] <= site.alarm
        every = float(np.quantile(a[:n], 0.95))                     # threshold of the first version, all clean pairs
        for name, w in (("all calibration ECGs", np.ones(len(d), bool)), ("without those that raise an alarm", keep)):
            b = bound(Certificate(h[:, w], lam[:, w], d[w]), site.h, site.lam, site.d)
            r = dict(seed=s, calibration=name, ecgs=int(w.sum()), **b[b.electrode == "all"][["guaranteed_positive", "guaranteed_negative", "wrong_positive", "wrong_negative"]].iloc[0].to_dict())
            q = 1 - np.load(home / f"develop_{site.tag}.npz")["alarm"][:, 0]
            rows.append(r | dict(threshold=site.alarm, threshold_with_the_reference_part=every, alarms_development=(q > site.alarm).mean(), alarms_development_with_it=(q > every).mean()))
    return pd.DataFrame(rows)


def level(home, arch, seeds):
    rows = []
    for s in seeds:
        site = Site(home, arch, s)
        for q in ("certificate", "without evidence term"):
            b = bound(site.methods.rules[q], site.h, site.lam, site.d)
            rows.append(dict(seed=s, rule=q, **b[b.electrode == "all"].drop(columns="electrode").iloc[0].to_dict()))
    return pd.DataFrame(rows)


def tie(home, arch, seeds):
    d, rows = PTBXL(), []
    for s in seeds:
        (f, F), site = fitted(arch, s, d), Site(home, arch, s)
        h, lam, e = F.test(f, "clean", "test")[:3]
        for name, C, h, lam, e in (("PTB-XL, fold 9", F.methods.C, h, lam, e), ("MIMIC-IV-ECG", site.methods.C, site.h, site.lam, site.d)):
            rp, rn = C.refuted(h, lam)
            for kind, sign, own, opp, c, x in (("positive", 1, rp, rn, C.c_positive, e), ("negative", -1, rn, rp, C.c_negative, ~e)):
                q = [(sign * h[[PAIR[t, g] for t in OTHER[g]]] - C.m >= c[OTHER[g]][:, None]).all(axis=0) & own[g] & x for g in range(9)]
                rows.append(dict(seed=s, data=name, kind=kind, guaranteed=int(sum((q[g] & ~opp[g]).sum() for g in range(9))), excluded=int(sum((q[g] & opp[g]).sum() for g in range(9)))))
    return pd.DataFrame(rows)


def issued(home, arch, seeds, alpha=0.05, labels=18):
    rows = []

    def add(data, t, n):
        t = t[t.method.isin(["certificate", "one view per electrode", "repaired margin", "no protection"])]
        for m, g in t.groupby("method", sort=False):
            pos, neg = g.issued_positive.mean() / n, ((g.certified_negative * (n * labels - g.findings) + g.missed * g.findings) / n).mean()
            rows.append(dict(data=data, method=m, positive_per_ecg=pos, wrong_share_allowed_positive=alpha / pos if m in ("certificate", "one view per electrode") else np.nan, wrong_share_positive=(g.contradicted * g.issued_positive).sum() / g.issued_positive.sum(),
                             negative_per_ecg=neg, wrong_share_allowed_negative=alpha / neg if m in ("certificate", "one view per electrode") else np.nan, wrong_share_negative=(g.missed * g.findings / n).mean() / neg, open_per_ecg=g.open_per_recording.mean()))

    read = lambda f: pd.concat([pd.read_csv(OUT / f.format(s)) for s in seeds])
    t = read(f"{arch}_s{{}}/artefacts.csv")
    n = len(PTBXL().parts["test"])
    add("PTB-XL fold 9, clean", t[t.artefact == "clean"], n)
    add("PTB-XL fold 9, fifteen artefacts", t[t.artefact != "clean"], n)
    t, n = read(f"natural/injected_{arch}_s{{}}_site.csv"), len(pairs(home, "clean", quiet=True).iloc[part(len(pairs(home, "clean", quiet=True)), "reference")])
    add("MIMIC-IV-ECG, clean", t[t.artefact == "clean"], n)
    add("MIMIC-IV-ECG, nine artefacts", t[t.artefact != "clean"], n)
    return pd.DataFrame(rows)


def use(home, arch, seeds):
    """Statements against the repeat per 100 ECGs. Share of disturbed ECGs among those that the method is applied to: all ECGs, ECGs with an alarm of the fault decoder, ECGs for which the cart names a lead."""
    rows, base = [], NAMED / ECGS
    for s in seeds:
        site = Site(home, arch, s)
        _, h, lam, d, obs, fix, seen = site.role("develop")
        bad, good = site.methods(h, lam, obs, fix, alarm=seen)[0], site.methods(site.h, site.lam, site.observed, site.fixed, alarm=site.seen)[0]
        w = site.like(pairs(home, "develop", quiet=True).gap.values)
        r, first, second = w[site.ref], site.first, site.second
        both = base * seen.mean() / (base * seen.mean() + (1 - base) * np.average(site.seen, weights=r))
        for when, share, u, v in (("all ECGs", base, np.ones(len(d), bool), np.ones(len(r), bool)), ("after an alarm of the fault decoder", both, seen, site.seen), ("after a statement of the cart", 1.0, np.ones(len(d), bool), np.ones(len(r), bool))):
            mix = lambda a, b: 100 * (share * a + (1 - share) * b)
            for m in ("no protection", "certificate", "one view per electrode", "repaired margin", "output margin"):
                (p, n), (q, k), e = bad[m], good[m], site.again
                avg = lambda x: np.average(count(x)[v], weights=r[v])
                rows.append(dict(seed=s, applied=when, disturbed=share, method=m, open=mix(count(~p & ~n)[u].mean(), avg(~q & ~k)), contradicted=mix(count((p & ~d) | (n & d))[u].mean(), avg((q & ~e) | (k & e))),
                                 findings_stated=mix(count(p & d)[u].mean(), avg(q & e))))
            rows.append(dict(seed=s, applied=when, disturbed=share, method="repeat the ECG", open=0.0, contradicted=100 * np.average(count(first != second), weights=w), findings_stated=100 * np.average(count(first & second), weights=w)))
    t = pd.DataFrame(rows)
    bare = t[t.method == "no protection"].set_index(["seed", "applied"]).contradicted
    t["avoided"] = bare.reindex(pd.MultiIndex.from_frame(t[["seed", "applied"]])).values - t.contradicted
    t["open_per_avoided"] = np.where((t.avoided > 0) & (t.open > 0), t.open / t.avoided.where(t.avoided > 0), np.nan)
    return t


def proportions(home, arch, seeds, protocol=None):
    from any_two import AnyTwo
    from assumption import OneElectrode, flat_leads
    from natural import home as place
    w, rows = pd.read_csv(OUT / "natural" / "statements.csv").set_index("kind").ecgs, []
    roles = dict(develop=w["one electrode explains the named leads"], reversal=w["arm lead reversal"] + w["limb lead reversal"], whole=w["whole recording"])
    if protocol:                                                    # second set of pairs
        for role in ("several", "warning"):
            sealed(role, protocol)
        roles |= dict(several=w["two electrodes"] + w["three or more electrodes"], warning=w["warning, no lead named"])
    X, s0 = np.load(home / "X.npy", mmap_mode="r"), pairs(home, "clean", quiet=True)
    for s in seeds:
        site, z = Site(home, arch, s), np.load(home / f"clean_{arch}_s{s}.npz")
        c = part(int(z["n"]), "critical")
        test, got = OneElectrode(z["views"][:, c], X[s0.i.values[c]], np.load(COV)), []
        two = AnyTwo(site.reader(z["H"][:, c]), site.cut(z["observed"])[c] > 0)
        for role in roles:
            v, h, lam, d, obs, fix, seen = site.role(role)
            x = np.asarray(np.load(place(home, role) / "X.npy", mmap_mode="r")[pairs(home, role, quiet=True).i.values], np.float32)
            keep, res = ~(test.excluded(v["views"], x).all(axis=0) | (flat_leads(x) > 1)), site.methods(h, lam, obs, fix, alarm=seen)[0]
            res["rule for two electrodes"] = two.issue(h)
            for m in ("no protection", "certificate", "one view per electrode", "repaired margin", "output margin", "rule for two electrodes"):
                for name, k in (("without the test", np.ones(len(d), bool)), ("with the test", keep)):
                    a, b = (q & k[:, None] for q in res[m])
                    got.append(dict(seed=s, role=role, ecgs=len(d), weight=roles[role], method=m, test=name, withheld=1 - k.mean(), open=100 * count(~a & ~b).mean(), findings_stated=100 * count(a & d).mean(),
                                    contradicted_present=100 * count(a & ~d).mean(), contradicted_absent=100 * count(b & d).mean()))
        t = pd.DataFrame(got)
        each = ["withheld", "open", "findings_stated", "contradicted_present", "contradicted_absent"]
        mix = t.groupby(["method", "test"], sort=False)[[*each, "weight"]].apply(lambda q: pd.Series(np.average(q[each], axis=0, weights=q.weight), index=each)).reset_index()
        rows += [t, mix.assign(seed=s, role="all in their proportions", ecgs=int(t.groupby("role").ecgs.first().sum()), weight=sum(roles.values()))]
    return pd.concat(rows)


def undisturbed(home, arch, seeds, protocol):
    """The columns of `proportions` for two undisturbed ECGs of one patient: what the repeat contradicts although nothing is disturbed."""
    sealed("apart", protocol)
    rows = []
    for s in seeds:
        site = Site(home, arch, s)
        v, h, lam, d, obs, fix, seen = site.role("apart")
        for name, d, res in (("at most 10 min", site.again, site.methods(site.h, site.lam, site.observed, site.fixed, alarm=site.seen)[0]), ("11 to 60 min", d, site.methods(h, lam, obs, fix, alarm=seen)[0])):
            for m in ("no protection", "certificate", "one view per electrode", "repaired margin", "output margin"):
                a, b = res[m]
                rows.append(dict(seed=s, apart=name, ecgs=len(d), method=m, open=100 * count(~a & ~b).mean(), findings_stated=100 * count(a & d).mean(), contradicted_present=100 * count(a & ~d).mean(), contradicted_absent=100 * count(b & d).mean()))
    return pd.DataFrame(rows)


def twin(home, arch, seeds, protocol, row=136):
    """N1 and N2 with and without the pair of `warning` whose disturbed ECG lies, under another patient identifier, also among the clean ECGs of the first set (audit.py repeats; `row` counts in second/X.npy)."""
    from unknown import MARGIN, Variation, compare, quality
    sealed("warning", protocol)
    s, c, rows = pairs(home, "warning", quiet=True), pairs(home, "clean", quiet=True), []
    keep, own = (s.i.values != row) & (s.j.values != row), np.load(home / "second" / "X.npy", mmap_mode="r")[row]
    same = np.array([np.corrcoef(np.ravel(own), np.ravel(x))[0, 1] for x in np.load(home / "X.npy", mmap_mode="r")[np.concatenate([c.i.values, c.j.values])]])
    k = int(same.argmax()) % len(c)
    print(f"pairs left out: {(~keep).sum()}; clean pair {k} of {len(c)}, part {[q for q in ('reader', 'scale', 'critical', 'reference') if k in range(*part(len(c), q).indices(len(c)))]}, correlation without a shift {same.max():.3f}")
    for seed in seeds:
        site = Site(home, arch, seed)
        V, (_, h, lam, d, obs, fix, seen) = Variation(home, site, "apart"), site.role("warning")
        res, gap = site.methods(h, lam, obs, fix, alarm=seen)[0], s.gap.values
        for name, w in (("all pairs", np.ones(len(d), bool)), ("without it", keep)):
            natural = quality(V.first, ~V.first, V.second, V.weight(V.gap, gap[w]))
            q, bare = (quality(res[m][0][w], res[m][1][w], d[w]) for m in ("certificate", "no protection"))
            for v in ("not_confirmed", "missed"):
                rows += [dict(seed=seed, pairs=int(w.sum()), read=name, hypothesis=t, quantity=v, upper=x[3], limit=x[4], holds=bool(x[3] < x[4]))
                         for t, x in (("N1", compare(q[v], natural[v], paired=False, limit=MARGIN)), ("N2", compare(q[v], bare[v], paired=True, limit=0.0)))]
    return pd.DataFrame(rows)


def bundle(home, arch, seeds, names=("RBBB", "LBBB", "IRBBB", "AF", "IAVB")):
    from sklearn.metrics import roc_auc_score
    d, rows = PTBXL(), []
    for s in seeds:
        site = Site(home, arch, s)
        said, ok = cart(home, pairs(home, "clean", quiet=True).record.iloc[site.ref])
        used, res = [q for q, u in zip(d.classes, site.use) if u], site.methods(site.h, site.lam, site.observed, site.fixed)[0]
        for name in names:
            if name in used and name in said and said[name].values[ok].sum() >= 10:
                j, y = used.index(name), said[name].values.astype(bool)[ok]
                for m in ("no protection", "certificate", "one view per electrode", "repaired margin"):
                    p, n = res[m][0][ok, j], res[m][1][ok, j]
                    rows.append(dict(seed=s, label=name, ecgs=int(ok.sum()), stated_by_the_cart=int(y.sum()), auc=roc_auc_score(y, site.observed[ok, j]), method=m, coverage=(p | n).mean(), positive_retention=((p | n) & y).sum() / y.sum(), positive_detection=(p & y).sum() / y.sum(),
                                     selective_error=((p & ~y) | (n & y)).sum() / (p | n).sum()))
    return pd.DataFrame(rows)


def raw(home, protocol):
    """Raw records of the disturbed ECGs whose electrode the cart names, in the order of the pairs."""
    import wfdb
    rows = []
    for role in ("develop", "confirm"):
        sealed(role, protocol)
        s = pairs(home, role, quiet=True)
        for r, e in zip(s.record, s.electrode):
            q = wfdb.rdrecord(str(home / r))
            names, gone, still = [v.upper() for v in q.sig_name], np.isnan(q.p_signal).any(axis=0), np.nanstd(q.p_signal, axis=0) < 0.005
            free = {"RA": ["III"], "LA": ["II"], "LL": ["I"]}.get(e, [v for v in names if v != e])                     # leads that the named electrode does not enter
            i = [names.index(v) for v in free]
            rows.append(dict(role=role, limb=e in ("RA", "LA", "LL"), lost_samples=gone.any(), lost_elsewhere=gone[i].any(), without_signal=still.any(), without_signal_elsewhere=still[i].any()))
    return pd.DataFrame(rows)


def faults(home, arch, seeds, protocol):
    t, rows = raw(home, protocol), []
    for role in ("develop", "confirm"):
        q = t[t.role == role].reset_index(drop=True)
        groups = {"a lead without signal": q.without_signal, "samples lost, every lead with a signal": q.lost_samples & ~q.without_signal, "neither": ~q.lost_samples & ~q.without_signal}
        for s in seeds:
            o = read(home, role, arch, s, quiet=True)[-1]
            assert len(q) == len(o["d"])
            for g, w in groups.items():
                w = w.values.astype(bool)
                a = quality(*(v[w] for v in o["res"]["certificate"]), o["d"][w])
                for m in ("certificate", "one view per electrode", "repaired margin", "no protection"):
                    b = quality(*(v[w] for v in o["res"][m]), o["d"][w])
                    x = {f"{c}_{e}": v for c in b for e, v in difference(a[c], b[c]).items() if e in ("difference", "low", "up")} if m != "certificate" else {}
                    rows.append(dict(role=role, seed=s, group=g, method=m, pairs=int(w.sum()), **{c: v[0] for c, v in b.items()}, **x))
    return pd.DataFrame(rows)


def lost(home, protocol):
    t = raw(home, protocol)
    return t.groupby(["role", "limb"]).agg(ecgs=("lost_samples", "size"), **{c: (c, "mean") for c in ("lost_samples", "lost_elsewhere", "without_signal", "without_signal_elsewhere")}).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["exact", "strength", "heldout", "networks", "quiet", "issued", "use", "proportions", "undisturbed", "twin", "bundle", "level", "tie", "lost", "faults"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    ap.add_argument("--threads", type=int, default=1)
    g = ap.parse_args()
    import torch
    torch.set_num_threads(g.threads)
    t = strength(g.folder, g.arch, g.seeds, g.protocol) if g.step == "strength" else lost(g.folder, g.protocol) if g.step == "lost" else {"faults": faults, "proportions": proportions, "undisturbed": undisturbed, "twin": twin}[g.step](g.folder, g.arch, g.seeds, g.protocol) if g.step in ("faults", "proportions", "undisturbed", "twin") else globals()[g.step](g.folder, g.arch, g.seeds)
    out = OUT / "checks"
    out.mkdir(exist_ok=True)
    t.to_csv(out / f"{g.step}_{g.arch}.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200)
    key = {"heldout": ["reader"], "use": ["applied", "method"], "proportions": ["role", "method", "test"], "undisturbed": ["apart", "method"], "bundle": ["label", "method"], "quiet": ["calibration"], "level": ["rule"], "faults": ["role", "group", "method"]}.get(g.step)
    print((t.groupby(key, sort=False).mean(numeric_only=True).drop(columns=["seed", "turn"], errors="ignore").reset_index() if key else t).round(3).to_string(index=False))
