"""Derived data for the public repository: every table can be checked from them without the raw recordings and without hours of computing. Nothing is estimated here.

critical_values.csv        one row per data set, network, electrode and kind of statement, with the number of calibration recordings; m and M in the header of the theory
thresholds.csv             decision thresholds of the classifier per network and label, probabilities
readers/<set>_<net>.npz    weights of the reader fitted for a data set (float32)
statements/<set>_<net>.npz per recording and label, for the recording as it is and for every kind of artefact: 1 stated positive, -1 stated negative, 0 open, one plane per rule (methods);
                           decision: decisions of the classifier on the undisturbed recording, for the pairs of the hospital on the repeat; electrode: number of the disturbed electrode; record, repeat: identifiers
Usage: export.py <folder of MIMIC-IV-ECG> --sets ptbxl_fold9 mimic [mimic_second ptbxl_fold10 georgia ...] [--seeds 0 1 2] [--protocol <second protocol>] [--first <first protocol>]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from artefacts import KINDS, UNSEEN
from certificate import evidence
from geometry import ELECTRODES
from natural import SECOND, Site, pairs, part, sealed
from reader import Reader
from recordings import OUT, PROCESSED, PTBXL, TRAIN_SOURCE
from sites import SITES, Local, selection
from study import Fitted, folder

HOME = OUT / "released"


def store_reader(r, name):
    np.savez_compressed(HOME / "readers" / f"{name}.npz", **{q: np.asarray(getattr(r, q), np.float32) for q in ("mu", "sd", "W", "s", "a", "b")})


def critical(C, n, **about):
    return [dict(**about, electrode=e, statement=k, critical_value=float(c[i, 0]), calibration_recordings=n, m=C.m, M=C.M) for k, c in (("positive", C.c_positive), ("negative", C.c_negative)) for i, e in enumerate(ELECTRODES)]


def pack(res):
    """rule -> (stated positive, stated negative) as one int8 array (rules, recordings, labels)."""
    return np.stack([p.astype(np.int8) - n.astype(np.int8) for p, n in res.values()])


def store(name, labels, record, decision, cases, **more):
    """cases: kind -> (res, electrode or None)"""
    rules = list(next(iter(cases.values()))[0])
    out = dict(labels=np.array(labels), rules=np.array(rules), kinds=np.array(list(cases)), electrodes=np.array(ELECTRODES), record=np.array(record).astype(str), decision=decision)
    for kind, (res, k) in cases.items():
        q = {m: res[m] for m in rules if m in res}
        assert len(q) == len(rules) or kind != "clean", (kind, set(rules) - set(res))
        both = [np.zeros(decision.shape, bool)] * 2
        out[f"stated_{kind}"] = pack({m: q.get(m, both) for m in rules})
        if k is not None:
            out[f"electrode_{kind}"] = np.asarray(k, np.int8)
    np.savez_compressed(HOME / "statements" / f"{name}.npz", **out, **more)
    print(name, decision.shape, f"{(HOME / 'statements' / f'{name}.npz').stat().st_size / 1e6:.2f} MB", flush=True)


def ptbxl(seed, d, which, rows):
    f = folder("cnn", seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    names, ids = np.array(d.classes)[F.use], pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet", columns=["record"]).record.values[d.parts[which]]
    if which == "test":
        store_reader(F.reader, f"ptbxl_cnn_s{seed}")
        rows += critical(F.methods.C, F.h.shape[1], data="ptbxl", seed=seed)
    cases = {}
    for name in ["clean", *KINDS, *UNSEEN]:
        if (f / "arrays" / f"{which}_{name}.npz").exists():
            h, lam, dec, obs, fix, k = F.test(f / "arrays", name, which)
            k = None if name == "clean" else k
            cases[name] = F.methods(h, lam, obs, fix, k, F.alarm(f / "arrays", name, which), name)[0], k
    store(f"ptbxl_{'fold9' if which == 'test' else 'fold10'}_cnn_s{seed}", names, ids, dec, cases)
    tau = 1 / (1 + np.exp(-F.tau[F.use]))
    return [dict(seed=seed, label=q, threshold=t) for q, t in zip(names, tau)], names


def database(site, seed, names, rows):
    L, s = Local(site, "cnn", seed), selection(site)
    r, M = L.ways()["reader of the site"]
    store_reader(r, f"{site}_cnn_s{seed}")
    rows += critical(M.C, L.crit.stop - L.crit.start, data=site, seed=seed)
    cases = {"clean": (M(r(L.H[:, L.ref]), L.lam[:, L.ref], L.g[L.ref], L.fixed[L.ref], alarm=L.seen)[0], None)}
    for name in [*KINDS, *UNSEEN]:
        z = np.load(L.f / f"{name}_{L.tag}.npz")
        cases[name] = M(r(z["H"]), evidence(z["views"]), L.cut(z["observed"]), L.cut(z["fixed"]), z["k"], 1 - z["alarm"][:, 0] > L.alarm, name)[0], z["k"]
    store(f"{site}_cnn_s{seed}", names, s.record.values[L.ref], L.d[L.ref], cases)


def hospital(home, seed, names, rows, roles):
    S = Site(home, "cnn", seed)
    store_reader(S.reader, f"mimic_cnn_s{seed}")
    rows += critical(S.methods.C, S.sizes["critical"], data="mimic", seed=seed)
    s = pairs(home, "clean", quiet=True)
    r = part(len(s), "reference")
    cases = {"clean": (S.methods(S.h, S.lam, S.observed, S.fixed, alarm=S.seen)[0], None)}
    for name in KINDS:
        z, h, lam, d, obs, fix, seen = S.role(f"reference-{name}")
        cases[name] = S.methods(h, lam, obs, fix, z["k"], seen, name)[0], z["k"]
    store(f"mimic_clean_cnn_s{seed}", names, s.record.values[r], S.d, cases, repeat=s.record_repeat.values[r].astype(str), decision_repeat=S.again)
    for role in roles:
        z, h, lam, d, obs, fix, seen = S.role(role)
        q = pairs(home, role, quiet=True)
        k = q.electrode.map(ELECTRODES.index).values if (q.electrode != "").all() else None
        store(f"mimic_{role}_cnn_s{seed}", names, q.record.values, d, {"clean": (S.methods(h, lam, obs, fix, k, seen)[0], k)}, repeat=q.record_repeat.values.astype(str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--sets", nargs="+", default=["ptbxl_fold9", "mimic", "mimic_second", "ptbxl_fold10", *SITES])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--protocol")
    ap.add_argument("--first")
    a = ap.parse_args()
    if set(a.sets) & {"ptbxl_fold10", "mimic_second", *SITES}:
        sealed("confirm", a.protocol)
    if a.first:
        sealed("confirm", a.first)
    for q in ("readers", "statements"):
        (HOME / q).mkdir(parents=True, exist_ok=True)
    d, rows, tau = PTBXL(), [], []
    for s in a.seeds:
        t, names = ptbxl(s, d, "test", rows)
        tau += t
        for q in a.sets:
            if q == "ptbxl_fold10":
                ptbxl(s, d, "held", rows)
            elif q == "mimic":
                hospital(a.folder, s, names, rows, ["develop", "reversal", "whole", *(["confirm"] if a.first else []), *(SECOND if "mimic_second" in a.sets else [])])
            elif q in SITES:
                database(q, s, names, rows)
    pd.DataFrame(rows).round(6).to_csv(HOME / "critical_values.csv", index=False)
    pd.DataFrame(tau).round(6).to_csv(HOME / "thresholds.csv", index=False)
    print("files:", sum(1 for p in HOME.rglob("*") if p.is_file()), f"{sum(p.stat().st_size for p in HOME.rglob('*') if p.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
