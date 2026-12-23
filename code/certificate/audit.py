"""Leakage audit: patients and recordings in more than one part, recordings that occur twice (also shifted in time), files of the frozen protocols, order of freezing and scoring.

Usage: audit.py first <MIMIC folder> <frozen protocol>       data and files of the first protocol; its scripts and tables are kept in code/certificate_v1 and results/certificate_v1
       audit.py second [<frozen protocol>]                   fold 10 and the five hospitals; without a protocol only the data
       audit.py repeats <MIMIC folder> <frozen protocol>     second set of natural repeats against the first one and PTB-XL
Prints every check with its numbers and stops at the first violation.
"""
import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from natural import PARTS, pairs, part
from recordings import OUT, PROCESSED, PTBXL, load

ROOT = Path(__file__).resolve().parents[2]


def describe(x):
    """Numbers that do not change if a recording is shifted in time: size and shape of every lead, correlations between leads."""
    x = x - x.mean(axis=2, keepdims=True)
    sd = x.std(axis=2) + 1e-6
    z = x / sd[:, :, None]
    c = np.einsum("nlt,nmt->nlm", z, z) / x.shape[2]
    i, j = np.triu_indices(x.shape[1], 1)
    return np.concatenate([np.log(sd), (z ** 3).mean(axis=2), np.log((z ** 4).mean(axis=2) + 1e-2), 2 * c[:, i, j]], axis=1).astype(np.float32)


def alike(a, b):
    """Largest correlation of two recordings over all shifts, all leads together."""
    a, b = [(q - q.mean(axis=1, keepdims=True)) for q in (a, b)]
    f = np.fft.rfft(a, 2 * a.shape[1], axis=1) * np.conj(np.fft.rfft(b, 2 * b.shape[1], axis=1))
    overlap = np.fft.irfft(f.sum(axis=0))
    return float(overlap.max() / np.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-12))


def twins(q, groups, get, closest=400):
    """Pairs of recordings from different groups that are nearest in the description, checked by their correlation over all shifts."""
    assert np.isfinite(q).all()
    q = (q - q.mean(axis=0)) / (q.std(axis=0) + 1e-6)
    s, found = (q ** 2).sum(axis=1), []
    for a in range(0, len(q), 1000):
        d = s[a:a + 1000, None] + s[None] - 2 * q[a:a + 1000] @ q.T
        d[groups[a:a + 1000, None] == groups[None]] = np.inf
        j = d.argmin(axis=1)
        found.append(np.stack([np.arange(a, a + len(j)), j, d[np.arange(len(j)), j]], axis=1))
    f = np.concatenate(found)
    f = f[np.argsort(f[:, 2])][:closest]
    r = np.array([alike(get(int(i)), get(int(j))) for i, j, _ in f])
    assert np.isfinite(f).all() and np.isfinite(r).all()
    return f, r


def control(d):
    """The search finds recordings that were shifted in time and lie in another part."""
    x = load(d.parts["test"][:300], d.array)                         # the search finds a recording that was shifted and lies in another part
    moved = np.stack([np.roll(v, 137 + i, axis=1) for i, v in enumerate(x[:40])])
    f, r = twins(np.concatenate([describe(x), describe(moved)]), np.r_[np.zeros(300), np.ones(40)], lambda i: x[i] if i < 300 else moved[i - 300], 80)
    assert (r > 0.5).sum() == 80, "the search for repeated recordings does not work"


def files(protocol, moved=None):
    """Files listed in a protocol that differ now; moved: folders that were kept under another name."""
    text, bad = protocol.read_text(encoding="utf-8"), []
    print("protocol SHA-256", hashlib.sha256(protocol.read_bytes()).hexdigest(), "frozen", datetime.fromtimestamp(protocol.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"))
    listed = re.findall(r"^\| (\S+) \| ([0-9a-f]{64}) \|$", text, re.M)
    for name, h in listed:
        for a, b in (moved or {}).items():
            name = name.replace(a, b) if name.startswith(a) and (ROOT / name.replace(a, b)).exists() else name
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != h:
            bad.append(name)
    print(f"{len(listed)} files listed in the protocol, different now:", bad or "none")
    return bad


def later(paths, protocol, what):
    """Outputs of closed data have to be younger than the frozen protocol."""
    paths = [q for q in paths if q.exists()]
    early = [q.name for q in paths if q.stat().st_mtime <= protocol.stat().st_mtime]
    assert not early, early
    print(f"{what}: {len(paths)} files, all written after the freezing" + (f", the first at {datetime.fromtimestamp(min(q.stat().st_mtime for q in paths)).strftime('%Y-%m-%d %H:%M:%S')}" if paths else ""))


def first(folder, protocol):
    d = PTBXL()
    control(d)
    p = {k: d.patient[d.parts[k]] for k in ("fit", "test")} | {"A": d.patient[d.parts["fold8"]][d.in_a], "B": d.patient[d.parts["fold8"]][~d.in_a]}
    names = list(p)
    assert all(not set(p[a]) & set(p[b]) for i, a in enumerate(names) for b in names[i + 1:])
    assert all(len(np.unique(p[k])) == len(p[k]) for k in ("A", "B", "test"))
    print("PTB-XL: no patient in two parts, one recording per patient in A, B and test;", {k: len(v) for k, v in p.items()})
    s = pd.read_csv(folder / "selection.csv", dtype={"subject": str}, keep_default_na=False)
    assert not s.subject.duplicated().any() and not set(s.record) & set(s.record_repeat) and not pd.concat([s.record, s.record_repeat]).duplicated().any()
    n = len(pairs(folder, "clean", quiet=True))
    print("MIMIC-IV-ECG: every patient in one pair and one role, no ECG twice;", s.role.value_counts().to_dict(), "; parts of the usable clean pairs", {q: part(n, q).stop - part(n, q).start for q in PARTS})

    X = np.load(folder / "X.npy", mmap_mode="r")
    rows = np.concatenate([d.parts["fit"], d.parts["fold8"], d.parts["test"]])
    group = np.concatenate([np.full(len(d.parts["fit"]), 0), np.where(d.in_a, 1, 2), np.full(len(d.parts["test"]), 3), np.full(len(X), 4)])
    q = np.concatenate([describe(load(rows[a:a + 1000], d.array)) for a in range(0, len(rows), 1000)] + [describe(np.asarray(X[a:a + 1000], np.float32)) for a in range(0, len(X), 1000)])
    get = lambda i: load(rows[[i]], d.array)[0] if i < len(rows) else np.asarray(X[i - len(rows)], np.float32)
    f, r = twins(q, group, get)
    print(f"recordings of different parts, PTB-XL and MIMIC-IV-ECG together ({len(q)}): largest correlation over all shifts among the {len(f)} most similar pairs {r.max():.3f}; above 0.95: {(r > 0.95).sum()}")
    for k in np.argsort(-r)[:5]:
        print(f"   parts {group[int(f[k, 0])]} and {group[int(f[k, 1])]}, distance {f[k, 2]:.2f}, correlation {r[k]:.3f}")
    m = pd.read_csv(folder / "meta.csv")
    at = {v: i for i, v in enumerate(m.record)}
    role = np.full(len(X), "", object)
    for c in ("record", "record_repeat"):
        role[s[c].map(at).values] = s.role.values
    subject = np.full(len(X), "", object)
    for c in ("record", "record_repeat"):
        subject[s[c].map(at).values] = s.subject.values
    ok = m.ok.values.astype(bool) & (np.asarray([np.abs(X[i]).max() for i in range(len(X))]) > 0.05)
    keep = np.flatnonzero(ok)
    f, r = twins(q[len(rows):][keep], pd.factorize(subject[keep])[0], lambda i: np.asarray(X[keep[i]], np.float32))
    print(f"ECGs of different patients of MIMIC-IV-ECG ({len(keep)}): largest correlation over all shifts among the {len(f)} most similar pairs {r.max():.3f}; above 0.95: {(r > 0.95).sum()}")
    for k in np.argsort(-r)[:5]:
        print(f"   roles {role[keep[int(f[k, 0])]]} and {role[keep[int(f[k, 1])]]}, distance {f[k, 2]:.2f}, correlation {r[k]:.3f}")

    files(protocol, {"code/certificate/": "code/certificate_v1/", "results/certificate/": "results/certificate_v1/"})
    later(sorted(folder.glob("confirm_*.npz")), protocol, "outputs on the role `confirm`")


def second(protocol=None):
    from sites import HOME, LEADS, SITES, selection
    d = PTBXL()
    control(d)
    p = {k: d.patient[v] for k, v in d.parts.items() if k != "fold8"} | {"A": d.patient[d.parts["fold8"]][d.in_a], "B": d.patient[d.parts["fold8"]][~d.in_a]}
    closed, rest = ("held", "noted_held"), [k for k in p if k not in ("held", "noted_held")]
    assert not any(set(p[a]) & set(p[b]) for a in closed for b in rest) and all(len(np.unique(p[k])) == len(p[k]) for k in closed)
    print("PTB-XL: no patient of fold 10 in another fold, one recording per patient in each of its two parts;", {k: len(v) for k, v in p.items()}, "; patients in both parts of fold 10:", len(set(p["held"]) & set(p["noted_held"])))
    get, q, group, names = [], [], [], []

    def put(name, rows, read):
        names.append(name)
        group.append(np.full(len(rows), len(names) - 1))
        get.extend((read, int(r)) for r in rows)
        q.extend(describe(read(rows[a:a + 500])) for a in range(0, len(rows), 500))

    own = lambda r: load(np.atleast_1d(r), d.array)
    for k in ("fit", "test", "held", "noted_test", "noted_held"):
        put(k, d.parts[k], own)
    put("A", d.parts["fold8"][d.in_a], own), put("B", d.parts["fold8"][~d.in_a], own)
    for site in SITES:
        s, X = selection(site), np.load(PROCESSED / f"{site}_X.npy", mmap_mode="r")
        assert s.record.is_unique and s.patient.is_unique and s.row.is_unique
        read = lambda r, X=X: np.stack([np.asarray(X[i][LEADS], np.float32) for i in np.atleast_1d(r)])
        for part_ in PARTS:
            put(f"{site} {part_}", s.row.values[s.part.values == part_], read)
        print(f"{site}: {len(s)} recordings, one per patient identifier;", s.part.value_counts()[list(PARTS)].to_dict())
    q, group = np.concatenate(q), np.concatenate(group)
    f, r = twins(q, group, lambda i: get[i][0](get[i][1])[0], 800)
    print(f"recordings of different parts ({len(q)} recordings, {len(names)} parts): largest correlation over all shifts among the {len(f)} most similar pairs {r.max():.3f}; above 0.95: {(r > 0.95).sum()}")
    for k in np.argsort(-r)[: max(8, int((r > 0.95).sum()))]:
        print(f"   {names[group[int(f[k, 0])]]} and {names[group[int(f[k, 1])]]}, distance {f[k, 2]:.2f}, correlation {r[k]:.3f}")
    closed_files = [*OUT.glob("*_s*/arrays/held_*.npz"), *HOME.glob("*/arrays/*.npz")]
    if protocol is None:
        assert not closed_files, "outputs on closed data without a protocol"
        print("no output of a network on fold 10 or on the five hospitals")
    else:
        assert not files(protocol)
        later(closed_files, protocol, "outputs on fold 10 and on the five hospitals")


def repeats(folder, protocol):
    """Second set of natural repeats: other patients than the first set, no ECG of the first set or of PTB-XL in it, outputs younger than the protocol."""
    d, read = PTBXL(), lambda f: pd.read_csv(f / "selection.csv", dtype={"subject": str}, keep_default_na=False)
    control(d)
    a, b, m = read(folder), read(folder / "second"), pd.read_csv(folder / "second" / "meta.csv")
    assert not b.subject.duplicated().any() and not set(a.subject) & set(b.subject)
    assert not pd.concat([b.record, b.record_repeat]).duplicated().any() and not {*a.record, *a.record_repeat} & {*b.record, *b.record_repeat}
    print("second set of repeats: every patient in one pair, none of them in the first set, no ECG twice;", b.role.value_counts().to_dict())
    rows, X, Y = np.concatenate([d.parts[k] for k in ("fit", "fold8", "test")]), np.load(folder / "X.npy", mmap_mode="r"), np.load(folder / "second" / "X.npy", mmap_mode="r")
    take = [lambda i: load(rows[i], d.array), lambda i: np.asarray(X[i], np.float32), lambda i: np.asarray(Y[i], np.float32)]
    sizes = [len(rows), len(X), len(Y)]
    q = np.concatenate([describe(f(np.arange(n)[k:k + 1000])) for f, n in zip(take, sizes) for k in range(0, n, 1000)])
    who = dict(zip([*b.record, *b.record_repeat], [*b.subject, *b.subject]))
    group = np.concatenate([np.zeros(sizes[0] + sizes[1], int), 1 + pd.factorize(m.record.map(who))[0]])
    start = np.cumsum([0, *sizes])
    get = lambda i: (lambda k: take[k](np.array([i - start[k]]))[0])(int(np.searchsorted(start, i, side="right")) - 1)
    f, r = twins(q, group, get)
    print(f"ECGs of the second set against {sizes[0]} recordings of PTB-XL, {sizes[1]} of the first set and other patients of the second: largest correlation over all shifts among the {len(f)} most similar pairs {r.max():.3f}; above 0.95: {(r > 0.95).sum()}")
    told = {**{v: f"first set, {r}" for c in ("record", "record_repeat") for v, r in zip(a[c], a.role)}, **{v: f"second set, {r}" for c in ("record", "record_repeat") for v, r in zip(b[c], b.role)}}
    names = np.concatenate([np.full(sizes[0], "PTB-XL", object), pd.read_csv(folder / "meta.csv").record.map(told).values, m.record.map(told).values])
    for k in np.argsort(-r)[: max(5, int((r > 0.95).sum()))]:
        i, j = (int(v) for v in f[k, :2])
        print(f"   {names[i]} (row {i}) and {names[j]} (row {j}), distance {f[k, 2]:.2f}, correlation {r[k]:.3f}, RMS per lead {np.round(get(i).std(axis=-1), 2).tolist()} and {np.round(get(j).std(axis=-1), 2).tolist()}")
    later(sorted(q for k in ("warning", "several", "apart") for q in folder.glob(f"{k}_*.npz")), protocol, "outputs on the second set of repeats")


if __name__ == "__main__":
    {"first": first, "second": second, "repeats": repeats}[sys.argv[1]](*[Path(q) for q in sys.argv[2:]])
