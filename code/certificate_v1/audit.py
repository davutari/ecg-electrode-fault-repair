"""Leakage audit: patients and recordings in more than one part, recordings that occur twice (also shifted in time), files of the frozen protocol, order of freezing and scoring.

Usage: audit.py <MIMIC folder> <frozen protocol>        prints every check with its numbers; stops at the first violation
"""
import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from natural import PARTS, pairs, part
from recordings import OUT, PTBXL, load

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


def main():
    folder, protocol = Path(sys.argv[1]), Path(sys.argv[2])
    d = PTBXL()
    x = load(d.parts["test"][:300], d.array)                         # the search finds a recording that was shifted and lies in another part
    moved = np.stack([np.roll(v, 137 + i, axis=1) for i, v in enumerate(x[:40])])
    f, r = twins(np.concatenate([describe(x), describe(moved)]), np.r_[np.zeros(300), np.ones(40)], lambda i: x[i] if i < 300 else moved[i - 300], 80)
    assert (r > 0.5).sum() == 80, "the search for repeated recordings does not work"
    p = {k: d.patient[v] for k, v in d.parts.items() if k != "fold8"} | {"A": d.patient[d.parts["fold8"]][d.in_a], "B": d.patient[d.parts["fold8"]][~d.in_a]}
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

    text = protocol.read_text(encoding="utf-8")
    print("protocol SHA-256", hashlib.sha256(protocol.read_bytes()).hexdigest(), "frozen", datetime.fromtimestamp(protocol.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"))
    changed = [name for name, h in re.findall(r"^\| (\S+) \| ([0-9a-f]{64}) \|$", text, re.M) if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != h]
    print("files listed in the protocol that differ now:", changed or "none")
    when = {q.name: datetime.fromtimestamp(q.stat().st_mtime).strftime("%H:%M:%S") for q in sorted(folder.glob("confirm_*.npz"))}
    assert all(q.stat().st_mtime > protocol.stat().st_mtime for q in folder.glob("confirm_*.npz"))
    print("outputs on the role `confirm` were computed after the freezing:", when)


if __name__ == "__main__":
    main()
