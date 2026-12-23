"""T3.2, second set of natural repeats: patients of MIMIC-IV-ECG 1.0 that gave no pair to the first set (selection.csv).

  warning   the cart warns about the quality of the ECG but names no lead: the electrode is unknown, the case the certificate is made for
  several   the named leads need more than one electrode: outside the assumption
  apart     two consecutive ECGs without any quality statement, 11 to 60 min apart: natural variation at the longer gaps, the first set has it up to 10 min
Pairs of the first two roles are at most 60 min apart, nearest clean ECG, one pair per patient. Files: <folder>/second/selection.csv; download and preparation as for the first set:
mimic_download.py <folder>/second, mimic_records.py prepare <folder>/second.
Usage: mimic_second.py <folder> [--apart 300]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mimic_pairs import pairs
from mimic_records import RECORD_BYTES, clean_pairs, path, statements


def select(t, used, n_apart, seed=20261224):
    rng, p, parts = np.random.default_rng(seed), pairs(t, 60), []
    many = (p.kind == "leads named") & p.electrodes.map(lambda e: e is not None and len(e) > 1)
    used = set(used)
    for role, mask in (("warning", p.kind == "quality warning"), ("several", many)):
        q = p[mask & ~p.subject.isin(used)].sort_values(["gap", "noisy"]).drop_duplicates("subject")
        used |= set(q.subject)
        parts.append(q.assign(role=role))
    c = clean_pairs(t, 60)
    c = c[(c.gap > 10) & ~c.subject.isin(used)].sort_values(["subject", "noisy"])
    c = c.iloc[rng.permutation(len(c))].drop_duplicates("subject")
    available, c = len(c), c.head(n_apart).assign(role="apart")
    turn = rng.random(len(c)) > pd.concat(parts).after.mean()       # a clean ECG precedes the disturbed one in some pairs: the same share of exchanged pairs here
    c.loc[turn, ["noisy", "repeat"]] = c.loc[turn, ["repeat", "noisy"]].values
    c["after"] = ~turn
    s = pd.concat([*parts, c]).reset_index(drop=True)
    s["pair"], s["electrode"], s["needed"] = np.arange(len(s)), "", [len(e) if e else 0 for e in s.electrodes]
    assert s.subject.is_unique and not set(s.noisy) & set(s["repeat"])
    s["record"], s["record_repeat"] = [path(a, b) for a, b in zip(s.subject, s.noisy)], [path(a, b) for a, b in zip(s.subject, s["repeat"])]
    return s[["pair", "role", "subject", "record", "record_repeat", "gap", "after", "electrode", "leads", "kind", "needed"]], available


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--apart", type=int, default=300)
    a = ap.parse_args()
    t = statements(a.folder)
    first = pd.read_csv(a.folder / "selection.csv").subject.astype(str)
    t["subject_id"] = t.subject_id.astype(str)
    assert first.isin(t.subject_id).all()
    s, available = select(t, first, a.apart)
    assert not set(s.subject) & set(first)
    (a.folder / "second").mkdir(exist_ok=True)
    s.to_csv(a.folder / "second" / "selection.csv", index=False)
    print(s.groupby("role", sort=False).agg(pairs=("pair", "size"), gap_median=("gap", "median"), within_10_min=("gap", lambda q: int((q <= 10).sum())), repeat_afterwards=("after", "mean")).round(2).to_string())
    print("electrodes needed, role several:", s.needed[s.role == "several"].value_counts().sort_index().to_dict(), "; clean pairs 11 to 60 min apart available:", available)
    print(f"records {2 * len(s)}, download {2 * len(s) * RECORD_BYTES / 1e6:.0f} MB")
