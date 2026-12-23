"""How often the assumption of one disturbed electrode can hold: kinds of quality statements in MIMIC-IV-ECG 1.0, all ECGs, from the text of the cart alone. Reads the table row by row.
Usage: statements.py <folder with machine_measurements.csv>        writes results/certificate/natural/statements.csv and phrases.csv
"""
import csv
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

from recordings import OUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "novelty"))
from mimic_pairs import OTHER, QUALITY, electrodes, leads  # noqa: E402

hit = lru_cache(maxsize=None)(lambda s: bool(QUALITY.search(s)))


@lru_cache(maxsize=None)
def kind(row):
    """Kind of a set of statements as in mimic_pairs.read, with the number of electrodes that explain the named leads."""
    named = set().union(*(leads(s) for s in row))
    other = next((k for k, r in OTHER if any(r.search(s) for s in row)), None)
    if other:
        return other
    if not named:
        return "warning, no lead named"
    n = len(electrodes(named))
    return "one electrode explains the named leads" if n == 1 else "two electrodes" if n == 2 else "three or more electrodes"


def main():
    n, count, phrase = 0, Counter(), Counter()
    with open(Path(sys.argv[1]) / "machine_measurements.csv", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        head = next(r)
        cols = [i for i, c in enumerate(head) if c.startswith("report_")]
        for row in r:
            n += 1
            q = tuple(row[i] for i in cols if row[i] and hit(row[i]))
            if q:
                count[kind(q)] += 1
                phrase.update({p for s in q for p in {m.group(0).lower() for m in QUALITY.finditer(s)}})
    d = sum(count.values())
    t = pd.DataFrame([dict(kind=k, ecgs=v, share_of_flagged=v / d, share_of_all=v / n) for k, v in count.most_common()])
    t.to_csv(OUT / "natural" / "statements.csv", index=False)
    p = pd.DataFrame([dict(phrase=k, ecgs=v) for k, v in phrase.most_common()])
    p.to_csv(OUT / "natural" / "phrases.csv", index=False)
    print(f"{n:,} ECGs, {d:,} with a statement on the quality\n" + t.round(4).to_string(index=False) + "\n\n" + p.to_string(index=False))


if __name__ == "__main__":
    main()
