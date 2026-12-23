"""T3.2, natural repeats: which ECGs of MIMIC-IV-ECG 1.0 were disturbed at a named lead and repeated within minutes?

Reads machine_measurements.csv (statements of the cart, no waveform). A statement on signal quality marks an ECG as disturbed; the
leads it names are translated into the smallest set of electrodes that explains them. A pair is a disturbed ECG and an ECG of the same
patient without any quality statement at most --minutes earlier or later. Only counts are printed.
Usage: mimic_pairs.py <folder with the two tables>        mimic_pairs.py --test
"""
import argparse
import io
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LIMB = {"RA": {"I", "II", "aVR", "aVL", "aVF"}, "LA": {"I", "III", "aVR", "aVL", "aVF"}, "LL": {"II", "III", "aVR", "aVL", "aVF"}}
STRONG = {"RA": {"I", "II", "aVR"}, "LA": {"I", "III", "aVL"}, "LL": {"II", "III", "aVF"}}
# vocabulary taken from the table itself (2381 statements in the first 117,000 rows read, 2026-12-23)
QUALITY = re.compile(r"unsuitable for analysis|faulty|artifact|data quality|lead reversal|sequence error|please repeat|missing|not used for morphology"
                     r"|external noise|unsatisfactory|available leads|poor quality|misplac", re.I)
LEAD = r"(?:aV[RLF]|V[1-6]|I{1,3})"
LIST = rf"({LEAD}(?:\s*(?:,|-|/|and|&|\s)\s*{LEAD})*)"
NAMED = [re.compile(q, re.I) for q in (rf"unsuitable for analysis\s*:?\s*{LIST}", rf"faulty\s+{LIST}", rf"missing lead\(?s?\)?\s*:?\s*{LIST}",
                                       rf"lead\(?s?\)?\s+{LIST}\s+(?:was|were) not used")]
OTHER = [("arm lead reversal", re.compile(r"arm lead reversal", re.I)), ("limb lead reversal", re.compile(r"limb lead reversal", re.I)),
         ("precordial sequence", re.compile(r"sequence error", re.I)), ("whole recording", re.compile(r"please repeat|unsatisfactory|all 12 leads", re.I))]
TOKEN = re.compile(r"(aV[RLF]|V[1-6]|III|II|I)(?:\s*-\s*(V[1-6]))?", re.I)
CANON = {q.lower(): q for q in LEADS}


def leads(statement):
    out = set()
    for block in [q for r in NAMED for q in r.findall(statement)]:
        for a, b in TOKEN.findall(block):
            a = CANON[a.lower()]
            out |= set(LEADS[LEADS.index(a): LEADS.index(CANON[b.lower()]) + 1]) if b else {a}
    return out


def electrodes(named):
    """Smallest set of electrodes explaining the named leads; None if no lead is named."""
    if not named:
        return None
    limb, chest = {q for q in named if not q.startswith("V")}, {q for q in named if q.startswith("V")}
    best = []
    if limb:
        for r in (1, 2, 3):
            fits = [c for c in itertools.combinations(LIMB, r) if limb <= set().union(*(LIMB[e] for e in c))]
            if fits:
                best = list(max(fits, key=lambda c: len(limb & set().union(*(STRONG[e] for e in c)))))
                break
    return tuple(best + sorted(chest))


def read(source):
    """One row per ECG: identifiers, time, quality statements, named leads, electrodes, kind of statement. The statements are tested once per distinct text."""
    keep = ("subject_id", "study_id", "cart_id", "ecg_time")
    t = pd.read_csv(source, dtype=str, usecols=lambda c: c in keep or c.startswith("report_"))
    rep = [c for c in t.columns if c.startswith("report_")]
    t["time"] = pd.to_datetime(t.ecg_time, errors="coerce")
    hit = np.zeros(len(t), bool)
    for c in rep:
        t[c] = t[c].astype("category")
        flag = np.array([bool(QUALITY.search(str(s))) for s in t[c].cat.categories] + [False])       # code -1, no statement, reads the last entry
        hit |= flag[t[c].cat.codes.to_numpy()]
    q = [[] for _ in range(len(t))]
    where = np.flatnonzero(hit)
    text = t.loc[hit, rep].astype(object).where(t.loc[hit, rep].notna(), "").to_numpy()
    for i, row in zip(where, text):
        q[i] = [s for s in row if s and QUALITY.search(s)]
    named = [set().union(*(leads(s) for s in row)) if row else set() for row in q]
    t["quality"] = [" | ".join(s) for s in q]
    t["electrodes"] = [electrodes(s) for s in named]
    t["leads"] = [",".join(q for q in LEADS if q in s) for s in named]
    t["kind"] = [next((k for k, r in OTHER if any(r.search(s) for s in row)), "leads named" if n else "quality warning") if row else "" for row, n in zip(q, named)]
    return t.drop(columns=rep)


def pairs(t, minutes):
    t = t.dropna(subset=["time"]).sort_values(["subject_id", "time"]).reset_index(drop=True)
    clean = t.quality == ""
    out = []
    for step in (1, -1):
        for lag in range(1, 6):
            o = t.shift(-step * lag)
            same = o.subject_id == t.subject_id
            gap = (o.time - t.time).dt.total_seconds().abs() / 60
            ok = same & (gap <= minutes) & ~clean & (o.quality == "")
            out.append(pd.DataFrame(dict(noisy=t.study_id[ok], repeat=o.study_id[ok], subject=t.subject_id[ok], gap=gap[ok], after=step == 1, electrodes=t.electrodes[ok], kind=t.kind[ok], leads=t.leads[ok])))
    p = pd.concat(out).sort_values(["noisy", "gap"])
    return p.drop_duplicates("noisy")


def report(t):
    n = len(t)
    d = t.quality != ""
    print(f"{n} ECGs of {t.subject_id.nunique()} patients; with a quality statement {d.sum()} ({100 * d.mean():.1f} %), lead named {t.electrodes.notna().sum()}")
    print("kind of statement:", t.kind[d].value_counts().to_dict())
    only = t[t.kind == "leads named"]
    print("leads named, most frequent combinations:", only.leads.value_counts().head(20).to_dict())
    size = only.electrodes.map(len)
    print("electrodes needed to explain the named leads:", size.value_counts().sort_index().to_dict())
    top = t.quality[d].str.split(" | ", regex=False).explode().str.replace(r"(aV[RLF]|V[1-6]|\bI{1,3}\b)", "*", regex=True).value_counts().head(25)
    print("most frequent statements (leads replaced by *):\n" + top.to_string())
    for m in (5, 10, 30, 60):
        p = pairs(t, m)
        one = (p.kind == "leads named") & p.electrodes.map(lambda e: e is not None and len(e) == 1)
        print(f"within {m:>2} min: {len(p)} disturbed ECGs with a clean repeat, {p.subject.nunique()} patients; one electrode named {one.sum()} "
              f"({p.subject[one].nunique()} patients); repeat afterwards {100 * p.after.mean() if len(p) else 0:.0f} %; "
              f"by kind {p.kind.value_counts().to_dict()}; one electrode: {p.electrodes[one].map(lambda e: e[0]).value_counts().to_dict()}")
    c = t[~d].dropna(subset=["time"]).sort_values(["subject_id", "time"])
    g = c.groupby("subject_id").time.diff().dt.total_seconds() / 60
    print("clean pairs for the test-retest reference: " + ", ".join(f"{(g <= m).sum()} within {m} min" for m in (5, 10, 30, 60)))


def _test():
    csv = """subject_id,study_id,cart_id,ecg_time,report_0,report_1,report_2
1,11,5,2150-01-01 10:00:00,Sinus rhythm,Lead(s) unsuitable for analysis: V4,
1,12,5,2150-01-01 10:03:00,Sinus rhythm,Normal ECG,
2,21,5,2150-01-01 10:00:00,Sinus rhythm,,
2,22,5,2150-01-01 10:40:00,Possible faulty V2 - omitted from analysis,"LEAD(S) UNSUITABLE FOR ANALYSIS: V3-V5",
3,31,5,2150-01-01 10:00:00,"Partial missing lead(s): I,II,aVR V1",,
3,32,5,2150-01-01 10:08:00,Atrial fibrillation,,
4,41,5,2150-01-01 10:00:00,--- Warning: Data quality may affect interpretation ---,,
4,42,5,2150-01-01 10:01:00,Sinus tachycardia,Low QRS voltages in precordial leads,
5,51,5,2150-01-01 10:01:00,"--- Suspect arm lead reversal - only aVF, V1-V6 analyzed ---",,
"""
    t = read(io.StringIO(csv))
    e = dict(zip(t.study_id, t.electrodes))
    assert e["11"] == ("V4",) and e["12"] is None and e["22"] == ("V2", "V3", "V4", "V5") and e["31"] == ("RA", "V1") and e["41"] is None and e["51"] is None, e
    assert dict(zip(t.study_id, t.kind))["51"] == "arm lead reversal"
    p = pairs(t, 10)
    assert set(p.noisy) == {"11", "31", "41"} and len(pairs(t, 60)) == 4
    report(t)
    print("test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        _test()
    else:
        report(read(Path(a.folder) / "machine_measurements.csv"))
