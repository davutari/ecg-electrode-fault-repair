"""T3.2, natural repeats: selection and preparation of records of MIMIC-IV-ECG 1.0.

select   machine_measurements.csv -> selection.csv (record, role, pair, patient, gap, named electrode); no waveform is needed
prepare  downloaded records -> X.npy (8 independent leads, float16, mV, 100 Hz, 10 s, 0.5-40 Hz, the preparation of PTB-XL) and meta.csv
test     function test with synthetic files in a temporary folder

Roles. Patients never occur in two roles, and every patient gives one pair.
  confirm   one electrode named by the cart, clean ECG of the same patient at most 10 min apart: locked until the protocol is frozen
  develop   the same with a gap of 10 to 60 min
  whole     statement on the whole recording, at most 10 min: outside the assumption of one electrode
  reversal  suspected arm lead reversal, at most 10 min: outside the assumption
  clean     two consecutive ECGs without any quality statement, at most 10 min apart: reader, scale, critical values and clean reference;
            the order of the two is exchanged as often as a clean ECG precedes the disturbed one in the role confirm
Usage: mimic_records.py select <folder> [--clean 4000] [--whole 300]      mimic_records.py prepare <folder>      mimic_records.py test
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "release" / "code" / "prep"))
from mimic_pairs import pairs, read  # noqa: E402

RECORD_BYTES = 120_000 + 626                                       # one record on the server (HEAD request, 2026-12-23)


def path(subject, study):
    return f"files/p{subject[:4]}/p{subject}/s{study}/{study}"


def clean_pairs(t, minutes):
    """Consecutive ECGs of a patient without quality statement; both orders of time are kept as recorded."""
    c = t[t.quality == ""].dropna(subset=["time"]).sort_values(["subject_id", "time"])
    o = c.shift(-1)
    gap = (o.time - c.time).dt.total_seconds() / 60
    ok = (o.subject_id == c.subject_id) & (gap <= minutes) & (gap > 0)
    return pd.DataFrame(dict(noisy=c.study_id[ok], repeat=o.study_id[ok], subject=c.subject_id[ok], gap=gap[ok], after=True, electrodes=None, kind="", leads=""))


def statements(folder):
    """Parsed table; the parquet copy only saves time."""
    f = Path(folder) / "statements.parquet"
    if not f.exists():
        t = read(Path(folder) / "machine_measurements.csv")
        t["electrodes"] = [",".join(e) if e else "" for e in t.electrodes]
        t.to_parquet(f)
    t = pd.read_parquet(f)
    t["electrodes"] = [tuple(e.split(",")) if e else None for e in t.electrodes]
    return t


def select(t, n_clean, n_whole=300, seed=20261223):
    rng = np.random.default_rng(seed)
    p = pairs(t, 60)
    one = (p.kind == "leads named") & p.electrodes.map(lambda e: e is not None and len(e) == 1)
    parts, used = [], set()
    for role, mask in (("confirm", one & (p.gap <= 10)), ("develop", one & (p.gap > 10)),
                       ("whole", (p.kind == "whole recording") & (p.gap <= 10)), ("reversal", (p.kind == "arm lead reversal") & (p.gap <= 10))):
        q = p[mask & ~p.subject.isin(used)].sort_values(["gap", "noisy"]).drop_duplicates("subject")
        used |= set(q.subject)
        if role == "whole" and len(q) > n_whole:
            q = q.iloc[np.sort(rng.permutation(len(q))[:n_whole])]
        parts.append(q.assign(role=role))
    c = clean_pairs(t, 10)
    c = c[~c.subject.isin(used)].sort_values(["subject", "noisy"])
    c = c.iloc[rng.permutation(len(c))].drop_duplicates("subject")
    available = len(c)
    c = c.head(n_clean).assign(role="clean")
    turn = rng.random(len(c)) > parts[0].after.mean()
    c.loc[turn, ["noisy", "repeat"]] = c.loc[turn, ["repeat", "noisy"]].values
    c["after"] = ~turn
    parts.append(c)
    s = pd.concat(parts).reset_index(drop=True)
    s["electrode"] = [e[0] if r in ("confirm", "develop") else "" for e, r in zip(s.electrodes, s.role)]
    s["pair"] = np.arange(len(s))
    assert s.subject.is_unique and not set(s.noisy) & set(s["repeat"])
    s["record"], s["record_repeat"] = [path(a, b) for a, b in zip(s.subject, s.noisy)], [path(a, b) for a, b in zip(s.subject, s["repeat"])]
    return s[["pair", "role", "subject", "record", "record_repeat", "gap", "after", "electrode", "leads", "kind"]], available


def report(s, available):
    for r, g in s.groupby("role", sort=False):
        print(f"{r:<9} {len(g):>5} pairs, gap in min, quartiles {g.gap.quantile([0.25, 0.5, 0.75]).tolist()}, same minute {(g.gap == 0).sum()}, repeat afterwards {100 * g.after.mean():.0f} %"
              + (f", electrode {g.electrode.value_counts().to_dict()}" if r in ("confirm", "develop") else ""))
    print(f"clean pairs available, one per patient of no other role: {available}")
    print(f"records {2 * len(s)}, download {2 * len(s) * RECORD_BYTES / 1e6:.0f} MB")


def one_record(base):
    import wfdb
    from preprocess import standardise
    r = wfdb.rdrecord(str(base))
    lost = np.isnan(r.p_signal).mean(axis=0)
    x = standardise(r.p_signal, r.fs, r.sig_name)
    names = [n.upper() for n in r.sig_name]
    order = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    flat = [float(np.nanstd(r.p_signal[:, names.index(q)])) for q in order]
    return (None if x is None else x[[0, 1, 6, 7, 8, 9, 10, 11]].astype(np.float16)), r.fs, len(r.p_signal), float(lost.max()), flat


def prepare(folder):
    folder = Path(folder)
    s = pd.read_csv(folder / "selection.csv", dtype={"subject": str})
    names = pd.unique(pd.concat([s.record, s.record_repeat]))
    x, rows = np.zeros((len(names), 8, 1000), np.float16), []
    for i, n in enumerate(names):
        try:
            y, fs, length, lost, spread = one_record(folder / n)
        except Exception as e:                                     # a missing or damaged file is listed, never skipped silently
            rows.append(dict(record=n, ok=False, note=type(e).__name__))
            continue
        ok = y is not None
        if ok:
            x[i] = y
        rows.append(dict(record=n, ok=ok, note="" if ok else "lead missing or too short", fs=fs, length=length, lost=lost, **{f"sd_{k}": v for k, v in enumerate(spread)}))
        if i % 1000 == 999:
            print(f"{i + 1}/{len(names)}", flush=True)
    m = pd.DataFrame(rows)
    np.save(folder / "X.npy", x)
    m.to_csv(folder / "meta.csv", index=False)
    print(f"{len(m)} records, usable {m.ok.sum()}; not usable: {m[~m.ok].note.value_counts().to_dict()}; sampling rate {m.fs.value_counts().to_dict()}, "
          f"length {m.length.value_counts().head(3).to_dict()}, records with lost samples {(m.lost > 0).sum()}")


def _test():
    import io
    import wfdb
    from preprocess import standardise
    order = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]             # order used by MIMIC-IV-ECG
    rng = np.random.default_rng(0)
    head = "subject_id,study_id,cart_id,ecg_time,report_0,report_1\n"
    rows = ["10000001,40000001,5,2150-01-01 10:00:00,Sinus rhythm,Lead(s) unsuitable for analysis: V4", "10000001,40000002,5,2150-01-01 10:03:00,Sinus rhythm,",
            "10000002,40000003,5,2150-01-01 10:00:00,Possible faulty V2 - omitted from analysis,", "10000002,40000004,5,2150-01-01 10:30:00,Sinus rhythm,",
            "10000003,40000005,5,2150-01-01 10:00:00,Sinus rhythm,", "10000003,40000006,5,2150-01-01 10:05:00,Sinus rhythm,",
            "10000004,40000007,5,2150-01-01 10:00:00,--- Recording unsuitable for analysis - please repeat ---,", "10000004,40000008,5,2150-01-01 10:01:00,Sinus rhythm,"]
    t = read(io.StringIO(head + "\n".join(rows) + "\n"))
    s, available = select(t, 10)
    assert s.role.tolist() == ["confirm", "develop", "whole", "clean"] and available == 1 and s.electrode.tolist() == ["V4", "V2", "", ""], s
    assert s.record[0] == "files/p1000/p10000001/s40000001/40000001"
    report(s, available)
    with tempfile.TemporaryDirectory() as d:
        d, truth = Path(d), {}
        s.to_csv(d / "selection.csv", index=False)
        for n in pd.concat([s.record, s.record_repeat]):
            sig = np.cumsum(rng.normal(0, 0.02, (5000, 12)), axis=0)
            sig -= sig.mean(axis=0)
            f = d / n
            f.parent.mkdir(parents=True)
            wfdb.wrsamp(f.name, fs=500, units=["mV"] * 12, sig_name=order, p_signal=sig, fmt=["16"] * 12, adc_gain=[200.0] * 12, baseline=[0] * 12, write_dir=str(f.parent))
            truth[n] = standardise(np.round(sig * 200) / 200, 500, order)
        prepare(d)
        x, m = np.load(d / "X.npy"), pd.read_csv(d / "meta.csv")
        for i, n in enumerate(m.record):
            assert np.abs(x[i].astype(np.float32) - truth[n][[0, 1, 6, 7, 8, 9, 10, 11]]).max() < 2e-3, n
        (d / (s.record[0] + ".dat")).unlink()
        prepare(d)
        assert (~pd.read_csv(d / "meta.csv").ok).sum() == 1
    print("test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "prepare", "test"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--clean", type=int, default=4000)
    ap.add_argument("--whole", type=int, default=300)
    a = ap.parse_args()
    if a.step == "test":
        _test()
    elif a.step == "prepare":
        prepare(a.folder)
    else:
        sel, n = select(statements(a.folder), a.clean, a.whole)
        sel.to_csv(Path(a.folder) / "selection.csv", index=False)
        report(sel, n)
