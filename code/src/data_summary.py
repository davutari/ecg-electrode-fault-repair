"""Step 22: description of the test data (no model).

For PTB-XL (folds 1-7, 8, 9 and the held-out fold 10), the random samples of 6000 records of the four external databases that every
external test used (repair_noise_seeds.py: numpy default_rng(0), without replacement) and the sample of 6000 SPH
records, one per patient, of the test with several faulty electrodes (sph_test.py): records, age, share of female
records, scored labels, and the prevalence of the 21 labels.
Ages of 300 in PTB-XL mark patients older than 89 years; they are counted as 90 for the quartiles.
Writes results/data_summary.csv and results/label_prevalence.csv.
"""
import numpy as np
import pandas as pd

from config import PROCESSED, RESULTS

EXTERNAL = {"georgia": "Georgia", "chapman_shaoxing": "Chapman-Shaoxing", "ningbo": "Ningbo", "cpsc_2018": "CPSC 2018"}


def main():
    meta = pd.read_parquet(PROCESSED / "ptbxl_meta.parquet")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    sets = {"PTB-XL folds 1-7 (fitting)": meta[fold <= 7], "PTB-XL fold 8 (thresholds)": meta[fold == 8],
            "PTB-XL fold 9 (test)": meta[fold == 9], "PTB-XL fold 10 (held-out test)": meta[fold == 10]}
    totals = {"PTB-XL folds 1-7 (fitting)": len(meta), "PTB-XL fold 8 (thresholds)": len(meta),
              "PTB-XL fold 9 (test)": len(meta), "PTB-XL fold 10 (held-out test)": len(meta)}
    for src, name in EXTERNAL.items():
        ext = pd.read_parquet(PROCESSED / f"{src}_meta.parquet")
        idx = np.arange(len(ext))
        if len(idx) > 6000:
            idx = np.sort(np.random.default_rng(0).choice(idx, 6000, replace=False))
        sets[name], totals[name] = ext.iloc[idx], len(ext)
    from sph_test import sph_sample                          # SPH: one recording per patient, as sph_test.py
    sets["SPH"], totals["SPH"] = sph_sample()[0], len(pd.read_parquet(PROCESSED / "sph_meta.parquet"))
    rows, prev = [], {}
    for name, m in sets.items():
        age = m.age.where(m.age < 300, 90).dropna()
        rows.append({"data set": name, "records in database": totals[name], "records used": len(m),
                     "patients": m.patient.nunique() if m.patient.notna().any() else np.nan,
                     "age median": age.median(), "age q25": age.quantile(0.25), "age q75": age.quantile(0.75),
                     "female share": (m.sex == "Female").mean(), "sex missing": m.sex.isna().mean(),
                     "fs original": ", ".join(str(int(v)) for v in sorted(m.fs_original.dropna().unique())),
                     "labels with >= 10 positives": int((m[classes].sum(axis=0) >= 10).sum())})
        prev[name] = m[classes].mean(axis=0)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "data_summary.csv", index=False)
    p = pd.DataFrame(prev)
    p.index.name = "label"
    p.to_csv(RESULTS / "label_prevalence.csv")
    print(d.to_string(index=False))
    print((100 * p).round(1).to_string())


if __name__ == "__main__":
    main()
