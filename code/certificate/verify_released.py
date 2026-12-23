"""Shares and errors of every rule from the released statements alone, compared with the stored tables. Needs numpy and pandas, none of the raw recordings and none of the other scripts.
Usage: verify_released.py <results/certificate>        prints one line per file; exit code 1 if a number differs by more than 1e-9
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, worst, files = Path(sys.argv[1]), 0.0, 0
for path in sorted((root / "released" / "statements").glob("*.npz")):
    z, (name, seed) = np.load(path), re.match(r"(.+)_cnn_s(\d)$", path.stem).groups()
    table = {"ptbxl_fold9": root / f"cnn_s{seed}" / "artefacts.csv", "ptbxl_fold10": root / f"cnn_s{seed}" / "held_artefacts.csv", "mimic_clean": root / "natural" / f"injected_cnn_s{seed}_site.csv"}.get(name, root / "sites" / name / f"artefacts_cnn_s{seed}.csv")
    role = name[6:] if name.startswith("mimic_") and name != "mimic_clean" else None
    if role:                                                        # tables of the final version; <role>_cnn_s*_site.csv belongs to the first frozen test
        table = root / "natural" / {"develop": f"develop_cnn_s{seed}_site.csv", "confirm": "agreement_confirm_cnn_table.csv", "warning": "unknown_cnn_table.csv", "several": "unknown_cnn_table.csv"}.get(role, f"assumption_cnn_s{seed}_methods.csv")
    d, rows = z["decision"], []
    for kind in z["kinds"]:
        for rule, q in zip(z["rules"], z[f"stated_{kind}"]):
            p, n = q > 0, q < 0
            rows.append(dict(artefact=kind, method=str(rule), certified_positive=(p & d).sum() / d.sum(), certified_negative=(n & ~d).sum() / (~d).sum(), wrong_positive=(p & ~d).any(axis=1).mean(), wrong_negative=(n & d).any(axis=1).mean()))
    t, files = pd.DataFrame(rows), files + 1
    text = f"{path.stem}: {d.shape[0]} recordings, {d.sum()} positive decisions, certificate states {t[t.method == 'certificate'].certified_positive.mean():.3f} and {t[t.method == 'certificate'].certified_negative.mean():.3f}"
    if table.exists():
        s = pd.read_csv(table)
        s = s[s.calibration == "reader of the site"] if "calibration" in s else s
        s = s[s.seed == int(seed)] if "seed" in s else s
        for column, value in (("condition", role), ("role", role), ("group", "all")):
            s = s[s[column] == value] if column in s else s
        s = s if "artefact" in s else s.assign(artefact="clean")
        s = s.assign(method=s.method.replace({"electrode named by the cart": "electrode known"}))
        m = t.merge(s, on=["artefact", "method"], suffixes=("", "_table"))
        if m.empty:
            print(text)
            continue
        gap = max(np.abs(m[c] - m[f"{c}_table"]).max() for c in ("certified_positive", "certified_negative", "wrong_positive", "wrong_negative") if f"{c}_table" in m)
        worst, text = max(worst, gap), text + f"; {len(m)} rows of {table.name} compared, largest difference {gap:.1e}"
    print(text)
print(f"{files} files, largest difference {worst:.1e}")
sys.exit(int(worst > 1e-9))
