"""Step 19: where the gain comes from, by diagnostic label and by sex.

Test faults of the main table (front_end.FrontEnd.final_faults): clean records and recorded electrode-motion noise on
one random electrode at -6 and 0 dB, PTB-XL fold 9, seeds 0-2.
  per_label.csv  AUC of every scored label: augmented classifier on clean records, augmented classifier and front end
                 on faulty records (mean over seeds).
  sex_strata.csv macro AUC within female and within male records (labels with at least 10 positive records in the
                 group), augmented against front end, gain with a paired bootstrap over the records of the group.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import RESULTS
from front_end import SEEDS, FrontEnd, paired_gain
from repair_noise_seeds import macro_auc


def main():
    fe = FrontEnd()
    names = [c for c, kp in zip(fe.classes, fe.keep) if kp]
    prob = {}
    for cond in (("clean", None, 0), ("em", -6, 1), ("em", 0, 1)):
        y = fe.final_faults(*cond)
        base, rep = [], []
        for s in SEEDS:
            base.append(fe.classify(s, y))
            rep.append(fe.classify(s, fe.soft_repair(s, y)[0]) if cond[0] != "clean" else base[-1])
        prob[cond[:2]] = (base, rep)

    rows = []
    for j, name in enumerate(names):
        pos = int(fe.labels[:, j].sum())
        auc = lambda plist: np.mean([roc_auc_score(fe.labels[:, j], p[:, j]) for p in plist])
        rows.append({"label": name, "positives": pos, "clean": auc(prob[("clean", None)][0]),
                     "em_-6_augmented": auc(prob[("em", -6)][0]), "em_-6_front_end": auc(prob[("em", -6)][1]),
                     "em_0_augmented": auc(prob[("em", 0)][0]), "em_0_front_end": auc(prob[("em", 0)][1])})
    pl = pd.DataFrame(rows)
    pl.to_csv(RESULTS / "per_label.csv", index=False)
    print(pl.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

    sex = fe.val_meta.sex.values
    out = []
    for group in ("Female", "Male"):
        idx = np.flatnonzero(sex == group)
        keep = fe.labels[idx].sum(axis=0) >= 10
        lab = fe.labels[idx][:, keep]
        boot = np.random.default_rng(0).integers(0, len(idx), (1000, len(idx)))
        for cond, (base, rep) in prob.items():
            b = [p[idx][:, keep] for p in base]
            r = [p[idx][:, keep] for p in rep]
            gain, lo, hi = paired_gain(lab, r, b, boot)
            out.append({"sex": group, "records": len(idx), "labels": int(keep.sum()), "noise": cond[0],
                        "snr_db": cond[1], "augmented": np.mean([macro_auc(lab, p) for p in b]),
                        "front_end": np.mean([macro_auc(lab, p) for p in r]), "gain": gain, "gain_lo": lo,
                        "gain_hi": hi})
            print(out[-1], flush=True)
    d = pd.DataFrame(out)
    d.to_csv(RESULTS / "sex_strata.csv", index=False)
    print("FINAL TABLE")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
