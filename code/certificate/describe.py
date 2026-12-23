"""Natural repeats, description around the certificate; nothing here selects anything.

1  outputs of the unchanged classifier against the statements of the cart on clean ECGs, AUC per label
2  natural variation: findings that differ between two undisturbed ECGs by time gap, and between the disturbed ECG and its repeat
3  fault decoder on real disturbances: detections at 5 % alarms on clean ECGs, agreement with the electrode named by the cart
4  the hypothesis of the named electrode uses only views that the artefact does not reach: refuted against the repeat as often as on clean pairs, if the assumptions hold
5  certificate: open decisions, electrode list, decisions that the disturbance changed, comparison at equal share and with equal labels
6  per named electrode, visible and other disturbances, per gap and per label
Usage: describe.py <folder> --role develop --reader site      the role confirm needs --protocol <file>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from artefacts import KINDS
from geometry import ELECTRODES
from methods import row
from natural import GAPS, OUT, pairs, read, sealed
from recordings import PTBXL

SHOW = ["certified_positive", "certified_negative", "wrong_positive", "wrong_negative", "contradicted", "missed", "complete"]


def differ(a, b):
    """Findings of the first ECG that the second does not show; findings of the second that the first does not show."""
    return f"{(a & ~b).sum() / a.sum():.3f}, missed {(~a & b).sum() / b.sum():.3f}, findings per ECG {b.sum(axis=1).mean():.2f}, ECGs with any different decision {(a != b).any(axis=1).mean():.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--role", default="develop")
    ap.add_argument("--arch", default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reader", default="site")
    ap.add_argument("--protocol")
    a = ap.parse_args()
    sealed(a.role, a.protocol)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    t, ref, info, tests, o = read(a.folder, a.role, a.arch, a.seed, a.reader, quiet=True)
    site, z, d, k, seen, res, gap = o["site"], o["z"], o["d"], o["k"], o["seen"], o["res"], o["pairs"].gap.values
    classes, out = np.array(PTBXL().classes), {}
    tau = np.load(OUT / f"{a.arch}_s{a.seed}" / "thresholds.npy")
    c, s = np.load(a.folder / f"clean_{a.arch}_s{a.seed}.npz"), pairs(a.folder, "clean", quiet=True)
    n = len(s)

    cart = pd.read_parquet(a.folder / "cart_labels.parquet").loc[s.record_repeat.str.rsplit("/", n=1).str[1].values]
    ok, m, rows = cart.analysed.values, c["margin"][:n], []
    for q in cart.columns[:-1]:
        if q in classes and cart[q].values[ok].sum() >= 10:
            j, y = int(np.flatnonzero(classes == q)[0]), cart[q].values[ok].astype(bool)
            hit = m[ok, j] > tau[j]
            rows.append(dict(label=q, positive=int(y.sum()), auc=roc_auc_score(y, m[ok, j]), sensitivity=(hit & y).sum() / y.sum(), precision=(hit & y).sum() / max(hit.sum(), 1)))
    r = out["cart"] = pd.DataFrame(rows)
    print(f"1  classifier against the cart on {int(ok.sum())} clean ECGs, median AUC {r.auc.median():.3f}\n" + r.round(3).to_string(index=False))

    first, second, (p, q), (u, v) = site.first, site.second, res["certificate"], res["no protection"]
    print("2  two undisturbed ECGs: not confirmed", differ(first, second))
    for b in range(1, len(GAPS)):
        w = site.bin == b
        print(f"   gap {max(GAPS[b - 1] + 1, 0)} to {GAPS[b]} min, {int(w.sum())} pairs: not confirmed {differ(first[w], second[w])}")
    print(f"   {a.role}, no protection: not confirmed {differ(u, d)}")

    order = np.argsort(-z["alarm"][:, 1:10], axis=1)
    print(f"3  decoder: detected at 5 % alarms on clean ECGs {seen.mean():.3f}; class 'other than one electrode' most likely {(z['alarm'].argmax(axis=1) == 10).mean():.3f}")
    if k is not None:
        right, i, weight, w = order[:, 0] == k, np.arange(len(k)), np.bincount(k, minlength=9) / len(k), site.like(gap)[site.ref]
        print(f"   names the electrode of the cart: {right.mean():.3f} of all, {right[seen].mean():.3f} of the detected; among the first two {(order[:, :2] == k[:, None]).any(axis=1).mean():.3f}")
        print("   per electrode, n, detected, right among the detected: " + ", ".join(f"{e} {int((k == j).sum())} {seen[k == j].mean():.2f} {right[seen & (k == j)].mean() if (seen & (k == j)).any() else np.nan:.2f}" for j, e in enumerate(ELECTRODES) if (k == j).any()))
        (cp, cn), _ = site.limits(weight)
        print(f"4  ECGs in which the hypothesis of the named electrode is refuted against the repeat: positive {(o['rp'][k, i] & ~d).any(axis=1).mean():.3f}, clean pairs {np.average(cp, weights=w):.3f}; "
              f"negative {(o['rn'][k, i] & d).any(axis=1).mean():.3f}, clean pairs {np.average(cn, weights=w):.3f}")

    left, still = np.where(d, ~o["rp"], ~o["rn"]), ~p & ~q
    print(f"5  open decisions {still.mean():.3f}, per ECG {still.sum(axis=1).mean():.2f}, ECGs without an open decision {(~still.any(axis=1)).mean():.3f}; list length {left.sum(axis=0)[still].mean():.2f}"
          + ("" if k is None else f", named electrode in the list {left[k, np.arange(len(k))][still].mean():.3f}"))
    changed = u != d                                                # decisions that the disturbance or the time between the ECGs has changed
    print(f"   decisions of the classifier that differ from those on the repeat {changed.mean():.4f}, per ECG {changed.sum(axis=1).mean():.2f}; of these certified right {((p & d) | (q & ~d))[changed].mean():.3f}, open {still[changed].mean():.3f}, certified wrong {((p & ~d) | (q & d))[changed].mean():.3f}")
    off, slope, _, _ = site.methods.margin("output margin", KINDS)
    x = off + slope * site.cut(z["observed"])
    low, high = -np.quantile(-x[d], (p & d).sum() / d.sum()), np.quantile(x[~d], (q & ~d).sum() / (~d).sum())
    print(f"   at the certified shares of the certificate, output margin with cut-offs set on these pairs: not confirmed {((x >= low) & ~d).sum() / (x >= low).sum():.3f}, missed {((x <= high) & d).sum() / d.sum():.3f}; certificate {(p & ~d).sum() / p.sum():.3f}, {(q & d).sum() / d.sum():.3f}")
    g = site.like(gap)[:, None]
    lost = (g * (first & ~second)).sum(axis=0) / np.maximum((g * first).sum(axis=0), 1e-9)
    print(f"   findings of an undisturbed ECG that the repeat does not confirm, with the labels of the certified findings: {(lost * p.sum(axis=0)).sum() / p.sum():.3f}")

    names, groups = classes[site.use], [("visible", seen), ("not visible", ~seen)]
    if k is not None:
        groups += [("limb", k < 3), ("precordial", k >= 3)] + [(e, k == j) for j, e in enumerate(ELECTRODES)]
    groups += [(f"gap {lo} to {hi} min", (gap >= lo) & (gap <= hi)) for lo, hi in ((0, 1), (2, 3), (4, 10), (11, 20), (21, 60))]
    out["groups"] = pd.DataFrame([dict(group=e, method=y, pairs=int(w.sum()), findings=int(d[w].sum()), **{x: f for x, f in row(res[y][0][w], res[y][1][w], d[w]).items() if x in SHOW})
                                  for e, w in groups if w.sum() >= 10 for y in ("certificate", "one view per electrode", "no protection")])
    out["labels"] = pd.DataFrame([dict(label=names[j], findings=int(d[:, j].sum()), **{x: f for x, f in row(p[:, [j]], q[:, [j]], d[:, [j]]).items() if x in SHOW}) for j in range(len(names))])
    print("6\n" + out["groups"].round(3).to_string(index=False) + "\n" + out["labels"].round(3).to_string(index=False))
    for e, table in out.items():
        table.to_csv(OUT / "natural" / f"{a.role}_{a.arch}_s{a.seed}_{a.reader}_{e}.csv", index=False)


if __name__ == "__main__":
    main()
