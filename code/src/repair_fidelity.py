"""Step 20: fidelity of the repair at signal level (no classifier).

PTB-XL fold 9, recorded electrode-motion and muscle noise (held-out half) on one electrode, every electrode in turn,
at -12 to 24 dB. Error of the eight leads against the clean record, as a signal-to-error ratio over the eight leads,
  SER = 10 log10( sum ||y0||^2 / sum ||y - y0||^2 )    (per record, then median and quartiles over records),
for the faulty record (no repair), the soft and the hard repair of the true electrode (oracle), and the front end
(decoder of seed 0, two passes). Clean records: the distortion that a false alarm causes, soft and hard repair of an
electrode drawn at random.
Writes results/repair_fidelity.csv.
"""
import numpy as np
import pandas as pd

from config import RESULTS
from front_end import ELECTRODES, FrontEnd


def ser(y0, y):
    y0 = y0 - y0.mean(axis=2, keepdims=True)
    err = (y - y.mean(axis=2, keepdims=True)) - y0
    return 10 * np.log10((y0 ** 2).sum(axis=(1, 2)) / ((err ** 2).sum(axis=(1, 2)) + 1e-12))


def summary(x):
    return {"median": np.median(x), "q25": np.quantile(x, 0.25), "q75": np.quantile(x, 0.75)}


def main():
    fe = FrontEnd(seeds=(0,), classifiers=False)
    n, y0 = len(fe.y_val), fe.y_val
    rows = []
    for kind in ("em", "ma"):
        for snr in (-12, -6, 0, 6, 12, 18, 24):
            for k, name in enumerate(ELECTRODES):
                kk = np.full(n, k)
                y, _ = fe.on_electrode(kind, snr, kk, np.random.default_rng([53, kind == "ma", snr + 12, k]))
                out = {"no repair": y, "soft, true electrode": fe.remove(y, kk), "hard, true electrode":
                       fe.remove(y, kk, soft=False), "front end": fe.soft_repair(0, y)[0]}
                for method, yr in out.items():
                    rows.append({"noise": kind, "snr_db": snr, "electrode": name, "method": method, **summary(ser(y0, yr))})
            print(kind, snr, flush=True)
    rng = np.random.default_rng(59)
    k = rng.integers(0, 9, n)
    for method, yr in (("soft, false alarm", fe.remove(y0, k)), ("hard, false alarm", fe.remove(y0, k, soft=False)),
                       ("front end", fe.soft_repair(0, y0)[0])):
        rows.append({"noise": "clean", "snr_db": np.nan, "electrode": "random", "method": method, **summary(ser(y0, yr))})
    for j, name in enumerate(ELECTRODES):                   # hard repair on clean records, by electrode
        rows.append({"noise": "clean", "snr_db": np.nan, "electrode": name, "method": "hard, false alarm",
                     **summary(ser(y0, fe.remove(y0, np.full(n, j), soft=False)))})
        rows.append({"noise": "clean", "snr_db": np.nan, "electrode": name, "method": "soft, false alarm",
                     **summary(ser(y0, fe.remove(y0, np.full(n, j))))})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "repair_fidelity.csv", index=False)
    print("FINAL TABLE")
    g = d[d.noise != "clean"].assign(group=lambda x: np.where(x.electrode.isin(["RA", "LA", "LL"]), "limb", "chest"))
    print(g.groupby(["noise", "group", "snr_db", "method"])["median"].mean().unstack("method").round(1).to_string())
    print(d[d.noise == "clean"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
