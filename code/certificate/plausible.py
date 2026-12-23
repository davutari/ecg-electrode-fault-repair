"""Development data, PTB-XL fold 9: 39 artefacts that one electrode may show, read against margins whose critical values know the nine kinds KINDS, and against margins that know all fifteen kinds of the study. How many of them break the level of a margin?

First run on 2026-12-23 before the second protocol, with decision thresholds that were corrected afterwards and with the joint calibration only; six of the kinds went into the study as "never seen". This version repeats the search with the final thresholds and both calibrations of
library.py. The certificate is not read: the largest wrong share that any waveform can cause is known from the clean recordings, whatever the artefact is.
Usage: plausible.py --seed 0          results/certificate/plausible_<arch>_s<seed>.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

from artefacts import KINDS, UNSEEN, _unit, _waveform
from geometry import add
from library import MARGINS, WAYS, Data
from models import MODELS
from natural import system
from recordings import OUT, PTBXL

NAMES = ["em -6", "em 0", "em 6", "em -12", "em -18", "ma -12", "other 0", "other -12", "tremor -12", "white -12", "step -12", "gain 0.5", "gain 0", "gain -1", "gain 2", "gain 3", "delay 4", "delay 8", "delay 15", "intermittent", "clipped 0.3", "crosstalk 0.5", "crosstalk 1", "crosstalk -1", "wide 0",
         "wide -6", "wide -12", "pulse 6", "pulse 0", "pulse -6", "pulse -12", "pulse_early 0", "pulse_early -6", "wander -6", "wander -12", "burst -6", "burst -12", "moved2", "moved2 0.6"]
LISTS = {"nine kinds": KINDS, "fifteen kinds": [*KINDS, *UNSEEN]}
CALIBRATED = {"nine kinds": {"em -6", "em 0", "gain 0"}}             # the same settings as three of the nine kinds; the others are new in kind or in strength
CALIBRATED["fifteen kinds"] = CALIBRATED["nine kinds"] | {"wander -6", "wander -12", "pulse 0", "intermittent", "crosstalk 0.5"}


def potential(x, k):
    """Potential of the electrode against the central terminal."""
    a, b = x[:, 0], x[:, 1]
    return np.stack([-(a + b) / 3, (2 * a - b) / 3, (2 * b - a) / 3, *[x[:, 2 + j] for j in range(6)]])[k, np.arange(len(x))]


def beats(x):
    s = np.sqrt((np.diff(x, axis=2) ** 2).sum(axis=1))
    s = np.stack([np.convolve(q, np.ones(8) / 8, "same") for q in s])
    return [find_peaks(q, distance=35, height=0.35 * np.quantile(q, 0.98))[0] for q in s]


def shift(v, m):
    return np.concatenate([np.repeat(v[:, :1], m, axis=1), v[:, :-m]], axis=1)


def pulse(shape, B, rng, low=0.15, high=0.30, wmin=0.2, wmax=0.4):
    """One wave after every beat, delay and length in seconds."""
    out, s = np.zeros(shape, np.float32), np.arange(shape[1])
    for i, b in enumerate(B):
        lag, w, c = rng.uniform(low, high) * 100, rng.uniform(wmin, wmax) * 100, rng.choice([-1, 1])
        for r in b:
            u = (s - r - lag) / w
            q = (u > 0) & (u < 1)
            out[i, q] += c * rng.normal(1, 0.1) * np.sin(np.pi * u[q]) ** 2
    return _unit(out + 1e-6 * rng.normal(size=out.shape))


def gate(shape, rng):
    g = np.ones(shape, np.float32)
    for i in range(shape[0]):
        for _ in range(rng.integers(1, 5)):
            a, w = rng.integers(0, shape[1]), rng.integers(50, 300)
            g[i, a : a + w] = 0
    return g


def make(kind, x, B, wide, rng):
    """Recordings with one disturbed electrode, the electrode and its extra potential."""
    n, T, rms = len(x), x.shape[2], np.sqrt(np.mean(x ** 2, axis=(1, 2)))
    k = rng.integers(0, 9, n)
    name, _, v = kind.partition(" ")
    own, size = potential(x, k), lambda db: (rms * 10 ** (-db / 20))[:, None]
    if name == "gain":
        e = (float(v) - 1) * own
    elif name == "delay":
        e = shift(own, int(v)) - own
    elif name == "intermittent":
        e = (gate((n, T), rng) - 1) * own
    elif name == "clipped":
        c = float(v) * np.abs(own).max(axis=1, keepdims=True)
        e = np.clip(own, -c, c) - own
    elif name == "crosstalk":
        e = float(v) * potential(x, (k + rng.integers(1, 9, n)) % 9)
    elif name == "wide":                                            # a lead of a recording with bundle branch block
        j = rng.choice(wide, n)
        e = _unit(np.stack([np.roll(x[a, rng.integers(0, 8)], rng.integers(0, T)) for a in j])) * size(float(v))
    elif name == "pulse":
        e = pulse((n, T), B, rng) * size(float(v))
    elif name == "pulse_early":
        e = pulse((n, T), B, rng, low=0.0, high=0.1, wmin=0.1, wmax=0.2) * size(float(v))
    elif name == "wander":
        e = _unit(np.sin(2 * np.pi * (rng.uniform(0.5, 0.8, (n, 1)) * np.arange(T) / 100 + rng.random((n, 1))))) * size(float(v))
    elif name == "burst":
        a, s = rng.integers(0, T - 200, n), np.arange(T)[None]
        e = _waveform("em", x, "second", rng) * ((s >= a[:, None]) & (s < a[:, None] + 200)) * size(float(v))
    elif name == "moved2":                                          # a chest electrode two places further, a limb electrode towards the trunk
        e, side = np.empty((n, T), np.float32), rng.integers(0, 2, n)
        for i, q in enumerate(k):
            if q >= 3:
                j = int(q) - 3
                to = j + 2 if (side[i] and j + 2 < 6) or j - 2 < 0 else j - 2
                e[i] = x[i, 2 + to] - x[i, 2 + j]
            else:
                e[i] = float(v or 1) * (x[i, 2 + {0: 0, 1: 4, 2: 5}[int(q)]] - own[i])
    else:
        e = _waveform(name, x, "second", rng) * size(float(v))
    return add(x, k, e.astype(np.float32)), k, e


def main(arch, seed, limit=None, names=NAMES):
    D, S, d = Data("fold 9", arch, seed), system(arch, seed), PTBXL()
    x, tau = d.signals("test"), np.load(OUT / f"{arch}_s{seed}" / "thresholds.npy")
    use, dec, B = np.isfinite(tau), D.d, beats(x)
    wide = np.flatnonzero(d.labels[d.parts["test"]][:, [d.classes.index(c) for c in ("LBBB", "RBBB", "CRBBB") if c in d.classes]].any(axis=1))
    rule = {(m, w, q): D.rule(m, kinds, w) for q, kinds in LISTS.items() for m in MARGINS for w in WAYS}
    rows, rms = [], np.sqrt(np.mean(x ** 2, axis=(1, 2)))
    for a, kind in enumerate(NAMES):
        if kind not in names:
            continue
        t0, (y, k, e) = time.time(), make(kind, x, B, wide, np.random.default_rng([77, a]))
        y, q = y[:limit], dec[:limit]
        seen = {"output margin": S.margin(y)[:, use] - tau[use], "repaired margin": S.margin(S.repair(y))[:, use] - tau[use]}
        base = dict(seed=seed, artefact=kind, rms_ratio=np.median(np.sqrt((e ** 2).mean(axis=1)) / rms), alarm=(S.alarm(y)[0] > S.threshold).mean(), changed=((seen["output margin"] > 0) != q).any(axis=1).mean())
        for (m, w, lib), f in rule.items():
            p, n = f(seen[m])
            rows.append(dict(**base, library=lib, in_calibration=kind in CALIBRATED[lib], method=m, calibration=w, certified_positive=(p & q).sum() / q.sum(), certified_negative=(n & ~q).sum() / (~q).sum(), wrong_positive=(p & ~q).any(axis=1).mean(), wrong_negative=(n & q).any(axis=1).mean()))
        print(f"{kind}: {time.time() - t0:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    if limit is None:
        t.to_csv(OUT / f"plausible_{arch}_s{seed}.csv", index=False)
    pd.set_option("display.width", 240, "display.max_columns", 20, "display.max_rows", 200)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="first recordings only, for a trial; nothing is written")
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    main(a.arch, a.seed, a.limit, a.names)
