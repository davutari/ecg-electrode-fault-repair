"""Artefacts injected at one electrode: what the electrode adds to the potential of the clean recording.

em, ma    recorded electrode motion and muscle noise, MIT-BIH Noise Stress Test Database; first halves for fitting, second halves for reading
step      random telegraph signal, a loose contact        other   lead II of another recording       tremor   4 to 6 Hz with a second harmonic
white     band-limited noise                              flat    the lead of the electrode reads zero
moved     misplaced electrode: a precordial electrode one position too far, a limb electrode 30 % of the way to the chest

Further kinds that no calibration and no training has seen (UNSEEN):
wander    baseline of 0.5 to 0.8 Hz             pulse     electrode over an artery, one wave per beat 0.15 to 0.3 s after the QRS complex
gaps      contact lost one to four times for 0.5 to 3 s, the electrode then follows the Wilson terminal              touch     half of the potential of another electrode is added
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from isolation_real_noise import NOISE_SOS, noise_bank, segments  # noqa: E402

from geometry import add  # noqa: E402

KINDS = ["em_-6", "ma_-6", "step_-6", "other_-6", "tremor_-6", "white_-6", "flat", "em_0", "moved"]
UNSEEN = ["wander_-6", "wander_-12", "pulse_12", "pulse_0", "gaps", "touch"]                      # pulse_12: waves of about 0.2 mV, the largest published height of an arterial pulse; pulse_0: four times as high


def _unit(w):
    w = w - w.mean(axis=1, keepdims=True)
    return (w / np.sqrt(np.mean(w ** 2, axis=1, keepdims=True))).astype(np.float32)


def _waveform(kind, x, half, rng):
    """Unit RMS per recording, (n, T)."""
    n, t = len(x), x.shape[2]
    if kind in ("em", "ma"):
        bank = noise_bank(kind)
        m = bank.shape[1] // 2
        return segments(bank[:, :m] if half == "first" else bank[:, m:], n, t, rng)
    if kind == "step":
        flips = rng.random((n, t)) < 0.01
        w = np.where(np.cumsum(flips, axis=1) % 2 == 0, 1.0, -1.0) * np.exp(rng.normal(0, 0.3, (n, 1)))
        return _unit(sosfiltfilt(NOISE_SOS, w, axis=1))
    if kind == "other":
        j = (np.arange(n) + rng.integers(1, n, n)) % n
        return _unit(np.stack([np.roll(x[a, 1], rng.integers(0, t)) for a in j]))
    if kind == "tremor":
        s = np.arange(t) / 100
        f = rng.uniform(4, 6, (n, 1))
        ph = rng.uniform(0, 2 * np.pi, (n, 2))
        env = 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 0.4, (n, 1)) * s + ph[:, 1:])
        return _unit(env * (np.sin(2 * np.pi * f * s + ph[:, :1]) + 0.4 * np.sin(4 * np.pi * f * s + ph[:, :1])))
    if kind == "white":
        return _unit(sosfiltfilt(NOISE_SOS, rng.normal(size=(n, t)), axis=1))
    raise ValueError(kind)


def _own(x, k):
    """Potential of the electrode against the Wilson terminal."""
    i1, i2 = x[:, 0], x[:, 1]
    return np.stack([-(i1 + i2) / 3, (2 * i1 - i2) / 3, (2 * i2 - i1) / 3, *(x[:, 2 + j] for j in range(6))])[k, np.arange(len(x))]


def _pulse(x, rng):
    """Pressure wave of an artery under the electrode: one half-sine squared per beat, 0.2 to 0.4 s long, sign and delay fixed within a recording."""
    speed, out = np.sqrt((np.diff(x, axis=2) ** 2).sum(axis=1)), 1e-6 * rng.normal(size=(len(x), x.shape[2]))
    for i, q in enumerate(speed):
        q, lag, width, side = np.convolve(q, np.ones(8) / 8, "same"), rng.uniform(15, 30), rng.uniform(20, 40), rng.choice([-1, 1])
        for r in find_peaks(q, distance=35, height=0.35 * np.quantile(q, 0.98))[0]:
            u = (np.arange(x.shape[2]) - r - lag) / width
            w = (u > 0) & (u < 1)
            out[i, w] += side * rng.normal(1, 0.1) * np.sin(np.pi * u[w]) ** 2
    return _unit(out)


def _moved(x, k, rng):
    i1, i2, v = x[:, 0], x[:, 1], x[:, 2:]
    e, side = np.empty((len(x), x.shape[2]), np.float32), rng.integers(0, 2, len(x))
    for i, q in enumerate(k):
        if q >= 3:
            j = int(q) - 3
            e[i] = v[i, {0: 1, 5: 4}.get(j, j + 1 if side[i] else j - 1)] - v[i, j]
        else:                                                       # target position and own potential against the Wilson terminal
            to, own = {0: (v[i, 0], -(i1[i] + i2[i]) / 3), 1: (v[i, 4], (2 * i1[i] - i2[i]) / 3), 2: (v[i, 5], (2 * i2[i] - i1[i]) / 3)}[int(q)]
            e[i] = 0.3 * (to - own)
    return e


def inject(x, name, fold, half="second"):
    """Disturbed recordings and the disturbed electrode of each, reproducible from fold and name; name = kind_SNR, SNR in dB, or flat, moved, clean."""
    kind, _, snr = name.partition("_")
    rng = np.random.default_rng([31, fold, sum(map(ord, kind)), int(snr or 0) + 20])
    k = rng.integers(0, 9, len(x))
    if kind == "clean":
        return x.copy(), k
    if kind == "moved":
        return add(x, k, _moved(x, k, rng)), k
    if kind == "flat":
        return add(x, k, np.stack([{0: x[i, 0], 1: -x[i, 0], 2: -x[i, 1]}.get(int(q), -x[i, int(q) - 1]) for i, q in enumerate(k)])), k
    if kind == "touch":
        return add(x, k, 0.5 * _own(x, (k + rng.integers(1, 9, len(x))) % 9)), k
    if kind == "gaps":
        lost = np.zeros((len(x), x.shape[2]), np.float32)
        for q in lost:
            for _ in range(rng.integers(1, 5)):
                a = rng.integers(0, len(q))
                q[a : a + rng.integers(50, 300)] = 1
        return add(x, k, -lost * _own(x, k)), k
    size = (np.sqrt(np.mean(x ** 2, axis=(1, 2))) * 10 ** (-float(snr) / 20))[:, None]
    if kind == "wander":
        return add(x, k, _unit(np.sin(2 * np.pi * (rng.uniform(0.5, 0.8, (len(x), 1)) * np.arange(x.shape[2]) / 100 + rng.random((len(x), 1))))) * size), k
    if kind == "pulse":
        return add(x, k, _pulse(x, rng) * size), k
    return add(x, k, _waveform(kind, x, half, rng) * size), k


if __name__ == "__main__":
    import pandas as pd
    from config import PROCESSED, TRAIN_SOURCE
    from geometry import A, ELECTRODES, view_matrix
    from isolation_linear import load
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "novelty"))
    from integrity_pilot import corrupt
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    x = load(np.flatnonzero(meta.strat_fold.values == 9)[:200], np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r"))
    for name in UNSEEN:
        y, k = inject(x, name, 9)
        e = np.einsum("nl,nlt->nt", ((A / (A ** 2).sum(axis=0)).T)[k], y - x)                      # the potential that was added
        assert np.abs(y - x - A[:, k].T[:, :, None] * e[:, None]).max() < 1e-4 and np.isfinite(y).all() and np.array_equal(y, inject(x, name, 9)[0])
        print(f"{name:<10} size of the added potential over the RMS of the recording, quartiles", np.quantile(e.std(axis=1) / np.sqrt(np.mean(x ** 2, axis=(1, 2))), [0.25, 0.5, 0.75]).round(2))
    for name in KINDS:
        y, k = inject(x, name, 9)
        kind, _, snr = name.partition("_")
        rng = np.random.default_rng([31, 9, sum(map(ord, kind)), int(snr or 0) + 20])
        assert (rng.integers(0, 9, len(x)) == k).all() and np.array_equal(corrupt(x, kind, float(snr or 0), k, "second", rng), y), name
        for q in range(9):                                          # a view without the electrode does not see the artefact
            r = view_matrix((q,), np.eye(8))
            assert np.abs(np.einsum("lm,nmt->nlt", r, (y - x)[k == q])).max() < 1e-4
        if name == "flat":
            assert all(np.abs(y[i, {0: 0, 1: 0, 2: 1}.get(int(q), int(q) - 1)]).max() < 1e-5 for i, q in enumerate(k))
    print("test passed: same artefacts as in the pilot, invisible in the views without", ", ".join(ELECTRODES))
