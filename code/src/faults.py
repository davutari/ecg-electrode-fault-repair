"""Wide family of training faults at electrode level (all band-limited like the stored signals).

Labels: 0 no fault, 1..9 one electrode (RA, LA, LL, V1..V6), 10 fault that is not confined to one electrode.
Single electrode: synthetic or recorded noise at -12..18 dB, steps with exponential decay, spikes.
Not confined: 2-4 electrodes, all electrodes, flat stored leads, saturation.
Nuisance (no label): weak independent noise on all electrodes (20-35 dB) in half of all records, so that a noisier
device is not called faulty.
"""
import numpy as np
from scipy.signal import sosfiltfilt

from isolation_learned import A32
from isolation_linear import NOISE_SOS, noise
from isolation_real_noise import segments

OTHER = 10


def unit_noise(n, t, rng, banks):
    """(n, t) with unit RMS: slow or white synthetic noise, or recorded noise when banks are given."""
    e = np.empty((n, t), dtype=np.float32)
    kind = rng.integers(0, 3 if banks else 2, n)
    for j, name in enumerate(("slow", "white")):
        if (kind == j).any():
            e[kind == j] = noise(name, int((kind == j).sum()), t, rng)
    if (kind == 2).any():
        e[kind == 2] = segments(banks[rng.integers(0, len(banks))], int((kind == 2).sum()), t, rng)
    return e


def transient(n, t, rng, spikes):
    e = np.zeros((n, t))
    for i in range(n):
        if spikes:
            pos = rng.integers(0, t, rng.integers(3, 30))
            e[i, pos] = rng.choice([-1, 1], len(pos)) * rng.uniform(0.5, 1.0, len(pos))
        else:
            for _ in range(rng.integers(1, 4)):
                p0, tau = rng.integers(0, t - 20), rng.uniform(30, 300)
                e[i, p0:] += rng.choice([-1, 1]) * np.exp(-np.arange(t - p0) / tau)
    e = sosfiltfilt(NOISE_SOS, e, axis=1)
    return (e / (np.sqrt(np.mean(e ** 2, axis=1, keepdims=True)) + 1e-9)).astype(np.float32)


def add(y, k, e, snr, rms):
    return y + A32[:, k].T[:, :, None] * (e * (rms * 10 ** (-snr / 20))[:, None])[:, None, :]


def make_batch(y, rng, banks=None, p_clean=0.4, p_single=0.35):
    """y: (n, 8, t) clean records. Returns faulty copy and labels."""
    n, t = y.shape[0], y.shape[2]
    y = y.copy()
    rms = np.sqrt(np.mean(y ** 2, axis=(1, 2)))
    label = np.zeros(n, dtype=np.int64)
    u = rng.random(n)
    single, gross = (u >= p_clean) & (u < p_clean + p_single), u >= p_clean + p_single
    idx = np.flatnonzero(single)
    if len(idx):
        k = rng.integers(0, 9, len(idx))
        mode = rng.random(len(idx))
        e = unit_noise(len(idx), t, rng, banks)
        tr = mode > 0.8
        if tr.any():
            e[tr] = transient(int(tr.sum()), t, rng, spikes=False)
        sp = mode > 0.9
        if sp.any():
            e[sp] = transient(int(sp.sum()), t, rng, spikes=True)
        y[idx] = add(y[idx], k, e, rng.uniform(-12, 18, len(idx)), rms[idx])
        label[idx] = k + 1
    for i in np.flatnonzero(gross):
        kind = rng.integers(0, 4)
        if kind == 0:                                        # 2-4 electrodes
            for k in rng.choice(9, rng.integers(2, 5), replace=False):
                y[i:i + 1] = add(y[i:i + 1], np.array([k]), unit_noise(1, t, rng, banks), rng.uniform(-12, 12, 1), rms[i:i + 1])
        elif kind == 1:                                      # all electrodes
            for k in range(9):
                y[i:i + 1] = add(y[i:i + 1], np.array([k]), unit_noise(1, t, rng, banks), rng.uniform(-6, 12, 1), rms[i:i + 1])
        elif kind == 2:                                      # flat stored leads
            y[i, rng.choice(8, rng.integers(1, 4), replace=False)] = 0
        else:                                                # saturation
            c = rng.uniform(0.2, 0.8) * np.abs(y[i]).max()
            y[i] = np.clip(y[i], -c, c)
        label[i] = OTHER
    weak = np.flatnonzero(rng.random(n) < 0.5)
    for k in range(9):
        if len(weak):
            y[weak] = add(y[weak], np.full(len(weak), k), noise("white", len(weak), t, rng), rng.uniform(20, 35, len(weak)), rms[weak])
    return y.astype(np.float32), label
