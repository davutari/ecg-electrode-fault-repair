"""Step 17: fusion of detectors by conformal p-values (minimum p), tested on real and injected faults.

Every detector score is turned into a p-value against clean PTB-XL records (half A of fold 8 without a note);
the fused statistic is the smallest p-value of a set of detectors; its threshold is the 5 % quantile on half B.
Detectors: amplitude (|z| of log record RMS and of the largest lead RMS, no physics), residual along the electrode
signatures, median GLR of the linear parity checks, CNN decoders (recorded noise; wide fault family).
Tests, nothing refitted: PhysioNet/CinC 2011 set A (AUC; alarm rates with the PTB-XL threshold and with a threshold
from 100 acceptable records of that device); recorded noise on one electrode of PTB-XL fold 9 (second half of the
noise records) at -6 / 0 / 6 / 12 dB.
Writes results/detector_fusion.csv.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cinc2011 import read_set
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, features, fit_whitening
from isolation_linear import load
from isolation_real_noise import noise_bank, segments
from residual import Residual

SETS = {"amplitude": ["amplitude"], "residual": ["residual"], "glr": ["glr"], "cnn recorded": ["cnn recorded"],
        "cnn wide": ["cnn wide"], "amplitude + residual": ["amplitude", "residual"],
        "amplitude + residual + glr": ["amplitude", "residual", "glr"],
        "amplitude + cnn wide": ["amplitude", "cnn wide"],
        "amplitude + residual + cnn wide": ["amplitude", "residual", "cnn wide"]}


def main():
    torch.set_num_threads(8)
    res = Residual()
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    wf, dp, df = fit_whitening(res.cov)
    y_ref = load(np.flatnonzero((fold <= 7) & ~res.noted)[:6000], arr)
    y_cal = load(np.flatnonzero((fold == 8) & ~res.noted), arr)
    y_val = load(np.flatnonzero(fold == 9), arr)
    exp = RESULTS / "experiments"
    cnn_rec, cnn_wide = Decoder(wf, dp), Decoder(wf, dp, n_out=11)
    cnn_rec.load_state_dict(torch.load(exp / "isolation_cnn_real.pt"))
    cnn_wide.load_state_dict(torch.load(exp / "isolation_wide.pt"))

    def amp(y):
        yc = y - y.mean(axis=2, keepdims=True)
        lead = np.log(yc.std(axis=2) + 1e-6)                       # (n, 8)
        return np.log(np.sqrt((yc ** 2).mean(axis=(1, 2))) + 1e-6), lead
    a_ref, l_ref = amp(y_ref)
    a_med, a_mad = np.median(a_ref), np.median(np.abs(a_ref - np.median(a_ref)))
    l_med = np.median(l_ref, axis=0)
    l_mad = np.median(np.abs(l_ref - l_med), axis=0)

    def scores(y):
        a, l = amp(y)
        return {"amplitude": np.maximum(np.abs(a - a_med) / a_mad, (np.abs(l - l_med) / l_mad).max(axis=1)),
                "residual": res.z(y).max(axis=1),
                "glr": features(y, wf, dp, df)["q50"].max(axis=1),
                "cnn recorded": 1 - predict(cnn_rec, y)[:, 0],
                "cnn wide": 1 - predict(cnn_wide, y)[:, 0]}

    half = np.arange(len(y_cal)) % 2 == 0
    cal = scores(y_cal)
    ref = {m: np.sort(s[half]) for m, s in cal.items()}

    def pvalues(sc):
        return {m: (1 + len(ref[m]) - np.searchsorted(ref[m], s, side="left")) / (len(ref[m]) + 1) for m, s in sc.items()}

    def fused(sc):
        p = pvalues(sc)
        return {name: -np.log(np.min([p[m] for m in members], axis=0)) for name, members in SETS.items()}

    f_cal = fused({m: s[~half] for m, s in cal.items()})
    thr = {name: np.quantile(s, 0.95) for name, s in f_cal.items()}

    info, y_c = read_set()
    lab = info.unacceptable.values
    f_c = fused(scores(y_c))
    rng = np.random.default_rng(0)
    acc = np.flatnonzero(lab == 0)
    dev = rng.choice(acc, 100, replace=False)                     # commissioning records of the device
    rest = np.setdiff1d(np.arange(len(lab)), dev)
    f_9 = fused(scores(y_val))
    rows = {name: {"detector": name, "cinc_auc": roc_auc_score(lab, f_c[name]),
                   "cinc_alarm_acceptable": (f_c[name][lab == 0] > thr[name]).mean(),
                   "cinc_alarm_unacceptable": (f_c[name][lab == 1] > thr[name]).mean(),
                   "cinc_alarm_acceptable_device_thr": (f_c[name][rest][lab[rest] == 0] > np.quantile(f_c[name][dev], 0.95)).mean(),
                   "cinc_alarm_unacceptable_device_thr": (f_c[name][rest][lab[rest] == 1] > np.quantile(f_c[name][dev], 0.95)).mean(),
                   "ptbxl_fold9_alarm_no_note": (f_9[name][~res.noted[fold == 9]] > thr[name]).mean()} for name in SETS}
    n, t = len(y_val), y_val.shape[2]
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    for ki, kind in enumerate(("em", "ma")):
        bank = noise_bank(kind)
        bank = bank[:, bank.shape[1] // 2:]
        for snr in (-6, 0, 6, 12):
            r2 = np.random.default_rng([31, ki, snr + 6])
            k = r2.integers(0, 9, n)
            e = segments(bank, n, t, r2) * (scale * 10 ** (-snr / 20))[:, None]
            f = fused(scores((y_val + A32[:, k].T[:, :, None] * e[:, None, :]).astype(np.float32)))
            for name in SETS:
                rows[name][f"{kind}_{snr}dB"] = (f[name] > thr[name]).mean()
            print(kind, snr, "done", flush=True)
    d = pd.DataFrame(rows.values())
    d.to_csv(RESULTS / "detector_fusion.csv", index=False)
    pd.set_option("display.width", 300)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
