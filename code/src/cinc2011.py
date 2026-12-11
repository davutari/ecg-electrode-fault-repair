"""Step 14: real recordings judged unacceptable by clinicians (PhysioNet/CinC Challenge 2011, set A).

998 twelve-lead records of 10 s at 500 Hz with a label acceptable / unacceptable; no diagnosis labels, so only the
detection side can be tested. Records are resampled to 100 Hz and band-passed to 0.5-40 Hz (second order
Butterworth, forward and backward), the 8 independent leads are picked by name. Nothing is refitted: decoders,
whitening and thresholds come from PTB-XL (5 % false alarms on fold 8).

Reported per detector: area under the ROC curve for unacceptable against acceptable, and the alarm rate of both
groups at the PTB-XL threshold. Detectors: the noise decoders of isolation_cnn.py (synthetic noise; recorded
noise; recorded noise and fitted without annotated records) and the residual detector without training.
Writes results/cinc2011.csv.
"""
import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import resample_poly, sosfiltfilt
from sklearn.metrics import roc_auc_score

from config import PROCESSED, RESULTS, ROOT, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import fit_whitening
from isolation_linear import A, ELECTRODES, NOISE_SOS, covariance, load
from real_faults import DB, NOTES
from repair_noise import repair_matrices

SET_A = ROOT / "data" / "raw" / "cinc2011" / "set-a"
NAMES = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]


def read_set():
    rows, sig = [], []
    for label in ("acceptable", "unacceptable"):
        for rec in (SET_A / f"RECORDS-{label}").read_text().split():
            r = wfdb.rdrecord(str(SET_A / rec))
            x = np.nan_to_num(r.p_signal[:, [r.sig_name.index(n) for n in NAMES]].T)
            x = sosfiltfilt(NOISE_SOS, resample_poly(x, 1, 5, axis=1), axis=1)
            sig.append(x.astype(np.float32))
            rows.append({"record": rec, "unacceptable": int(label == "unacceptable")})
    return pd.DataFrame(rows), np.stack(sig)


def residual_z(y, r, u):
    y = y - y.mean(axis=2, keepdims=True)
    power = (y ** 2).mean(axis=(1, 2)) + 1e-12
    return np.stack([np.log(np.einsum("l,nlt->nt", u[j], y - np.einsum("lm,nmt->nlt", r[j], y)).var(axis=1) / power + 1e-12)
                     for j in range(9)], axis=1)


def main():
    torch.set_num_threads(8)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    noted = pd.read_csv(DB).set_index("ecg_id").loc[meta.record.astype(int).values][NOTES].notna().any(axis=1).values
    cov = covariance(arr, np.flatnonzero(fold <= 7))
    wf, dp, _ = fit_whitening(cov)
    r = repair_matrices(cov)
    u = (A / (A ** 2).sum(axis=0)).T
    y_thr = load(np.flatnonzero(fold == 8), arr)
    clean8 = ~noted[fold == 8]

    info, y = read_set()
    lab = info.unacceptable.values
    flat = (y.std(axis=2) < 1e-4).any(axis=1)
    print(f"{len(info)} records, {lab.sum()} unacceptable; a flat lead in {flat[lab == 1].mean():.2f} of the unacceptable "
          f"and {flat[lab == 0].mean():.2f} of the acceptable records")

    scores = {}
    for name, tag in (("cnn, synthetic noise", ""), ("cnn, recorded noise", "_real"),
                      ("cnn, recorded noise, fitted without notes", "_real_clean")):
        dec = Decoder(wf, dp)
        dec.load_state_dict(torch.load(RESULTS / "experiments" / f"isolation_cnn{tag}.pt"))
        s_thr = 1 - predict(dec, y_thr)[:, 0]
        p = predict(dec, y)
        scores[name] = (1 - p[:, 0], np.quantile(s_thr[clean8] if "clean" in tag else s_thr, 0.95), p[:, 1:].argmax(axis=1))
    ref = np.flatnonzero((fold <= 7) & ~noted)[:6000]
    z_ref = residual_z(load(ref, arr), r, u)
    med = np.median(z_ref, axis=0)
    mad = np.median(np.abs(z_ref - med), axis=0)
    z_thr, z = (residual_z(y_thr, r, u) - med) / mad, (residual_z(y, r, u) - med) / mad
    scores["residual, no training"] = (z.max(axis=1), np.quantile(z_thr.max(axis=1)[clean8], 0.95), z.argmax(axis=1))

    rows = []
    for name, (s, thr, top) in scores.items():
        row = {"detector": name, "auc_unacceptable": roc_auc_score(lab, s),
               "auc_without_flat_leads": roc_auc_score(lab[~flat], s[~flat]),
               "alarm_acceptable": (s[lab == 0] > thr).mean(), "alarm_unacceptable": (s[lab == 1] > thr).mean(),
               "alarm_unacceptable_without_flat": (s[(lab == 1) & ~flat] > thr).mean()}
        named = pd.Series(np.array(ELECTRODES)[top[(lab == 1) & (s > thr)]]).value_counts()
        row["electrodes_named_in_unacceptable"] = ", ".join(f"{k} {v}" for k, v in named.items())
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "cinc2011.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
