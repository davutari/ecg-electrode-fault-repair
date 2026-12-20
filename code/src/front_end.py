"""Front end of the final configuration, shared by the analyses of steps 18 to 21.

Wide decoder (isolation_wide.py, 11 classes) with its threshold at 5 % alarms on all records of PTB-XL fold 8, soft
repair of the most likely electrode (also when the decoder calls the fault not confined to one electrode), two
passes, in front of the classifier augmented with interchange, synthetic and recorded noise (augreal), seeds 0-2.
This is the configuration of repair_noise_seeds.py --baseline augreal --decoder wide --repair_other
--noise_half second, whose results form the main table of the manuscript.
With multilabel=True the front end also loads the multi-label decoders and their fold 8 thresholds for the joint repair
of several faulty electrodes (multilabel.py, joint_repair).
"""
import numpy as np
import pandas as pd
import torch

from classifier_headroom import build, predict as classify
from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, fit_whitening
from isolation_linear import A, covariance, load
from isolation_real_noise import noise_bank, segments
from multilabel import JointRepair, predict_sigmoid, select, sets_of
from repair_noise import repair_matrices
from repair_noise_seeds import macro_auc

SEEDS = (0, 1, 2)
EXP = RESULTS / "experiments"
ELECTRODES = ["RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6"]


class FrontEnd:
    def __init__(self, seeds=SEEDS, arch="cnn", baseline="augreal", classifiers=True, multilabel=False):
        torch.set_num_threads(8)
        meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
        arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
        self.classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
        fold = meta.strat_fold.values
        fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
        self.cov = covariance(arr, fit)
        wf, dp, _ = fit_whitening(self.cov)
        self.y_thr, self.y_val = load(thr_idx, arr), load(val, arr)
        self.val_meta = meta.iloc[np.sort(val)]
        self.keep = self.val_meta[self.classes].values.sum(axis=0) >= 10
        self.labels = self.val_meta[self.classes].values.astype(int)[:, self.keep]
        self.r = repair_matrices(self.cov)
        self.u = (A / (A ** 2).sum(axis=0)).T.astype(np.float32)          # a_k^+ for every electrode, (9, 8)
        self.v = np.array([self.u[k] @ (np.eye(8) - self.r[k]) @ self.cov @ (np.eye(8) - self.r[k]).T @ self.u[k]
                           for k in range(9)])
        self.models = {}
        for s in seeds:
            sfx = "" if s == 0 else f"_s{s}"
            dec = Decoder(wf, dp, n_out=11)
            dec.load_state_dict(torch.load(EXP / f"isolation_wide{sfx}.pt"))
            clf = None
            if classifiers:
                clf = build(arch, len(self.classes))
                clf.load_state_dict(torch.load(EXP / f"classifier_{baseline}{'_resnet' if arch == 'resnet' else ''}{sfx}.pt"))
            self.models[s] = (dec, np.quantile(1 - predict(dec, self.y_thr)[:, 0], 0.95), clf)
        self.joint, self.multi = JointRepair(self.cov), {}
        if multilabel:
            theta = pd.read_csv(RESULTS / "multilabel_thresholds.csv").set_index("seed").theta
            for s in seeds:
                dec = Decoder(wf, dp, n_out=9)
                dec.load_state_dict(torch.load(EXP / f"isolation_multilabel{'' if s == 0 else f'_s{s}'}.pt"))
                self.multi[s] = (dec, float(theta.loc[s]))
        self.scale = np.sqrt(np.mean(self.y_val ** 2, axis=(1, 2)))
        self.banks = {kind: (lambda b: b[:, b.shape[1] // 2:])(noise_bank(kind)) for kind in ("em", "ma")}

    # ----------------------------------------------------------------------------------------------------- repair
    def remove(self, y, k, soft=True):
        """Repair of electrode k[i] in record i (k = -1: unchanged). Soft: Wiener-scaled fault estimate; hard: the
        linear estimate from the 7 directions orthogonal to the signature replaces the record."""
        y = y.copy()
        mean = y.mean(axis=2, keepdims=True)
        for j in range(9):
            sel = k == j
            if not sel.any():
                continue
            yc = (y - mean)[sel]
            if soft:
                e = np.einsum("l,nlt->nt", self.u[j], yc - np.einsum("lm,nmt->nlt", self.r[j], yc))
                s2 = np.maximum(e.var(axis=1) - self.v[j], 0)
                y[sel] = yc - A32[:, j][None, :, None] * (s2 / (s2 + self.v[j]))[:, None, None] * e[:, None, :] + mean[sel]
            else:
                y[sel] = np.einsum("lm,nmt->nlt", self.r[j], yc) + mean[sel]
        return y.astype(np.float32)

    def soft_repair(self, seed, y, passes=2):
        """Front end of one seed. Returns the repaired records and the electrode named in the first pass (-1: none)."""
        dec, thr, _ = self.models[seed]
        first = None
        for _ in range(passes):
            p = predict(dec, y)
            k = np.where(1 - p[:, 0] > thr, p[:, 1:10].argmax(axis=1), -1)
            first = k if first is None else first
            y = self.remove(y, k)
        return y, first

    def joint_repair(self, seed, y):
        """Multi-label decoder of one seed and joint soft repair of the named set, one pass (multilabel.py).
        Returns the repaired records and the sets (empty: unchanged)."""
        dec, theta = self.multi[seed]
        sets = sets_of(select(predict_sigmoid(dec, y), theta))
        return self.joint(y, sets), sets

    def classify(self, seed, y):
        return classify(self.models[seed][2], y)[:, self.keep]

    # ------------------------------------------------------------------------------------------------------ faults
    def on_electrode(self, kind, snr, k, rng):
        """Recorded noise (held-out half) on electrode k[i] of record i of fold 9 at the given SNR."""
        n, t = self.y_val.shape[0], self.y_val.shape[2]
        e = segments(self.banks[kind], n, t, rng) * (self.scale * 10 ** (-snr / 20))[:, None]
        return (self.y_val + A32[:, k].T[:, :, None] * e[:, None, :]).astype(np.float32), e

    def final_faults(self, kind, snr, count):
        """The test faults of the main table (repair_noise_seeds.py), drawn with the same generator."""
        if kind == "clean":
            return self.y_val
        n, t = self.y_val.shape[0], self.y_val.shape[2]
        rng = np.random.default_rng([11, kind == "ma", snr + 6, count])
        y = self.y_val.copy()
        k = rng.integers(0, 9, n)
        for c in range(count):
            kc = (k + c * rng.integers(1, 9, n)) % 9
            e = segments(self.banks[kind], n, t, rng) * (self.scale * 10 ** (-snr / 20))[:, None]
            y = y + A32[:, kc].T[:, :, None] * e[:, None, :]
        return y.astype(np.float32)


def paired_gain(labels, rep, base, boot):
    """Mean gain over seeds in macro AUC and its 95 % percentile interval from a paired bootstrap over records."""
    gain = np.mean([macro_auc(labels, q) - macro_auc(labels, p) for q, p in zip(rep, base)])
    diff = np.array([np.mean([macro_auc(labels[b], q[b]) - macro_auc(labels[b], p[b]) for q, p in zip(rep, base)])
                     for b in boot])
    return gain, np.quantile(diff, 0.025), np.quantile(diff, 0.975)
