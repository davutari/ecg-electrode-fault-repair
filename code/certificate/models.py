"""The deployed classifier, the fault decoder and the front end, all trained earlier (code/src) and not changed here."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier_headroom import build, predict as _classify  # noqa: E402
from config import RESULTS  # noqa: E402
from isolation_cnn import Decoder, predict as _decode  # noqa: E402
from isolation_learned import fit_whitening  # noqa: E402
from repair_noise import repair_matrices  # noqa: E402

from geometry import A, VIEWS, view_matrix  # noqa: E402

LABELS, BATCH = 21, 64                                               # 64 recordings at a time are fastest here
MODELS = {"cnn": ("cnn", "classifier_augreal"),                     # trained with electrode faults in half of the recordings (code/src/classifier_headroom.py)
          "resnet": ("resnet", "classifier_augreal_resnet"),        # the same training, residual network
          "plain": ("cnn", "classifier_plain"),                     # trained on the recordings as they are
          "removal": ("cnn", "classifier_removal")}                 # trained with a random electrode removed in half of the recordings (code/certificate/removal.py)


def suffix(seed):
    return "" if seed == 0 else f"_s{seed}"


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class System:
    """Classifier, decoder and front end of one training seed. cov: covariance of the leads on clean training recordings."""

    def __init__(self, arch, seed, cov):
        self.cov = cov
        kind, name = MODELS[arch]
        self.classifier = build(kind, LABELS)
        self.classifier.load_state_dict(torch.load(RESULTS / "experiments" / f"{name}{suffix(seed)}.pt"))
        self.classifier.eval()
        wf, dp, _ = fit_whitening(cov)
        self.decoder = Decoder(wf, dp, n_out=11)
        self.decoder.load_state_dict(torch.load(RESULTS / "experiments" / f"isolation_wide{suffix(seed)}.pt"))
        self.decoder.eval()
        self.matrices = [view_matrix(v, cov).astype(np.float32) for v in VIEWS]
        r = repair_matrices(cov)
        self.unit = (A / (A ** 2).sum(axis=0)).T.astype(np.float32)
        self.r = r
        self.v = np.array([self.unit[k] @ (np.eye(8) - r[k]) @ cov @ (np.eye(8) - r[k]).T @ self.unit[k] for k in range(9)])
        self.threshold = None                                       # alarm threshold of the front end, set by the study

    def margin(self, y):
        """Log-odds of the classifier, (n, 21)."""
        return logit(_classify(self.classifier, y, BATCH))

    def hidden(self, yc):
        c = self.classifier
        h = c.body(c.stem(yc) if hasattr(c, "stem") else yc)
        return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)

    def features(self, y, rows=None, clean=None, batch=BATCH):
        """Last hidden layer for the 45 views, (45, n, width), float16. rows: per view, the recordings to compute; the others are taken from clean, because a view
        without the disturbed electrode does not depend on the artefact."""
        yc = torch.from_numpy((y - y.mean(axis=2, keepdims=True)).astype(np.float32))
        out = None if clean is None else clean.copy()
        with torch.no_grad():
            for q, m in enumerate(self.matrices):
                i = np.arange(len(y)) if rows is None else rows[q]
                r = torch.from_numpy(m)
                f = [self.hidden(torch.einsum("lm,nmt->nlt", r, yc[i[a:a + batch]])).numpy().astype(np.float16) for a in range(0, len(i), batch)]
                if out is None:
                    out = np.zeros((len(VIEWS), len(y), f[0].shape[1]), np.float16)
                if f:
                    out[q, i] = np.concatenate(f)
        return out

    def decoder_views(self, y):
        """Class probabilities of the decoder on the nine views without one electrode, (9, n, 11)."""
        mean = y.mean(axis=2, keepdims=True)
        return np.stack([_decode(self.decoder, (np.einsum("lm,nmt->nlt", m, y - mean) + mean).astype(np.float32), BATCH) for m in self.matrices[:9]]).astype(np.float32)

    def alarm(self, y):
        """Probability of any fault, and the class probabilities."""
        p = _decode(self.decoder, y, BATCH)
        return 1 - p[:, 0], p

    def repair(self, y, passes=2):
        """Front end: name the electrode above the alarm threshold and remove its estimated potential softly, two passes."""
        for _ in range(passes):
            alarm, p = self.alarm(y)
            k = np.where(alarm > self.threshold, p[:, 1:10].argmax(axis=1), -1)
            y = y.copy()
            mean = y.mean(axis=2, keepdims=True)
            for j in range(9):
                sel = k == j
                if sel.any():
                    yc = (y - mean)[sel]
                    e = np.einsum("l,nlt->nt", self.unit[j], yc - np.einsum("lm,nmt->nlt", self.r[j], yc))
                    s2 = np.maximum(e.var(axis=1) - self.v[j], 0)
                    y[sel] = yc - A[:, j].astype(np.float32)[None, :, None] * (s2 / (s2 + self.v[j]))[:, None, None] * e[:, None, :] + mean[sel]
            y = y.astype(np.float32)
        return y
