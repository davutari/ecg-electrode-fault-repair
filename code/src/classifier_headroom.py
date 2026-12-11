"""Week 1, step 9: how much does an electrode fault cost a plain classifier? (headroom for repair and robust fusion)

A small CNN on the 8 independent leads (21 labels, binary cross-entropy) is trained on clean folds 1-7 of PTB-XL
and tested on fold 9: clean, with recorded noise (em, ma; 0 / 6 / 12 dB) on one random electrode, and with one
random electrode interchange. Macro AUC over the labels with at least 10 positive records in fold 9.
If the loss under faults is small there is nothing for the method to recover.
Writes results/classifier_headroom.csv and results/experiments/classifier_plain.pt.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_learned import A32, inject
from isolation_linear import load
from isolation_real_noise import noise_bank, segments
from isolation_swap import NAMES, swap_matrices


class Classifier(nn.Module):
    def __init__(self, n_out, width=64):
        super().__init__()
        layers, c = [], 8
        for c_out, k, s in ((width, 9, 2), (width, 7, 2), (2 * width, 7, 2), (2 * width, 5, 2), (4 * width, 5, 2)):
            layers += [nn.Conv1d(c, c_out, k, s, k // 2, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
            c = c_out
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * c, n_out)

    def forward(self, y):                                   # y: (n, 8, T) in mV
        h = self.body(y - y.mean(dim=2, keepdim=True))
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c_in, c_out, 7, stride, 3, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True),
                               nn.Conv1d(c_out, c_out, 7, 1, 3, bias=False), nn.BatchNorm1d(c_out))
        self.skip = None if stride == 1 and c_in == c_out else             nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        return torch.relu(self.f(x) + (x if self.skip is None else self.skip(x)))


class ResNet(nn.Module):
    """Residual network with 8 blocks (2.2 million weights), the stronger backbone of the comparison."""

    def __init__(self, n_out, width=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(8, width, 15, 2, 7, bias=False), nn.BatchNorm1d(width), nn.ReLU(inplace=True))
        blocks, c = [], width
        for c_out, stride in ((width, 1), (width, 1), (2 * width, 2), (2 * width, 1), (4 * width, 2), (4 * width, 1),
                              (8 * width, 2), (8 * width, 1)):
            blocks.append(Block(c, c_out, stride))
            c = c_out
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(2 * c, n_out)

    def forward(self, y):
        h = self.body(self.stem(y - y.mean(dim=2, keepdim=True)))
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


def build(arch, n_out):
    return ResNet(n_out) if arch == "resnet" else Classifier(n_out)


def predict(model, y, batch=512):
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(y[i:i + batch]))).numpy()
                               for i in range(0, len(y), batch)])


def macro_auc(labels, prob):
    keep = labels.sum(axis=0) >= 10
    return float(np.mean([roc_auc_score(labels[:, j], prob[:, j]) for j in np.flatnonzero(keep)])), int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--augment", action="store_true",
                    help="baseline 4: half of the training records get a random interchange or synthetic noise (0-18 dB)")
    ap.add_argument("--snr_low", type=float, default=0.0, help="lowest SNR of the augmentation noise in dB")
    ap.add_argument("--arch", choices=["cnn", "resnet"], default="cnn")
    ap.add_argument("--real_noise", action="store_true",
                    help="half of the augmentation noise is recorded noise from the first half of the em and ma records")
    args = ap.parse_args()
    name = ("augwide" if args.snr_low < 0 else "aug") if args.augment else "plain"
    if args.real_noise:
        name = "augreal"
        train_banks = [b[:, :b.shape[1] // 2] for b in (noise_bank("em"), noise_bank("ma"))]
    tag = "" if name == "plain" else "_" + name
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    t0 = time.time()

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 9)
    y_fit, y_val = load(fit, arr), load(val, arr)
    l_fit = meta.iloc[np.sort(fit)][classes].values.astype(np.float32)
    l_val = meta.iloc[np.sort(val)][classes].values.astype(int)

    model = build(args.arch, len(classes))
    sfx = ("_resnet" if args.arch == "resnet" else "") + ("" if args.seed == 0 else f"_s{args.seed}")
    path = RESULTS / "experiments" / f"classifier_{name}{sfx}.pt"
    m = swap_matrices()
    if path.exists():
        model.load_state_dict(torch.load(path))
    else:
        steps = args.epochs * int(np.ceil(len(y_fit) / 128))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
        loss_fn = nn.BCEWithLogitsLoss()
        for epoch in range(args.epochs):
            model.train()
            order, total = rng.permutation(len(y_fit)), 0.0
            for i in range(0, len(order), 128):
                b = np.sort(order[i:i + 128])
                y = y_fit[b]
                if args.augment:
                    nb, u = len(b), rng.random(len(b))
                    ys = np.einsum("nlm,nmt->nlt", m[rng.integers(0, len(NAMES), nb)], y)
                    yn = inject(y, rng.integers(0, 9, nb), rng.uniform(args.snr_low, 18, nb), rng.choice(["slow", "white"], nb), rng)
                    if args.real_noise:
                        kk = rng.integers(0, 9, nb)
                        e = segments(train_banks[rng.integers(0, 2)], nb, y.shape[2], rng)
                        e *= (np.sqrt(np.mean(y ** 2, axis=(1, 2))) * 10 ** (-rng.uniform(args.snr_low, 18, nb) / 20))[:, None]
                        yn = np.where((rng.random(nb) < 0.5)[:, None, None], yn, y + A32[:, kk].T[:, :, None] * e[:, None, :])
                    y = np.where((u < 0.25)[:, None, None], ys, np.where((u < 0.5)[:, None, None], yn, y)).astype(np.float32)
                loss = loss_fn(model(torch.from_numpy(y)), torch.from_numpy(l_fit[b]))
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                total += loss.item() * len(b)
            print(f"epoch {epoch + 1:2d}  loss {total / len(order):.4f}  {time.time() - t0:.0f} s", flush=True)
        torch.save(model.state_dict(), path)

    n, t = len(y_val), y_val.shape[2]
    auc, n_cls = macro_auc(l_val, predict(model, y_val))
    rows = [{"condition": "clean", "snr_db": np.nan, "macro_auc": auc}]
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    for kind in ("em", "ma"):
        bank = noise_bank(kind)
        for snr in (0, 6, 12):
            k = rng.integers(0, 9, n)
            e = segments(bank, n, t, rng) * (scale * 10 ** (-snr / 20))[:, None]
            yf = (y_val + A32[:, k].T[:, :, None] * e[:, None, :]).astype(np.float32)
            rows.append({"condition": kind, "snr_db": snr, "macro_auc": macro_auc(l_val, predict(model, yf))[0]})
    c = rng.integers(0, len(NAMES), n)
    rows.append({"condition": "interchange, random pair", "snr_db": np.nan,
                 "macro_auc": macro_auc(l_val, predict(model, np.einsum("nlm,nmt->nlt", m[c], y_val).astype(np.float32)))[0]})
    for j, name in enumerate(NAMES):
        ys = np.einsum("lm,nmt->nlt", m[j], y_val).astype(np.float32)
        rows.append({"condition": "interchange " + name, "snr_db": np.nan, "macro_auc": macro_auc(l_val, predict(model, ys))[0]})
    d = pd.DataFrame(rows)
    d["loss_vs_clean"] = d.macro_auc - auc
    d.to_csv(RESULTS / f"classifier_headroom{tag}{sfx}.csv", index=False)
    print(f"\nmacro AUC over {n_cls} labels, fold 9")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
