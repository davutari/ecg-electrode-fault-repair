"""Week 1, step 4: convolutional decoder in the syndrome domain, same test as isolation_learned.py.

Input channels: the 8 whitened leads (fixed matrix from the training covariance; the first 5 are the parity checks)
and the 9 projections of the parity checks on the electrode signatures. Output: no fault or one of 9 electrodes.
Faults are injected on the fly in half of the training records (electrode uniform, 0-18 dB, slow or white noise).

Fitted on folds 1-7, threshold (5 % false alarms) on clean fold 8, evaluation on fold 9.
Writes results/isolation_cnn.csv, results/isolation_cnn_false_alarm.csv, results/experiments/isolation_cnn.pt.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_learned import A32, P, fit_whitening, inject
from isolation_linear import ELECTRODES, covariance, load


class Decoder(nn.Module):
    def __init__(self, wf, dp, raw_only=False, width=48, n_out=10):
        super().__init__()
        self.register_buffer("wf", torch.tensor(wf))
        self.register_buffer("dp", torch.tensor(dp))
        self.raw_only = raw_only
        c_in = 8 if raw_only else 17
        layers, c = [], c_in
        for c_out, k, s in ((width, 9, 2), (width, 7, 2), (2 * width, 7, 2), (2 * width, 5, 2), (2 * width, 5, 2)):
            layers += [nn.Conv1d(c, c_out, k, s, k // 2, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
            c = c_out
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(3 * c, n_out)

    def forward(self, y):                                   # y: (n, 8, T) in mV
        y = y - y.mean(dim=2, keepdim=True)
        scale = y.pow(2).mean(dim=(1, 2), keepdim=True).sqrt() + 1e-6
        if self.raw_only:
            x = y / scale
        else:
            sf = torch.einsum("pl,nlt->npt", self.wf, y)
            proj = torch.einsum("kp,npt->nkt", self.dp, sf[:, :P])
            x = torch.cat([sf, proj], dim=1) / (sf.pow(2).mean(dim=(1, 2), keepdim=True).sqrt() + 1e-6)
        h = self.body(x)
        # mean, maximum and median over time: the median ignores the QRS complex
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2), h.median(dim=2).values], dim=1))


def predict(model, y, batch=512):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(y), batch):
            out.append(torch.softmax(model(torch.from_numpy(y[i:i + batch])), dim=1).numpy())
    return np.concatenate(out)


def train(model, y_fit, epochs, rng, t0, verbose=True, banks=None, snr_low=0.0):
    """Synthetic faults on the fly in half of the records: electrode uniform, 0-18 dB, slow or white noise."""
    steps = epochs * int(np.ceil(len(y_fit) / 128))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        order, total = rng.permutation(len(y_fit)), 0.0
        for i in range(0, len(order), 128):
            y = y_fit[order[i:i + 128]]
            n = len(y)
            k = rng.integers(0, 9, n)
            faulty = rng.random(n) < 0.5
            snr = rng.uniform(snr_low, 18, n)
            yf = inject(y, k, snr, rng.choice(["slow", "white"], n), rng)
            if banks is not None:                            # recorded noise in half of the faulty records
                from isolation_real_noise import segments
                e = segments(banks[rng.integers(0, len(banks))], n, y.shape[2], rng)
                e *= (np.sqrt(np.mean(y ** 2, axis=(1, 2))) * 10 ** (-snr / 20))[:, None]
                yf = np.where((rng.random(n) < 0.5)[:, None, None], yf, y + A32[:, k].T[:, :, None] * e[:, None, :])
            y = np.where(faulty[:, None, None], yf, y).astype(np.float32)
            target = torch.from_numpy(np.where(faulty, k + 1, 0))
            loss = loss_fn(model(torch.from_numpy(y)), target)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * n
        if verbose:
            print(f"epoch {epoch + 1:2d}  loss {total / len(order):.4f}  {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--alarm", type=float, default=0.05)
    ap.add_argument("--raw_only", action="store_true", help="ablation: leads without whitening and without signatures")
    ap.add_argument("--real_noise", action="store_true",
                    help="half of the training faults use the first half of the recorded em and ma noise, SNR from -6 dB")
    ap.add_argument("--clean_only", action="store_true",
                    help="fit and set the threshold only on records without a signal quality note in ptbxl_database.csv")
    args = ap.parse_args()
    tag = ("_raw" if args.raw_only else "") + ("_real" if args.real_noise else "") + ("_clean" if args.clean_only else "")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    t0 = time.time()

    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit, thr_idx, val = np.flatnonzero(fold <= 7), np.flatnonzero(fold == 8), np.flatnonzero(fold == 9)
    if args.clean_only:
        from real_faults import DB, NOTES
        db = pd.read_csv(DB).set_index("ecg_id").loc[meta.record.astype(int).values]
        noted = db[NOTES].notna().any(axis=1).values
        fit, thr_idx = fit[~noted[fit]], thr_idx[~noted[thr_idx]]
        print(f"records without a note: fit {len(fit)}, threshold {len(thr_idx)}")

    wf, dp, _ = fit_whitening(covariance(arr, np.flatnonzero(fold <= 7)))
    y_fit, y_thr, y_val = load(fit, arr), load(thr_idx, arr), load(val, arr)
    print(f"data in memory, {time.time() - t0:.0f} s")

    model = Decoder(wf, dp, args.raw_only)
    banks = None
    if args.real_noise:
        from isolation_real_noise import noise_bank
        banks = [b[:, :b.shape[1] // 2] for b in (noise_bank("em"), noise_bank("ma"))]
    train(model, y_fit, args.epochs, rng, t0, banks=banks, snr_low=-6.0 if args.real_noise else 0.0)
    torch.save(model.state_dict(), RESULTS / "experiments" / f"isolation_cnn{tag}.pt")

    thr = np.quantile(1 - predict(model, y_thr)[:, 0], 1 - args.alarm)
    fa = 1 - predict(model, y_val)[:, 0] > thr
    labels = meta.iloc[np.sort(val)][classes].values
    alarm_rows = [{"method": "cnn" + tag, "class": "all", "n": len(fa), "false_alarm": fa.mean()}]
    for j, c in enumerate(classes):
        sel = labels[:, j] == 1
        if sel.sum() >= 30:
            alarm_rows.append({"method": "cnn" + tag, "class": c, "n": int(sel.sum()), "false_alarm": fa[sel].mean()})

    rows, n = [], len(y_val)
    for kind in ("slow", "white"):
        for snr in (0, 6, 12):
            for k, name in enumerate(ELECTRODES):
                prob = predict(model, inject(y_val, np.full(n, k), np.full(n, float(snr)), np.full(n, kind), rng).astype(np.float32))
                det, hit = 1 - prob[:, 0] > thr, prob[:, 1:].argmax(axis=1) == k
                rows.append({"method": "cnn" + tag, "noise": kind, "snr_db": snr, "electrode": name, "detected": det.mean(),
                             "isolated": hit.mean(), "detected_and_isolated": (det & hit).mean()})
    df_, fa_ = pd.DataFrame(rows), pd.DataFrame(alarm_rows)
    df_.to_csv(RESULTS / f"isolation_cnn{tag}.csv", index=False)
    fa_.to_csv(RESULTS / f"isolation_cnn_false_alarm{tag}.csv", index=False)

    fmt = lambda v: f"{v:.3f}"
    print("\nmean over 9 electrodes")
    print(df_.groupby(["noise", "snr_db"])[["detected", "isolated", "detected_and_isolated"]].mean().to_string(float_format=fmt))
    print("\nper electrode, slow noise: detected and isolated")
    print(df_[df_.noise == "slow"].pivot(index="electrode", columns="snr_db", values="detected_and_isolated").reindex(ELECTRODES).to_string(float_format=fmt))
    print("\nfalse alarms on clean fold 9")
    print(fa_.sort_values("false_alarm", ascending=False)[["class", "n", "false_alarm"]].to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
