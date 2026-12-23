"""Worst-case waveforms on one electrode, found by gradient descent on fold 9 recordings; RMS at most 6 dB above that of the recording.

remove   one positive decision per recording: the waveform removes the finding from the deployed classifier; the fault decoder is kept silent
create   one negative decision per recording: the waveform creates a finding; the fault decoder is kept silent
block    one positive decision that is guaranteed or certified on the clean recording: the waveform keeps the certificate from being issued

The error level of the certificate cannot be attacked: the statistic of the disturbed electrode does not contain what the electrode recorded. The attack "block" shows how far an
artefact can lower the certified share towards the guaranteed share of Theorem 2.
Usage: worst_case.py --aim remove --arch cnn --seed 0 --n 240 --steps 50
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from certificate import evidence
from geometry import A, OTHER, PAIR, VIEWS
from models import System
from reader import Reader
from recordings import PTBXL
from study import COV, Fitted, folder, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aim", choices=["remove", "create", "block"], required=True)
    ap.add_argument("--arch", choices=["cnn", "resnet"], default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--snr", type=float, default=-6.0)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0, d, f = time.time(), PTBXL(), folder(a.arch, a.seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    C = F.methods.C
    h0, l0, dec, _, _, _ = F.test(f / "arrays", "clean")
    base = np.load(f / "arrays" / "test_clean.npz")["H"]
    rng = np.random.default_rng({"remove": 77, "create": 78, "block": 79}[a.aim])
    k_all = rng.integers(0, 9, len(dec))
    cand = ~dec if a.aim == "create" else dec
    if a.aim == "block":                                            # only decisions that the unknown electrode alone does not prevent
        rp, _ = C.refuted(h0, l0)
        cand = cand & rp[k_all, np.arange(len(dec))]
    rec = np.sort(rng.permutation(np.flatnonzero(cand.any(axis=1)))[: a.n])
    lab = np.array([rng.choice(np.flatnonzero(cand[i])) for i in rec])
    k, idx = k_all[rec], torch.arange(len(rec))
    S = System(a.arch, a.seed, np.load(COV))
    S.threshold = float(np.load(f / "arrays" / "fold8.npz")["threshold"])
    for model in (S.classifier, S.decoder):
        for p in model.parameters():
            p.requires_grad_(False)
    x = d.signals("test")[rec]
    X, ak = torch.from_numpy(x), torch.from_numpy(A.astype(np.float32)[:, k].T.copy())[:, :, None]
    rms = torch.from_numpy((np.sqrt(np.mean(x ** 2, axis=(1, 2))) * 10 ** (-a.snr / 20)).astype(np.float32))[:, None]
    torch.manual_seed(5)
    e = (0.05 * rms * torch.randn(len(rec), x.shape[2])).requires_grad_(True)
    opt = torch.optim.Adam([e], lr=0.03)
    column, limit = torch.from_numpy(np.flatnonzero(F.use)[lab]), float(np.log(S.threshold / (1 - S.threshold)))
    tau = torch.from_numpy(F.tau[F.use][lab].astype(np.float32))
    R = [torch.from_numpy(m) for m in S.matrices]
    r = F.reader                                                    # weights of the reader for the label of each recording, (45, n, width + 1)
    W = torch.from_numpy((r.W[:, :, lab] * (r.b[lab] / r.s[:, None, lab])).transpose(0, 2, 1).astype(np.float32))
    off, mu, sd = [torch.from_numpy(np.asarray(q, np.float32)) for q in (r.a[lab], r.mu, r.sd)]
    fixed = torch.from_numpy(h0[:, rec, lab].astype(np.float32))    # views that contain the disturbed electrode do not depend on the waveform
    crit = torch.from_numpy(C.c_positive[:, lab].astype(np.float32))

    def loss_of(y):
        if a.aim != "block":
            m = (1 if a.aim == "remove" else -1) * (S.classifier(y)[idx, column] - tau)
            q = S.decoder(y)
            alarm = torch.logsumexp(q[:, 1:], dim=1) - q[:, 0]
            return (m.clamp(min=-6) + 2.0 * torch.relu(alarm - limit + 1.5)).sum(), m
        mean = y.mean(dim=2, keepdim=True)
        yc, h, lam = y - mean, fixed.clone(), []
        for v, pair in enumerate(VIEWS):
            i = torch.from_numpy(np.flatnonzero([q not in pair for q in k]))
            if v >= 9 and len(i):
                z = (S.hidden(torch.einsum("lm,nmt->nlt", R[v], yc[i])) - mu) / sd
                h = h.index_put((torch.full((len(i),), v), i), (z * W[v, i, :-1]).sum(dim=1) + W[v, i, -1] + off[i])
        for s in range(9):
            q = torch.log_softmax(S.decoder(torch.einsum("lm,nmt->nlt", R[s], yc) + mean), dim=1)
            lam.append((q[:, 1:10] - q[:, :1]).clamp(-C.m, C.M))
        t = torch.stack([torch.stack([h[PAIR[s, j]] + lam[s][:, j] for j in OTHER[s]]).amax(dim=0) - crit[s] for s in range(9)])
        t = t + 1e3 * torch.from_numpy(np.eye(9, dtype=np.float32)[:, k])           # the hypothesis of the disturbed electrode does not change
        m = t.amin(dim=0)
        return m.clamp(min=-1).sum(), m

    for step in range(a.steps):
        loss, m = loss_of(X + ak * e[:, None, :])
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            e.mul_(torch.clamp(rms / e.pow(2).mean(dim=1, keepdim=True).sqrt(), max=1.0))
        if step % 10 == 0 or step == a.steps - 1:
            print(f"step {step:3d}  margin to the decision, mean {m.mean().item():.2f}, below 0 {(m < 0).float().mean().item():.2f}  {time.time() - t0:.0f} s", flush=True)
    e = e.detach().numpy()
    y = (x + ak.numpy() * e[:, None, :]).astype(np.float32)
    H = S.features(y, [np.flatnonzero(~np.isin(k, v)) for v in VIEWS], base[:, rec])
    h, lam = r(H), evidence(S.decoder_views(y))
    alarm = S.alarm(y)[0] > S.threshold
    res, rp, rn = F.methods(h, lam, F.cut(S.margin(y)), F.cut(S.margin(S.repair(y))), k, alarm)
    i, side = np.arange(len(rec)), int(a.aim == "create")            # certificates of the kind that is right for the clean recording
    g = C.guaranteed(h0[:, rec], l0[:, rec])[side]
    assert ((rp, rn)[side].all(axis=0)[i, lab] >= g[k, i, lab]).all(), "Theorem 2 violated"
    rows = [dict(aim=a.aim, method=n, decisions=len(i), certified_right=(q if a.aim == "create" else p)[i, lab].mean(), certified_wrong=(p if a.aim == "create" else q)[i, lab].mean()) for n, (p, q) in res.items()]
    t = pd.DataFrame(rows)
    t["guaranteed"], t["alarms"], t["rms_ratio"] = g[k, i, lab].mean(), alarm.mean(), np.median(np.sqrt((e ** 2).mean(axis=1)) / np.sqrt(np.mean(x ** 2, axis=(1, 2))))
    t.to_csv(f / f"worst_{a.aim}.csv", index=False)
    save(f / "arrays" / f"worst_{a.aim}.npz", rec=rec, lab=lab, k=k, e=e.astype(np.float32))
    print(t.round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
