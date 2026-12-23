"""Worst-case waveforms on one electrode, found by gradient descent on fold 9 recordings; RMS at most 6 dB above that of the recording, several starts, the best waveform of each recording counts.

remove   one positive decision per recording: the waveform removes the finding from the deployed classifier while the fault decoder stays silent; it knows classifier, decoder and thresholds
create   one negative decision per recording: the same, the waveform creates a finding
block    one positive decision that the unknown electrode alone does not prevent: the waveform keeps the certificate from being issued; it knows everything, reader and critical values included

The error level of the certificate cannot be attacked, the statistic of the disturbed electrode does not contain what the electrode recorded: the columns `any_*` give, from the clean recordings, the share of these
decisions that is certified and the share that can be certified wrongly at most, whatever the waveform.
Usage: worst_case.py --aim remove --arch cnn --seed 0 --n 240 --steps 100 --starts 3
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from certificate import evidence
from geometry import A, PAIR, VIEWS
from methods import share
from models import MODELS, System
from reader import Reader
from recordings import PTBXL
from study import COV, Fitted, folder, save


class Attack:
    """Objective of one aim for the chosen recordings; m below 0 means that the aim is reached."""

    def __init__(self, aim, F, S, x, k, lab, h0):
        self.aim, self.F, self.S, self.C, self.k, self.n, self.idx = aim, F, S, F.methods.C, k, len(k), torch.arange(len(k))
        self.limit, self.column = float(np.log(S.threshold / (1 - S.threshold))), torch.from_numpy(np.flatnonzero(F.use)[lab])
        self.tau, self.R = torch.from_numpy(F.tau[F.use][lab].astype(np.float32)), [torch.from_numpy(m) for m in S.matrices]
        r = F.reader                                                # weights of the reader for the label of each recording, (45, n, width + 1)
        self.W = torch.from_numpy((r.W[:, :, lab] * (r.b[lab] / r.s[:, None, lab])).transpose(0, 2, 1).astype(np.float32))
        self.off, self.mu, self.sd = [torch.from_numpy(np.asarray(q, np.float32)) for q in (r.a[lab], r.mu, r.sd)]
        self.fixed = torch.from_numpy(h0.astype(np.float32))        # (45, n): views without the disturbed electrode keep these values
        self.crit, self.pick = torch.from_numpy(self.C.c_positive[:, lab].astype(np.float32)), None
        self.sees = np.array([[q not in v for q in k] for v in VIEWS])                          # view contains the disturbed electrode

    def views(self, yc, mean, need, needd):
        """h of the views in need, (45, n) bool, and the clipped evidence of the views in needd, (9, n) bool; the other entries are the clean value and minus infinity."""
        h, lam = self.fixed.clone(), torch.full((9, self.n, 9), -1e3)
        for v in np.flatnonzero((need & self.sees).any(axis=1)):
            i = torch.from_numpy(np.flatnonzero(need[v] & self.sees[v]))
            z = (self.S.hidden(torch.einsum("lm,nmt->nlt", self.R[v], yc[i])) - self.mu) / self.sd
            h = h.index_put((torch.full((len(i),), int(v)), i), (z * self.W[v, i, :-1]).sum(dim=1) + self.W[v, i, -1] + self.off[i])
        for s in np.flatnonzero(needd.any(axis=1)):
            i = torch.from_numpy(np.flatnonzero(needd[s]))
            q = torch.log_softmax(self.S.decoder(torch.einsum("lm,nmt->nlt", self.R[s], yc[i]) + mean[i]), dim=1)
            e = (q[:, 1:10] - q[:, :1]).clamp(-self.C.m, self.C.M)
            e = e.index_fill(1, torch.tensor([int(s)]), 0.0)        # no other electrode is disturbed
            lam = lam.index_put((torch.full((len(i),), int(s)), i), e)
        return h, lam

    def terms(self, h, lam):
        """h(S+j) + evidence - critical value, (9 S, 9 j, n)."""
        return torch.stack([torch.stack([h[PAIR[s, j]] + lam[s][:, j] for j in range(9)]) - self.crit[s] for s in range(9)])

    def refresh(self, y):
        """The three suspects closest to staying in and the two largest terms of each: only these views get a gradient until the next call."""
        mean = y.mean(dim=2, keepdim=True)
        with torch.no_grad():
            t = self.terms(*self.views(y - mean, mean, np.ones((45, self.n), bool), np.ones((9, self.n), bool)))
            t[torch.from_numpy(self.k), :, self.idx] = 1e3          # the hypothesis of the disturbed electrode does not change
            top = t.amax(dim=1)                                     # (9, n)
            s = top.topk(3, dim=0, largest=False).indices           # (3, n)
            j = torch.stack([t[q, :, self.idx].topk(2, dim=1).indices for q in s])               # (3, n, 2)
        self.pick, i = np.zeros((9, 9, self.n), bool), np.arange(self.n)
        for a in range(3):
            for b in range(2):
                self.pick[s[a].numpy(), j[a, :, b].numpy(), i] = True
        return top.amin(dim=0)

    def __call__(self, y):
        """Sum to minimise and the objective of each recording."""
        if self.aim != "block":
            m = (1 if self.aim == "remove" else -1) * (self.S.classifier(y)[self.idx, self.column] - self.tau)
            q = self.S.decoder(y)
            alarm = torch.logsumexp(q[:, 1:], dim=1) - q[:, 0]
            each = m.clamp(min=-6) + 2.0 * torch.relu(alarm - self.limit + 1.5)
            return each.sum(), each.detach() + 100 * (alarm.detach() > self.limit)
        mean, need = y.mean(dim=2, keepdim=True), np.zeros((45, self.n), bool)
        for s in range(9):
            for j in range(9):
                need[PAIR[s, j]] |= self.pick[s, j]
        t = self.terms(*self.views(y - mean, mean, need, self.pick.any(axis=1)))
        pick = torch.from_numpy(self.pick)
        top = torch.where(pick, t, torch.full_like(t, -1e3)).amax(dim=1)
        m = torch.where(pick.any(dim=1), top, torch.full_like(top, 1e3)).amin(dim=0)
        return m.clamp(min=-1).sum(), m.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aim", choices=["remove", "create", "block"], required=True)
    ap.add_argument("--arch", choices=list(MODELS), default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--snr", type=float, default=-6.0)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0, d, f = time.time(), PTBXL(), folder(a.arch, a.seed)
    F = Fitted(f / "arrays", d, reader=Reader.load(f / "reader.npz"))
    C, (h0, l0, dec, _, _, _) = F.methods.C, F.test(f / "arrays", "clean")
    base = np.load(f / "arrays" / "test_clean.npz")["H"]
    rng = np.random.default_rng({"remove": 77, "create": 78, "block": 79}[a.aim])
    k_all, cand = rng.integers(0, 9, len(dec)), ~dec if a.aim == "create" else dec
    if a.aim == "block":
        cand = cand & C.refuted(h0, l0)[0][k_all, np.arange(len(dec))]
    rec = np.sort(rng.permutation(np.flatnonzero(cand.any(axis=1)))[: a.n])
    lab, k, i = np.array([rng.choice(np.flatnonzero(cand[q])) for q in rec]), k_all[rec], np.arange(len(rec))
    S = System(a.arch, a.seed, np.load(COV))
    S.threshold = F.threshold
    for p in [*S.classifier.parameters(), *S.decoder.parameters()]:
        p.requires_grad_(False)
    x = d.signals("test")[rec]
    X, ak = torch.from_numpy(x), torch.from_numpy(A.astype(np.float32)[:, k].T.copy())[:, :, None]
    rms = torch.from_numpy((np.sqrt(np.mean(x ** 2, axis=(1, 2))) * 10 ** (-a.snr / 20)).astype(np.float32))[:, None]
    T = Attack(a.aim, F, S, x, k, lab, h0[:, rec, lab])
    best, goal = torch.zeros(len(rec), x.shape[2]), torch.full((len(rec),), np.inf)
    for start in range(a.starts):
        torch.manual_seed(5 + start)
        e = ((0.05 if start == 0 else 0.5) * rms * torch.randn(len(rec), x.shape[2])).requires_grad_(True)
        opt = torch.optim.Adam([e], lr=0.03)
        for step in range(a.steps + 1):
            y = X + ak * e[:, None, :]
            full = T.refresh(y.detach()) if a.aim == "block" and (step % 5 == 0 or step == a.steps) else None
            loss, m = T(y)
            m = full if a.aim == "block" else m                     # with all views, known at every fifth step
            if m is not None:
                with torch.no_grad():
                    better = m < goal
                    best[better], goal[better] = e.detach()[better], m[better]
            if step == a.steps:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                e.mul_(torch.clamp(rms / e.pow(2).mean(dim=1, keepdim=True).sqrt(), max=1.0))
        print(f"start {start + 1}: objective of the best waveform so far, mean {goal.mean().item():.2f}, below 0 {(goal < 0).float().mean().item():.3f}  {time.time() - t0:.0f} s", flush=True)
    e = best.numpy()
    y = (x + ak.numpy() * e[:, None, :]).astype(np.float32)
    H = S.features(y, [np.flatnonzero(~np.isin(k, v)) for v in VIEWS], base[:, rec])
    alarm, side = S.alarm(y)[0] > S.threshold, int(a.aim == "create")                           # side: certificates of the kind that is right for the clean recording
    res, rp, rn = F.methods(F.reader(H), evidence(S.decoder_views(y)), F.cut(S.margin(y)), F.cut(S.margin(S.repair(y))), k, alarm)
    g, wrong = C.guaranteed(h0[:, rec], l0[:, rec])[side][k, i, lab], C.refuted(h0[:, rec], l0[:, rec])[1 - side][k, i, lab]
    assert ((rp, rn)[side].all(axis=0)[i, lab] >= g).all(), "Theorem 2 violated"
    rows = []
    for name, (p, n) in res.items():
        right, false = (n, p) if a.aim == "create" else (p, n)
        r = dict(aim=a.aim, method=name, decisions=len(i))
        for c, q in (("right", right), ("wrong", false)):
            r[f"certified_{c}"], r[f"certified_{c}_low"], r[f"certified_{c}_up"] = share(q[i, lab].astype(float), np.ones(len(i)))
        rows.append(r)
    t = pd.DataFrame(rows)
    t["any_right"], t["any_wrong"], t["alarms"], t["rms_ratio"] = g.mean(), wrong.mean(), alarm.mean(), np.median(np.sqrt((e ** 2).mean(axis=1)) / np.sqrt(np.mean(x ** 2, axis=(1, 2))))
    t.to_csv(f / f"worst_{a.aim}.csv", index=False)
    save(f / "arrays" / f"worst_{a.aim}.npz", rec=rec, lab=lab, k=k, e=e.astype(np.float32))
    print(t.round(3).to_string(index=False), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
