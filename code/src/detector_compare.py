"""Step 15: residual detector against the CNN decoders on injected faults (the test the CNN was built for).

PTB-XL fold 9, recorded noise (whole em / ma records) on one electrode at -6 / 0 / 6 / 12 dB, and on two
electrodes at 0 dB. Thresholds: 5 % false alarms on fold 8 without a signal quality note, for every detector.
Detectors: residual (no training), CNN trained with synthetic noise, CNN trained with recorded noise, and the
hybrid: residual decides whether there is a fault, the CNN names the electrode.
Writes results/detector_compare.csv.
"""
import numpy as np
import pandas as pd
import torch

from config import PROCESSED, RESULTS, TRAIN_SOURCE
from isolation_cnn import Decoder, predict
from isolation_learned import A32, fit_whitening
from isolation_linear import load
from isolation_real_noise import noise_bank, segments
from residual import Residual


def main():
    torch.set_num_threads(8)
    res = Residual()
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    fold = meta.strat_fold.values
    wf, dp, _ = fit_whitening(res.cov)
    y_thr = load(np.flatnonzero((fold == 8) & ~res.noted), arr)
    y_val = load(np.flatnonzero(fold == 9), arr)
    cnn = {}
    for name, tag in (("cnn synthetic", ""), ("cnn recorded", "_real")):
        cnn[name] = Decoder(wf, dp)
        cnn[name].load_state_dict(torch.load(RESULTS / "experiments" / f"isolation_cnn{tag}.pt"))

    def scores(y):
        out = {"residual": res.score(y)}
        for name, model in cnn.items():
            p = predict(model, y)
            out[name] = (1 - p[:, 0], p[:, 1:].argmax(axis=1))
        out["hybrid"] = (out["residual"][0], out["cnn recorded"][1])
        return out

    thr = {m: np.quantile(s, 0.95) for m, (s, _) in scores(y_thr).items()}
    rows = [{"method": m, "noise": "clean", "snr_db": np.nan, "electrodes": 0, "detected": (s > thr[m]).mean()}
            for m, (s, _) in scores(y_val).items()]
    n, t = len(y_val), y_val.shape[2]
    scale = np.sqrt(np.mean(y_val ** 2, axis=(1, 2)))
    for ki, kind in enumerate(("em", "ma")):
        bank = noise_bank(kind)
        for snr, count in [(-6, 1), (0, 1), (6, 1), (12, 1), (0, 2)]:
            rng = np.random.default_rng([21, ki, snr + 6, count])
            k = rng.integers(0, 9, n)
            y, ks = y_val.copy(), []
            for c in range(count):
                kc = (k + c * rng.integers(1, 9, n)) % 9
                ks.append(kc)
                e = segments(bank, n, t, rng) * (scale * 10 ** (-snr / 20))[:, None]
                y = y + A32[:, kc].T[:, :, None] * e[:, None, :]
            ks = np.stack(ks, axis=1)
            for m, (s, top) in scores(y.astype(np.float32)).items():
                det, hit = s > thr[m], (top[:, None] == ks).any(axis=1)
                rows.append({"method": m, "noise": kind, "snr_db": snr, "electrodes": count, "detected": det.mean(),
                             "named_a_faulty_electrode": hit.mean(), "detected_and_named": (det & hit).mean()})
            print(kind, snr, count, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "detector_compare.csv", index=False)
    fmt = lambda x: f"{x:.3f}"
    print("\ndetected"); print(d.pivot_table(index=["noise", "electrodes", "snr_db"], columns="method", values="detected", dropna=False).to_string(float_format=fmt))
    print("\ndetected and named"); print(d.pivot_table(index=["noise", "electrodes", "snr_db"], columns="method", values="detected_and_named").to_string(float_format=fmt))


if __name__ == "__main__":
    main()
