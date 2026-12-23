"""Outputs of the unchanged classifier on electrode-null views (feasibility, development folds only).

View S of a recording y is R_S y, the best linear estimate of the eight independent leads from the directions
orthogonal to the signatures of the electrodes in S. R_S a_k = 0 for every k in S, so the output for view S does not
depend on what electrode k recorded, whatever the waveform. S runs over the empty set, 9 single electrodes and 36
pairs. The outputs are saved per fold and seed; no threshold, quantile or decision is computed here.

Usage: integrity_views.py --fold 8 --seed 0            writes results/novelty/integrity_views_f8_s0.npz
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import null_space

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier_headroom import build  # noqa: E402
from config import PROCESSED, PTBXL_DIR, RESULTS, TRAIN_SOURCE  # noqa: E402
from isolation_linear import A, covariance, load  # noqa: E402

NOTES = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
VIEWS = [()] + [(k,) for k in range(9)] + list(itertools.combinations(range(9), 2))


def view_matrix(s, cov):
    """R_S: conditional mean of the leads given the coordinates that the electrodes in S cannot reach."""
    if not s:
        return np.eye(8)
    b = null_space(A[:, list(s)].T).T
    return cov @ b.T @ np.linalg.inv(b @ cov @ b.T) @ b


def outputs(model, y, matrices, batch=512):
    """Sigmoid outputs, shape (views, records, labels)."""
    mean = y.mean(axis=2, keepdims=True)
    yc = y - mean
    out = []
    model.eval()
    with torch.no_grad():
        for r in matrices:
            r = torch.from_numpy(r.astype(np.float32))
            out.append(np.concatenate([
                torch.sigmoid(model(torch.einsum("lm,nmt->nlt", r, torch.from_numpy(yc[i:i + batch]))
                                    + torch.from_numpy(mean[i:i + batch]))).numpy()
                for i in range(0, len(y), batch)]))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    assert args.fold <= 9, "fold 10 is spent and closed"
    torch.set_num_threads(args.threads)
    meta = pd.read_parquet(PROCESSED / f"{TRAIN_SOURCE}_meta.parquet")
    arr = np.load(PROCESSED / f"{TRAIN_SOURCE}_X.npy", mmap_mode="r")
    classes = list(meta.columns[meta.columns.get_loc("AF"):meta.columns.get_loc("STE") + 1])
    fold = meta.strat_fold.values
    fit = np.flatnonzero(fold <= 7)
    cache = RESULTS / "novelty" / "integrity_cov.npy"
    if cache.exists():
        cov = np.load(cache)
    else:
        cov = covariance(arr, fit)
        np.save(cache, cov)
    idx = np.sort(np.flatnonzero(fold == args.fold))
    y = load(idx, arr)
    db = pd.read_csv(PTBXL_DIR / "ptbxl_database.csv").set_index("ecg_id").loc[meta.record.astype(int).values[idx]]
    note = db[NOTES].notna().values
    mats = [view_matrix(s, cov) for s in VIEWS]
    for s, r in zip(VIEWS, mats):
        assert not s or np.abs(r @ A[:, list(s)]).max() < 1e-9
    model = build("cnn", len(classes))
    sfx = "" if args.seed == 0 else f"_s{args.seed}"
    model.load_state_dict(torch.load(RESULTS / "experiments" / f"classifier_augreal{sfx}.pt"))
    t0 = time.time()
    p = outputs(model, y, mats)
    np.savez_compressed(RESULTS / "novelty" / f"integrity_views_f{args.fold}_s{args.seed}.npz", p=p.astype(np.float32),
                        labels=meta.iloc[idx][classes].values.astype(np.int8), note=note, classes=np.array(classes),
                        patient=db.patient_id.values, ecg=db.index.values)
    print(f"fold {args.fold} seed {args.seed}: {len(y)} records, {len(VIEWS)} views, {time.time() - t0:.0f} s, "
          f"records with any quality note {note.any(axis=1).sum()}")


if __name__ == "__main__":
    main()
