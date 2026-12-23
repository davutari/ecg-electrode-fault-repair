"""How the nine electrodes enter the eight independent leads, and the views of a recording that do not contain given electrodes.

Leads I, II, V1 to V6. An extra potential E at electrode k changes the leads by a_k E, the k-th column of A; a limb electrode enters every precordial
lead through the Wilson central terminal. The view without the set V is R_V y with R_V A_V = 0: it does not depend on what the electrodes in V recorded.
"""
import itertools

import numpy as np
from scipy.linalg import null_space

LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
ELECTRODES = ["RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6"]
A = np.zeros((8, 9))
A[0, [0, 1]] = [-1, 1]                                              # I = LA - RA
A[1, [0, 2]] = [-1, 1]                                              # II = LL - RA
A[2:, :3] = -1 / 3                                                  # Vi = vi - (RA + LA + LL) / 3
A[2:, 3:] = np.eye(6)

VIEWS = [(k,) for k in range(9)] + list(itertools.combinations(range(9), 2))      # 9 views without one electrode, 36 without two
PAIR = np.diag(np.arange(9))                                        # PAIR[s, j]: position of the view without s and j; PAIR[s, s]: of the view without s alone
for _i, _v in enumerate(VIEWS[9:]):
    PAIR[_v[0], _v[1]] = PAIR[_v[1], _v[0]] = 9 + _i
OTHER = [[j for j in range(9) if j != s] for s in range(9)]


def view_matrix(removed, cov):
    """R_V: conditional mean of the leads given the coordinates that the removed electrodes cannot reach (cov: lead covariance of clean ECGs)."""
    b = null_space(A[:, list(removed)].T).T
    return cov @ b.T @ np.linalg.inv(b @ cov @ b.T) @ b


def add(x, k, e):
    """Recording x, (n, 8, T), with the extra potential e, (n, T), at electrode k, (n,)."""
    return (x + A.astype(np.float32)[:, k].T[:, :, None] * e[:, None, :]).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    c = rng.normal(size=(8, 20))
    c = c @ c.T
    for v in VIEWS:
        r = view_matrix(v, c)
        assert np.abs(r @ A[:, list(v)]).max() < 1e-9 and np.abs(r @ r - r).max() < 1e-8 and np.linalg.matrix_rank(r) == 8 - len(v)
    assert all(set(VIEWS[PAIR[s, j]]) == {s, j} for s in range(9) for j in range(9))
    print("test passed: 45 views, each blind to its electrodes, projections of rank 7 and 6")
