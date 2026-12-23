"""Reader: log-odds of a positive clean decision given a view, from the last hidden layer of the unchanged classifier.

Ridge regression of the decision margin, clipped to +-4, on the hidden layer, one regression per view; then one residual standard deviation per view and label and
a logistic regression of the decision per label, pooled over the 36 pair views, on other recordings. Targets are margins of the classifier itself: no diagnosis
is used. The certificate stays valid for any reader; a poor one only certifies less.
"""
import numpy as np

CLIP, PENALTY = 4.0, 0.25                                           # margins in log-odds; ridge penalty per fitting recording (standardised features)


def logistic(x, d, prior=1.0):
    """Offset and slope per label by Newton steps; x, d: (n, L)."""
    a, b = np.full(x.shape[1], -2.0), np.ones(x.shape[1])
    for _ in range(40):
        q = 1 / (1 + np.exp(-np.clip(a + b * x, -30, 30)))
        w = q * (1 - q) + 1e-9
        ga, gb = (d - q).sum(axis=0), ((d - q) * x).sum(axis=0) - prior * (b - 1)
        haa, hab, hbb = w.sum(axis=0), (w * x).sum(axis=0), (w * x * x).sum(axis=0) + prior
        det = haa * hbb - hab ** 2
        a, b = a + np.clip((hbb * ga - hab * gb) / det, -2, 2), b + np.clip((haa * gb - hab * ga) / det, -1, 1)
    return a, b


class Reader:
    def __init__(self, mu, sd, W, s, a, b):
        self.mu, self.sd, self.W, self.s, self.a, self.b = mu, sd, W, s, a, b

    @classmethod
    def fit(cls, blocks, H_scale, margin_scale, penalty=PENALTY):
        """blocks: list of (features (45, n, width), decision margins of the clean target recording (n, L)), decision = margin > 0."""
        n, views = sum(H.shape[1] for H, _ in blocks), len(blocks[0][0])
        total = sum(q.astype(np.float64).sum(axis=0) for H, _ in blocks for q in H)
        mu = total / (views * n)
        sd = np.sqrt(sum(((q.astype(np.float64) - mu) ** 2).sum(axis=0) for H, _ in blocks for q in H) / (views * n)) + 1e-3
        target, W = np.clip(np.concatenate([m for _, m in blocks]), -CLIP, CLIP), []
        for v in range(views):
            x = np.concatenate([cls._design(H[v], mu, sd) for H, _ in blocks])
            pen = penalty * n * np.eye(x.shape[1])
            pen[-1, -1] = 0
            W.append(np.linalg.solve(x.T @ x + pen, x.T @ target))
        return cls(mu, sd, np.stack(W), None, None, None).scaled(H_scale, margin_scale)

    def scaled(self, H, margin, truth=None):
        """The same regression with residual standard deviations and logistic scale from other recordings. truth: what the log-odds refer to, the decision margin > 0 unless given."""
        g = self.predict(H)
        s = np.sqrt(np.mean((g - np.clip(margin, -CLIP, CLIP)) ** 2, axis=1))
        d = np.tile(margin > 0 if truth is None else truth, (36, 1)).astype(float)
        return Reader(self.mu, self.sd, self.W, s, *logistic((g / s[:, None])[9:].reshape(-1, g.shape[2]), d))

    @staticmethod
    def _design(q, mu, sd):
        return np.concatenate([(q.astype(np.float64) - mu) / sd, np.ones((len(q), 1))], axis=1)

    def predict(self, H):
        return np.stack([self._design(q, self.mu, self.sd) @ w for q, w in zip(H, self.W)])

    def __call__(self, H):
        """h(V, recording, label), (45, n, L)."""
        return self.a + self.b * self.predict(H) / self.s[:, None]

    def save(self, path):
        np.savez_compressed(path, mu=self.mu, sd=self.sd, W=self.W.astype(np.float32), s=self.s, a=self.a, b=self.b)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["mu"], z["sd"], z["W"].astype(np.float64), z["s"], z["a"], z["b"])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(20, 3))
    make = lambda n: (lambda x: (np.stack([x + rng.normal(0, 0.3, x.shape) for _ in range(45)]).astype(np.float16), x @ truth - 3))(rng.normal(size=(n, 20)))
    (H1, m1), (H2, m2), (H3, m3) = make(1500), make(600), make(1500)
    h = Reader.fit([(H1, m1)], H2, m2, penalty=0.001)(H3)
    p, d = 1 / (1 + np.exp(-h[9:].reshape(-1, 3))), np.tile(m3 > 0, (36, 1))
    for lo, hi in ((0.1, 0.3), (0.4, 0.6), (0.7, 0.9)):
        sel = (p > lo) & (p < hi)
        assert abs(p[sel].mean() - d[sel].mean()) < 0.08, (lo, p[sel].mean(), d[sel].mean())
    assert np.allclose(h, Reader.fit([(H1[:, :700], m1[:700]), (H1[:, 700:], m1[700:])], H2, m2, penalty=0.001)(H3))
    print("test passed: log-odds of the reader are calibrated on new recordings; blocks give the same reader")
