"""Section 6 stability metrics.

Every metric is computed on held-out patients (section 2). Every metric has a
null (section 6.6) -- a metric reported without one is not reported.
"""
import numpy as np
import torch
from scipy.linalg import subspace_angles
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------- directions
def unit_cols(W):
    return W / np.linalg.norm(W, axis=0, keepdims=True).clip(1e-8)


def cosine_matrix(Wa, Wb):
    """(D,F) x (D,F) -> (F,F) cosine between decoder columns."""
    return unit_cols(Wa).T @ unit_cols(Wb)


def mmcs(cos):
    """6.1 Mean max cosine similarity: for each column of A, best match in B."""
    best = cos.max(axis=1)
    return dict(mean=float(best.mean()), median=float(np.median(best)),
                frac_gt_0_9=float((best > 0.9).mean()), values=best)


def hungarian_pairs(cos):
    """6.2 One-to-one matching maximising total cosine."""
    ia, ib = linear_sum_assignment(-cos)
    return ia, ib, cos[ia, ib]


# ------------------------------------------------------------- correlations
class StreamingPearson:
    """Pearson r for a fixed set of matched feature pairs, accumulated in one pass.

    A dense held-out z matrix would be 97k x 1600 fp32 = 621 MB; this is O(F).
    """

    def __init__(self, n_pairs):
        z = np.zeros(n_pairs, dtype=np.float64)
        self.n = 0
        self.sa, self.sb = z.copy(), z.copy()
        self.saa, self.sbb, self.sab = z.copy(), z.copy(), z.copy()

    def update(self, a, b):
        """a, b: (batch, n_pairs) matched activations."""
        self.n += a.shape[0]
        self.sa += a.sum(0)
        self.sb += b.sum(0)
        self.saa += (a * a).sum(0)
        self.sbb += (b * b).sum(0)
        self.sab += (a * b).sum(0)

    def result(self):
        n = self.n
        cov = self.sab - self.sa * self.sb / n
        va = self.saa - self.sa ** 2 / n
        vb = self.sbb - self.sb ** 2 / n
        den = np.sqrt(np.clip(va, 0, None) * np.clip(vb, 0, None))
        r = np.divide(cov, den, out=np.zeros_like(cov), where=den > 1e-12)
        return r


# ------------------------------------------------------------ top-k overlap
def topk_jaccard(act_a, act_b, pairs_a, pairs_b, ks, record_of):
    """6.3 Jaccard of top-k activating RECORDS per matched pair.

    Deduplicated by record first (section 10): overlapping windows from one
    record are near-identical and would inflate the overlap.
    """
    # window -> record max, so each record contributes once
    recs = np.unique(record_of)
    r_index = {r: i for i, r in enumerate(recs)}
    ri = np.array([r_index[r] for r in record_of])
    n_rec = len(recs)

    order = np.argsort(ri, kind="stable")
    bounds = np.searchsorted(ri[order], np.arange(n_rec + 1))

    def per_record(act):
        a = act[order]
        return np.stack([a[bounds[i]:bounds[i + 1]].max(0) for i in range(n_rec)])

    A, B = per_record(act_a), per_record(act_b)
    out = {}
    for k in ks:
        kk = min(k, n_rec)
        ta = np.argpartition(-A[:, pairs_a], kk - 1, axis=0)[:kk]
        tb = np.argpartition(-B[:, pairs_b], kk - 1, axis=0)[:kk]
        j = np.empty(len(pairs_a))
        for i in range(len(pairs_a)):
            sa, sb = set(ta[:, i].tolist()), set(tb[:, i].tolist())
            j[i] = len(sa & sb) / len(sa | sb)
        out[k] = j
    return out


# --------------------------------------------------------- principal angles
def principal_angles(Wa, Wb, idx_a, idx_b, n_report=10):
    """6.4 Angles between the decoder spans of two selected feature sets."""
    ang = subspace_angles(Wa[:, idx_a], Wb[:, idx_b])
    ang = np.sort(np.degrees(ang))
    return dict(angles=ang[:n_report].tolist(),
                frac_below_30=float((ang < 30).mean()),
                mean=float(ang.mean()))


# -------------------------------------------------------------------- nulls
def permuted_pairs(n_features, rng):
    """6.6 Shuffled correspondence: the floor for every matched metric."""
    return np.arange(n_features), rng.permutation(n_features)


def random_decoder(d_in, n_features, seed):
    """6.6 Untrained SAE decoder, same shapes, unit-norm columns."""
    g = np.random.default_rng(seed)
    W = g.standard_normal((d_in, n_features))
    return unit_cols(W)
