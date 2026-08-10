"""TopK sparse autoencoder (section 5).

TopK rather than L1 by design: an L1 coefficient interacts with the seed, which
would contaminate the very measurement this project makes. TopK fixes L0 by
construction, so a seed difference is a seed difference.

    z = TopK(W_e (x - b_pre))
    x_hat = W_d z + b_pre

Decoder columns are unit-norm; W_e is initialised as W_d.T; b_pre is initialised
to the geometric median of the activations. Activations are scaled globally so
E[||x||] = sqrt(D) -- NOT per-feature standardisation, which would destroy the
geometry under study.
"""
import numpy as np
import torch
import torch.nn as nn


def geometric_median(X, iters=100, tol=1e-7):
    """Weiszfeld. X: (n, d) torch float32."""
    y = X.mean(0)
    for _ in range(iters):
        d = torch.norm(X - y, dim=1).clamp_min(1e-8)
        w = 1.0 / d
        y_new = (w[:, None] * X).sum(0) / w.sum()
        if torch.norm(y_new - y) < tol:
            return y_new
        y = y_new
    return y


class TopKSAE(nn.Module):
    def __init__(self, d_in, n_features, k, b_pre_init=None, seed=0):
        super().__init__()
        self.d_in, self.n_features, self.k = d_in, n_features, k
        g = torch.Generator().manual_seed(seed)

        # Decoder: (d_in, n_features), unit-norm columns.
        W_d = torch.randn(d_in, n_features, generator=g)
        W_d /= W_d.norm(dim=0, keepdim=True)
        self.W_d = nn.Parameter(W_d)
        self.W_e = nn.Parameter(W_d.T.clone())          # section 5: W_e init = W_d.T
        self.b_pre = nn.Parameter(
            torch.zeros(d_in) if b_pre_init is None else b_pre_init.clone())

    def encode(self, x):
        pre = (x - self.b_pre) @ self.W_e.T             # (b, F)
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre).scatter_(-1, idx, vals)
        return z, pre, idx

    def forward(self, x):
        z, pre, idx = self.encode(x)
        return z @ self.W_d.T + self.b_pre, z, pre, idx

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_d.data /= self.W_d.data.norm(dim=0, keepdim=True).clamp_min(1e-8)


def auxk_loss(sae, x, x_hat, pre, dead_mask, k_aux):
    """AuxK (section 5): let dead features reconstruct the residual.

    Without this, features that stop firing never recover and the dead fraction
    inflates the apparent instability for reasons unrelated to the seed.
    """
    n_dead = int(dead_mask.sum())
    if n_dead == 0:
        return torch.zeros((), device=x.device)
    k_aux = min(k_aux, n_dead)
    pre_dead = pre.masked_fill(~dead_mask, float("-inf"))
    vals, idx = torch.topk(pre_dead, k_aux, dim=-1)
    z_aux = torch.zeros_like(pre).scatter_(-1, idx, vals)
    residual = x - x_hat.detach()
    return ((z_aux @ sae.W_d.T - residual) ** 2).sum(-1).mean()


def explained_variance(x, x_hat):
    return (1 - (x - x_hat).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()


class ActivationScaler:
    """Global scale so E[||x||] = sqrt(D). One scalar; geometry is preserved."""

    def __init__(self, sample):
        d = sample.shape[1]
        self.scale = float(np.sqrt(d) / np.linalg.norm(sample, axis=1).mean())

    def __call__(self, x):
        return x * self.scale
