"""Residual-stream activations and linear probes onto belief geometries."""
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression


def residual_hooks(n_layers):
    """resid_post of every block plus the final norm, with readable labels."""
    names = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)] + ["ln_final.hook_normalized"]
    labels = [f"block {l + 1} residual" for l in range(n_layers)] + ["final norm"]
    return names, labels


def stage_hooks(n_layers):
    """Embedding, then after attention (resid_mid) and after MLP (resid_post) in every block."""
    names = ["blocks.0.hook_resid_pre"] + [f"blocks.{l}.hook_resid_{w}" for l in range(n_layers) for w in ("mid", "post")]
    labels = ["embed"] + [f"L{l} {w}" for l in range(n_layers) for w in ("mid", "post")]
    return names, labels


@torch.no_grad()
def get_activations(model, toks, names, chunk=128):
    """Activations at the given hooks for tokens [N, n_ctx] (BOS first); the BOS position is
    dropped, so rows line up with EvalSet's flattened arrays."""
    names = list(names)
    out = {n: [] for n in names}
    for i in range(0, len(toks), chunk):
        _, cache = model.run_with_cache(toks[i:i + chunk], names_filter=lambda n: n in names)
        for n in names:
            out[n].append(cache[n][:, 1:].float().cpu().numpy())
    return {n: np.concatenate(v).reshape(-1, v[0].shape[-1]) for n, v in out.items()}


def r2(Y, P):
    """R² pooled over output coordinates."""
    return 1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()


def probe(X, Y, train_mask):
    """Ordinary least squares from X to Y, fit on train_mask rows; returns (reg, held-out R²)."""
    reg = LinearRegression().fit(X[train_mask], Y[train_mask])
    return reg, r2(Y[~train_mask], reg.predict(X[~train_mask]))


def fit_all(X, Y):
    """In-sample fit over all rows (used for exact enumeration). Returns (reg, pred, MSE, R²)."""
    reg = LinearRegression().fit(X, Y)
    P = reg.predict(X)
    return reg, P, float(((P - Y) ** 2).mean()), r2(Y, P)


def cev(X, k=15):
    """Cumulative explained variance of the top-k principal components."""
    return np.cumsum(PCA(min(k, X.shape[1])).fit(X).explained_variance_ratio_)


def last_k_onehot(toks, k, V):
    """toks [N, L] -> [N*L, V**k] one-hot of the last k tokens at each position
    (positions before the start of the sequence count as token 0)."""
    N, L = toks.shape
    pad = np.concatenate([np.zeros((N, k - 1), int), toks], 1)
    idx = np.zeros((N, L), int)
    for j in range(k):
        idx = idx * V + pad[:, k - 1 - j: k - 1 - j + L]
    return np.eye(V ** k)[idx.reshape(-1)]
