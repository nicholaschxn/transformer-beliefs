"""1-layer transformers trained against exact enumeration of all length-n_ctx sequences
(constrained-belief paper, App. B), and the attention decomposition of their first layer."""
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from .data import kl_np


class ExactEnumeration:
    """All V**n_ctx sequences, their exact beliefs, and the reachable prefixes.

    `th` holds the theory arrays at each unique reachable prefix (rows `urow`, positions `upos`);
    `w_seq` is the probability of each full sequence, used to weight the exact KL.
    """

    def __init__(self, proc, n_ctx, device="cpu"):
        self.proc, self.L = proc, n_ctx
        self.seqs = np.array(list(itertools.product(range(proc.V), repeat=n_ctx)))
        self.raw = proc.analyse(self.seqs)
        self.seqs_t = torch.tensor(self.seqs, device=device)
        urow, upos = [], []
        for d in range(n_ctx):  # each prefix once: the sequence that continues it with all zeros
            rows = np.where((self.seqs[:, d + 1:] == 0).all(1))[0]
            urow.append(rows); upos.append(np.full(len(rows), d))
        urow, upos = np.concatenate(urow), np.concatenate(upos)
        ok = np.isfinite(self.raw["logprob"][urow, upos])  # drop impossible prefixes
        self.urow, self.upos = urow[ok], upos[ok]
        self.th = {k: v[self.urow, self.upos] for k, v in self.raw.items() if isinstance(v, np.ndarray) and v.ndim >= 2}
        with np.errstate(over="ignore"):
            self.w_seq = np.exp(self.raw["logprob"][:, -1])
        self.blind_kl = (self.w_seq[:, None] * kl_np(self.raw["next_probs"], self.raw["blind_probs"])).mean(1).sum()
        self.p_star_t = torch.tensor(self.raw["next_probs"], dtype=torch.float32, device=device)
        self.w_seq_t = torch.tensor(self.w_seq, dtype=torch.float32, device=device)

    @torch.no_grad()
    def kl(self, model, chunk=8192):
        """Exact probability-weighted KL(p* || q), averaged over positions."""
        tot = 0.0
        for i in range(0, len(self.seqs_t), chunk):
            logq = F.log_softmax(model(self.seqs_t[i:i + chunk]).float(), -1)
            ps = self.p_star_t[i:i + chunk]
            tot += ((ps * (torch.log(ps + 1e-12) - logq)).sum(-1).mean(-1) * self.w_seq_t[i:i + chunk]).sum().item()
        return tot

    @torch.no_grad()
    def activations(self, model, names, chunk=8192):
        """Activations at each reachable prefix, rows aligned with `th`."""
        names = list(names)
        out = {n: np.zeros((len(self.urow), model.cfg.d_model), dtype=np.float32) for n in names}
        dev = self.seqs_t.device
        for i in range(0, len(self.seqs_t), chunk):
            sel = (self.urow >= i) & (self.urow < i + chunk)
            if not sel.any():
                continue
            r, p = torch.tensor(self.urow[sel] - i, device=dev), torch.tensor(self.upos[sel], device=dev)
            _, cache = model.run_with_cache(self.seqs_t[i:i + chunk], names_filter=lambda n: n in names)
            for n in names:
                out[n][sel] = cache[n][r, p].float().cpu().numpy()
        return out


@torch.no_grad()
def decompose_attention(model, enum, mid_hook="blocks.0.hook_resid_mid"):
    """Write the first layer's post-attention residual as embedding + sum_s A[d, s] v(s, z_s) (Eq. 3).

    Returns per-head value vectors v [H, pos, V, d_model] and the probability-weighted mean
    attention pattern A [H, d, s]; prints the reconstruction error as a check.
    """
    blk = model.blocks[0]; attn = blk.attn; L = enum.L
    x_pre = model.W_pos[:, None, :] + model.W_E[None, :, :]  # [P, V, D]
    v = torch.einsum("pzd,hde->hpze", blk.ln1(x_pre), attn.W_V) + attn.b_V[:, None, None, :]
    v = torch.einsum("hpze,hed->hpzd", v, attn.W_O) + attn.b_O / attn.cfg.n_heads
    _, cache = model.run_with_cache(enum.seqs_t, names_filter=lambda n: n in ["blocks.0.attn.hook_pattern", mid_hook])
    pattern = cache["blocks.0.attn.hook_pattern"]
    seqs = enum.seqs_t[:64]
    recon = x_pre[torch.arange(L), seqs] + torch.einsum("nhds,hnsD->ndD", pattern[:64], v[:, torch.arange(L)[None, :], seqs])
    print(f"Eq. 3 reconstruction max abs error: {(recon - cache[mid_hook][:64]).abs().max().item():.2e}")
    wts = enum.w_seq_t / enum.w_seq_t.sum()  # impossible sequences get weight 0
    return dict(v=v.cpu().numpy(), A=torch.einsum("n,nhds->hds", wts, pattern).cpu().numpy())


def effective_coeffs(dec, W_f, proc, L):
    """Head-by-head attention coefficient K[n, h, d, s] projected onto component n's update
    direction c_z^(n), through the linear map W_f from residual to constrained belief."""
    Hh = dec["v"].shape[0]
    K = np.zeros((proc.N, Hh, L, L))
    for n, b in enumerate(proc.blocks):
        for z in range(proc.V):
            c = np.zeros(proc.S); c[b] = proc.c_z[z, b]
            if c @ c < 1e-20:
                continue
            for h in range(Hh):
                fv = dec["v"][h][:, z] @ W_f.T
                K[n, h] += dec["A"][h] * ((fv @ c) / (c @ c))[None, :] / proc.V
    return K
