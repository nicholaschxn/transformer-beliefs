"""Held-out evaluation set with exact beliefs, flattened over (sequence, position)."""
import numpy as np
import torch


def with_bos(toks, bos):
    return torch.cat([torch.full((len(toks), 1), bos, dtype=torch.long, device=toks.device), toks], 1)


def kl_np(p, q):
    return (p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(-1)


class EvalSet:
    """Evaluation sequences (with BOS = proc.V prepended) and their exact beliefs.

    Flattened arrays have one row per (sequence, position), position p = after p tokens.
    Probes are fit on the first 75% of sequences (`train_mask`) and scored on the rest.
    """

    def __init__(self, proc, toks, comp, train_frac=0.75):
        self.proc, self.toks, self.comp = proc, toks, np.asarray(comp)
        self.n_seq, n_ctx = toks.shape
        self.L = n_ctx - 1
        self.raw = proc.analyse(toks[:, 1:].cpu().numpy())  # index p-1 <-> transformer position p
        prior = np.tile(proc.prior_predictive(), (self.n_seq, 1, 1))
        self.p_star = np.concatenate([prior, self.raw["next_probs"][:, :-1]], 1)  # optimal prediction at each input position
        self.p_star_t = torch.tensor(self.p_star, dtype=torch.float32, device=toks.device)

        self.full, self.cons = self.flat(self.raw["full"]), self.flat(self.raw["cons"])
        self.w, self.H = self.flat(self.raw["w"]), self.flat(self.raw["H"])
        self.pos = np.tile(np.arange(1, self.L + 1), self.n_seq)
        self.flat_comp = np.repeat(self.comp, self.L)
        self.seq = np.repeat(np.arange(self.n_seq), self.L)
        self.train_mask = self.seq < int(train_frac * self.n_seq)
        self.test_mask = ~self.train_mask
        self.te = np.where(self.test_mask)[0]

        V = proc.V
        self.kl_uniform = kl_np(self.p_star, np.full(V, 1 / V)).mean()
        self.kl_blind = kl_np(self.raw["next_probs"], self.raw["blind_probs"]).mean()

    def flat(self, a):
        return a.reshape(self.n_seq * self.L, *a.shape[2:])

    @classmethod
    def sample(cls, proc, n_seq, n_ctx, device="cpu", seed=12345):
        gen = torch.Generator(device=device).manual_seed(seed)
        toks, comp = proc.sample(n_seq, n_ctx - 1, device=device, gen=gen)
        return cls(proc, with_bos(toks, proc.V), comp.cpu().numpy())

    def summary(self):
        lines = [f"eval contexts: {len(self.full)};  fraction per component: "
                 f"{np.round(np.bincount(self.comp, minlength=self.proc.N) / self.n_seq, 3)}",
                 f"KL(optimal || uniform) = {self.kl_uniform:.2e} nats/token"]
        if self.proc.is_mix:
            lines.append(f"KL(optimal || component-blind) = {self.kl_blind:.2e} nats/token")
            dev = np.abs(self.raw["w_cons"] - self.proc.mu).max()
            lines.append(f"constrained belief: max |w_cons - mu| = {dev:.1e}  " +
                         ("(single tokens carry no component information)" if dev < 1e-9
                          else "(single tokens do shift the component weights)"))
        return "\n".join(lines)
