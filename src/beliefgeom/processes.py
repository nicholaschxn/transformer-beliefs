"""Hidden Markov processes, their nonergodic compositions, and exact belief computations.

Convention: T[z, i, j] = P(S' = j, Z = z | S = i) for token z and hidden states i, j.
"""
import numpy as np
import torch


# ---------------------------------------------------------------- components

def mess3_T(x, a):
    """Mess3(x, alpha): 3 states, 3 tokens."""
    b, y = (1 - a) / 2, 1 - 2 * x
    T = np.zeros((3, 3, 3))
    T[0] = [[a * y, b * x, b * x], [a * x, b * y, b * x], [a * x, b * x, b * y]]
    T[1] = [[b * y, a * x, b * x], [b * x, a * y, b * x], [b * x, a * x, b * y]]
    T[2] = [[b * y, b * x, a * x], [b * x, b * y, a * x], [b * x, b * x, a * y]]
    return T


def wing_T(a, x=0.4):
    """Wing(alpha, x): 3 states, 2 tokens. Mixing eigenvalue (3 alpha - 1) / 2."""
    b = (1 - a) / 2
    return np.stack([np.array([[0, b, 0], [0, x * a, b / 2], [b, 0, 0]]),
                     np.array([[a, 0, b], [b, (1 - x) * a, b / 2], [0, b, a]])])


def grammar_T():
    """4 states (A, B, C, D), 3 tokens. Token 2 is only emitted from A or D and always leads
    into {B, C}, which never emit it, so the word "2 2" is forbidden."""
    T = np.zeros((3, 4, 4))
    T[0] = [[0.15, 0.02, 0.00, 0.03], [0.02, 0.48, 0.01, 0.05], [0.01, 0.05, 0.54, 0.23], [0.111, 0.081, 0.091, 0.02]]
    T[1] = [[0.07, 0.00, 0.42, 0.05], [0.00, 0.36, 0.04, 0.04], [0.05, 0.08, 0.02, 0.02], [0.111, 0.121, 0.01, 0.01]]
    T[2] = [[0.00, 0.10, 0.16, 0.00], [0.00, 0.00, 0.00, 0.00], [0.00, 0.00, 0.00, 0.00], [0.00, 0.303, 0.141, 0.00]]
    return T / T.sum((0, 2))[None, :, None]  # renormalize rows after rounding


def even_T(p=0.3):
    """Even process: state A emits 0 and stays (prob p) or emits 1 and moves to B;
    B always emits 1 and returns to A. Runs of 1s between 0s have even length."""
    T = np.zeros((2, 2, 2))
    T[0, 0, 0] = p
    T[1, 0, 1] = 1 - p
    T[1, 1, 0] = 1.0
    return T


COMPONENT_FNS = {"mess3": mess3_T, "wing": wing_T, "grammar": grammar_T, "even": even_T}

REGISTRY = {
    "mess3":     dict(components=[("mess3", dict(x=0.15, a=0.6))], mu=[1.0]),
    "mess3_mix": dict(components=[("mess3", dict(x=0.15, a=0.6)), ("mess3", dict(x=0.5, a=0.66))], mu=[0.5, 0.5]),
    "wing_a":    dict(components=[("wing", dict(a=0.3, x=0.4))], mu=[1.0]),
    "wing_b":    dict(components=[("wing", dict(a=0.9, x=0.4))], mu=[1.0]),
    "wing_c":    dict(components=[("wing", dict(a=0.6, x=0.4))], mu=[1.0]),
    "wing_mix":  dict(components=[("wing", dict(a=0.3, x=0.4)), ("wing", dict(a=0.9, x=0.4))], mu=[0.5, 0.5]),
    "grammar":   dict(components=[("grammar", {})], mu=[1.0]),
    "even":      dict(components=[("even", dict(p=0.3))], mu=[1.0]),
    "even_mix":  dict(components=[("even", dict(p=0.3)), ("even", dict(p=0.7))], mu=[0.5, 0.5]),
}


def comp_label(kind, params):
    if kind == "mess3":
        return f"Mess3(x={params['x']}, α={params['a']})"
    if kind == "wing":
        return f"Wing(α={params['a']}, x={params['x']})"
    if kind == "grammar":
        return "Grammar(4 states, '22' forbidden)"
    if kind == "even":
        return f"Even(p={params['p']})"
    return f"{kind}({params})"


def stationary(Tm):
    w, v = np.linalg.eig(Tm.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


# ---------------------------------------------------------------- composition

class Nonergodic:
    """Direct sum of component HMMs with prior weights mu. N = 1 is the single process itself.

    The composite has block-diagonal T and initial belief eta0 = (mu_1 pi_1, ..., mu_N pi_N),
    so the Bayesian belief always factors as eta = (w_1 eta_1, ..., w_N eta_N).
    """

    def __init__(self, comp_T, mu, names, kinds=None):
        self.comp_T = [np.asarray(T, float) for T in comp_T]
        self.mu, self.names = np.asarray(mu, float), list(names)
        self.kinds = list(kinds) if kinds is not None else [None] * len(self.comp_T)
        self.V = self.comp_T[0].shape[0]
        assert all(T.shape[0] == self.V for T in self.comp_T), "components must share the token alphabet"
        sizes = [T.shape[1] for T in self.comp_T]
        self.N, self.S, self.k = len(sizes), sum(sizes), sizes
        off = np.cumsum([0] + sizes)
        self.blocks = [slice(off[n], off[n + 1]) for n in range(self.N)]
        self.state_comp = np.concatenate([np.full(s, n) for n, s in enumerate(sizes)])
        self.T = np.zeros((self.V, self.S, self.S))
        for n, T in enumerate(self.comp_T):
            self.T[:, self.blocks[n], self.blocks[n]] = T
        self.Tm = self.T.sum(0)
        self.pis = [stationary(T.sum(0)) for T in self.comp_T]
        self.eta0 = np.concatenate([m * p for m, p in zip(self.mu, self.pis)])  # stationary for the composite
        # constrained-belief update vectors: c_z = pi T^(z) / pi T^(z) 1 - pi
        self.b_z = np.stack([self.eta0 @ self.T[z] / (self.eta0 @ self.T[z]).sum() for z in range(self.V)])
        self.c_z = self.b_z - self.eta0
        self.comp_eigs = [np.array(sorted(np.linalg.eigvals(T.sum(0)), key=lambda e: -abs(e))) for T in self.comp_T]

    @property
    def is_mix(self):
        return self.N > 1

    # ---- sampling (vectorised over sequences) ----
    def sample(self, n_seq, length, device="cpu", gen=None):
        """Returns tokens [n_seq, length] and the generating component of each sequence."""
        joint = torch.tensor(self.T.transpose(1, 0, 2).reshape(self.S, self.V * self.S), dtype=torch.float32, device=device)
        eta0 = torch.tensor(self.eta0, dtype=torch.float32, device=device)
        s = torch.multinomial(eta0, n_seq, replacement=True, generator=gen)
        comp = torch.tensor(self.state_comp, device=device)[s]
        toks = torch.empty(n_seq, length, dtype=torch.long, device=device)
        for t in range(length):
            idx = torch.multinomial(joint[s], 1, generator=gen).squeeze(-1)
            toks[:, t], s = idx // self.S, idx % self.S
        return toks, comp

    # ---- exact beliefs ----
    def analyse(self, seqs):
        """Exact beliefs along each sequence. seqs: int array [Nseq, L]; index d = after tokens 0..d.

        Returns full belief, constrained belief, component posterior w (and its constrained
        version), per-component beliefs eta_n, posterior entropy H [bits], optimal and
        component-blind next-token distributions, and cumulative log-probability.
        Zero-probability prefixes get zero beliefs and logprob -inf (only under exact enumeration).
        """
        seqs = np.asarray(seqs)
        Nn, L = seqs.shape
        eta = np.tile(self.eta0, (Nn, 1)); logp = np.zeros(Nn)
        full = np.zeros((Nn, L, self.S)); nxt = np.zeros((Nn, L, self.V)); logprob = np.zeros((Nn, L))
        D = np.zeros((Nn, self.S)); cons = np.zeros((Nn, L, self.S))
        for t in range(L):
            u = np.einsum("ni,nij->nj", eta, self.T[seqs[:, t]])
            s = u.sum(1)
            with np.errstate(divide="ignore"):
                logp = logp + np.log(s)
            eta = np.where(s[:, None] > 0, u / np.maximum(s, 1e-300)[:, None], 0.0)
            full[:, t], logprob[:, t] = eta, logp
            nxt[:, t] = np.einsum("ni,zij->nz", eta, self.T)
            D = D @ self.Tm + self.c_z[seqs[:, t]]  # r_d - pi = sum_s c_{z_s} T^(d-s)
            cons[:, t] = self.eta0 + D
        w = np.stack([full[..., b].sum(-1) for b in self.blocks], -1)
        eta_n = [full[..., b] / np.maximum(w[..., [n]], 1e-300) for n, b in enumerate(self.blocks)]
        H = -(w * np.log2(np.clip(w, 1e-300, 1))).sum(-1)
        blind = sum(self.mu[n] * np.einsum("nli,zij->nlz", eta_n[n], self.comp_T[n]) for n in range(self.N))
        w_cons = np.stack([cons[..., b].sum(-1) for b in self.blocks], -1)
        return dict(full=full, cons=cons, w=w, w_cons=w_cons, eta_n=eta_n, H=H,
                    next_probs=nxt, blind_probs=blind, logprob=logprob)

    def prior_predictive(self):
        return np.einsum("i,zij->z", self.eta0, self.T)

    def decay_curve(self, n, m_max):
        """Theory for the per-block attention coefficient: mean_z <c^n_z T^m, c^n_z> / |c^n_z|^2."""
        out = np.zeros(m_max + 1)
        for z in range(self.V):
            c = np.zeros(self.S); c[self.blocks[n]] = self.c_z[z, self.blocks[n]]
            if c @ c < 1e-20:
                continue
            v = c.copy()
            for m in range(m_max + 1):
                out[m] += (v @ c) / (c @ c) / self.V
                v = v @ self.Tm
        return out

    def describe(self):
        lines = [f"{self.N} component(s), {self.V} tokens, states per component {self.k}"]
        for name, T, pi, ev in zip(self.names, self.comp_T, self.pis, self.comp_eigs):
            pz = [(pi @ T[z]).sum() for z in range(self.V)]
            rep = sum((pi @ T[z] @ T[z]).sum() for z in range(self.V))
            lines.append(f"  {name}: eigenvalues {np.round(ev.real, 3)}, P(z) = {np.round(pz, 3)}, "
                         f"P(next token repeats) = {rep:.3f}, zero entries {(T == 0).sum()}/{T.size}")
        return "\n".join(lines)


def build_process(spec):
    """spec: a REGISTRY name or a dict(components=[(kind, params), ...], mu=[...])."""
    if isinstance(spec, str):
        spec = REGISTRY[spec]
    comps = [COMPONENT_FNS[kind](**params) for kind, params in spec["components"]]
    return Nonergodic(comps, spec["mu"], [comp_label(kind, p) for kind, p in spec["components"]],
                      kinds=[kind for kind, _ in spec["components"]])
