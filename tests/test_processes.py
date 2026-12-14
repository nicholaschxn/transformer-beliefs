import itertools

import numpy as np
import pytest
import torch

from beliefgeom.processes import REGISTRY, build_process


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_components_are_stochastic(name):
    proc = build_process(name)
    for T in proc.comp_T:
        assert (T >= 0).all()
        np.testing.assert_allclose(T.sum((0, 2)), 1.0, atol=1e-12)
    np.testing.assert_allclose(proc.eta0.sum(), 1.0)
    np.testing.assert_allclose(proc.prior_predictive().sum(), 1.0)


@pytest.mark.parametrize("name", ["mess3", "wing_mix", "even_mix", "grammar"])
def test_exact_beliefs(name):
    """Beliefs are distributions, the factorisation holds, and sequence probabilities sum to 1."""
    proc = build_process(name)
    L = 6
    seqs = np.array(list(itertools.product(range(proc.V), repeat=L)))
    out = proc.analyse(seqs)
    p_seq = np.exp(out["logprob"][:, -1])
    np.testing.assert_allclose(p_seq.sum(), 1.0, atol=1e-10)
    ok = p_seq > 0
    np.testing.assert_allclose(out["full"][ok].sum(-1), 1.0, atol=1e-10)
    np.testing.assert_allclose(out["w"][ok].sum(-1), 1.0, atol=1e-10)
    for n, b in enumerate(proc.blocks):
        np.testing.assert_allclose(out["w"][ok][..., [n]] * out["eta_n"][n][ok], out["full"][ok][..., b], atol=1e-10)
    np.testing.assert_allclose(out["next_probs"][ok].sum(-1), 1.0, atol=1e-10)


def test_constrained_belief_keeps_mu_for_mess3_mix():
    """The two Mess3s share single-token frequencies, so the constrained component weights stay at mu."""
    proc = build_process("mess3_mix")
    toks, _ = proc.sample(64, 30, gen=torch.Generator().manual_seed(0))
    out = proc.analyse(toks.numpy())
    assert np.abs(out["w_cons"] - proc.mu).max() < 1e-9


def test_constrained_belief_moves_for_wing_mix():
    proc = build_process("wing_mix")
    toks, _ = proc.sample(64, 30, gen=torch.Generator().manual_seed(0))
    assert np.abs(proc.analyse(toks.numpy())["w_cons"] - proc.mu).max() > 1e-3


def test_sampling_component_frequencies():
    proc = build_process("mess3_mix")
    _, comp = proc.sample(4000, 2, gen=torch.Generator().manual_seed(0))
    assert abs(comp.float().mean().item() - 0.5) < 0.05


def test_decay_curve_starts_at_one():
    proc = build_process("mess3")
    np.testing.assert_allclose(proc.decay_curve(0, 5)[0], 1.0)
