import numpy as np
import pytest
import torch

from beliefgeom.data import EvalSet
from beliefgeom.models import DeepConfig, TrainConfig, make_deep_model
from beliefgeom.probes import get_activations, probe, r2, residual_hooks
from beliefgeom.processes import REGISTRY, build_process
from beliefgeom.runs import load_run, save_run
from beliefgeom.training import Sampler, checkpoint_steps, kl_to_optimal, stable_decay, train

TINY = DeepConfig(n_layers=2, d_model=32, n_heads=2, d_head=16, d_mlp=64, n_ctx=16, batch_size=16)


@pytest.fixture(scope="module")
def setup():
    proc = build_process("mess3_mix")
    ev = EvalSet.sample(proc, 32, TINY.n_ctx)
    return proc, ev


def test_eval_set_shapes(setup):
    proc, ev = setup
    L = TINY.n_ctx - 1
    assert ev.toks.shape == (32, TINY.n_ctx) and (ev.toks[:, 0] == proc.V).all()
    assert ev.full.shape == (32 * L, proc.S) and ev.p_star.shape == (32, L, proc.V)
    np.testing.assert_allclose(ev.p_star[:, 0], np.tile(proc.prior_predictive(), (32, 1)))
    assert ev.train_mask.sum() == 24 * L


def test_kl_of_optimal_predictor_is_zero(setup):
    """A 'model' that outputs log p* exactly has zero KL."""
    _, ev = setup

    class Oracle(torch.nn.Module):
        def forward(self, x):
            p = ev.p_star_t[: len(x)]
            return torch.cat([torch.log(p + 1e-30), torch.full((*p.shape[:2], 1), -1e9)], -1)

    assert abs(kl_to_optimal(Oracle(), ev, n=32)) < 1e-6


def test_schedule():
    f = stable_decay(10, 20, 0.01)
    assert f(0) == f(9) == 1.0
    assert abs(f(30) - 0.01) < 1e-12 and abs(f(100) - 0.01) < 1e-12
    assert 0.01 < f(20) < 1.0
    assert checkpoint_steps(TrainConfig(stable_steps=10, decay_steps=20), 5)[-1] == 30


def test_train_save_load_roundtrip(setup, tmp_path):
    proc, ev = setup
    tcfg = TrainConfig(stable_steps=5, decay_steps=5)
    model = make_deep_model(TINY, proc.V + 1, seed=0)
    out = train(model, Sampler(proc, TINY.n_ctx - 1, TINY.batch_size, bos=True), lambda m: kl_to_optimal(m, ev),
                n_steps=tcfg.n_steps, lr=1e-3, ckpt_steps=[0, 10], eval_every=5, verbose=False,
                lr_schedule=stable_decay(5, 5, 0.01))
    assert sorted(out["ckpts"]) == [0, 10] and out["log"]["step"] == [0, 5, 10]
    path = save_run(tmp_path / "run.pt", run_name="t", process_name="mess3_mix", seed=0, proc=proc,
                    spec=REGISTRY["mess3_mix"], model_cfg=TINY, train_cfg=tcfg, model=out["model"], log=out["log"],
                    final_kl=out["final_kl"], ev=ev, ckpts=out["ckpts"])
    run = load_run(path)
    assert run["model_cfg"] == TINY and run["train_cfg"] == tcfg
    np.testing.assert_allclose(run["proc"].T, proc.T)
    np.testing.assert_allclose(run["ev"].full, ev.full)
    m2 = make_deep_model(run["model_cfg"], proc.V + 1)
    m2.load_state_dict(run["state_dict"])
    assert abs(kl_to_optimal(m2.eval(), run["ev"]) - kl_to_optimal(out["model"], ev)) < 1e-6


def test_activations_align_with_eval_set(setup):
    proc, ev = setup
    hooks, _ = residual_hooks(TINY.n_layers)
    acts = get_activations(make_deep_model(TINY, proc.V + 1), ev.toks, hooks, chunk=10)
    assert all(a.shape == (len(ev.full), TINY.d_model) for a in acts.values())


def test_probe_recovers_linear_map():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 8)); Y = X @ rng.normal(size=(8, 3))
    mask = np.arange(400) < 300
    assert probe(X, Y, mask)[1] > 1 - 1e-9
    assert abs(r2(Y, np.tile(Y.mean(0), (400, 1)))) < 1e-12
