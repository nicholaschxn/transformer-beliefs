"""Held-out linear-probe R² from every layer of a saved run onto the belief geometry.

    python scripts/probe.py runs/mess3_mix_seed0_20261211-2040.pt
"""
import argparse

import numpy as np
import torch

from beliefgeom.models import make_deep_model
from beliefgeom.probes import get_activations, probe, residual_hooks
from beliefgeom.training import kl_to_optimal
from beliefgeom.runs import load_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run = load_run(args.run_file, device=args.device)
    proc, ev, cfg = run["proc"], run["ev"], run["model_cfg"]
    model = make_deep_model(cfg, d_vocab=proc.V + 1, seed=run["seed"], device=args.device)
    model.load_state_dict(run["state_dict"]); model.eval()
    init = make_deep_model(cfg, d_vocab=proc.V + 1, seed=run["seed"], device=args.device)  # same seed = step-0 weights
    print(f"{run['run_name']}: KL to optimal {kl_to_optimal(model, ev, n=ev.n_seq):.2e} nats/token")

    hooks, labels = residual_hooks(cfg.n_layers)
    acts = get_activations(model, ev.toks, hooks)
    acts0 = get_activations(init, ev.toks, hooks)
    targets = {"η": ev.full}
    if proc.is_mix:
        targets["w"] = ev.w
    cols = [f"R² {t}" for t in targets] + ["R² η (init)"]
    print(f"{'layer':<20}" + "".join(f"{c:>14}" for c in cols))
    for h, lab in zip(hooks, labels):
        vals = [probe(acts[h], Y, ev.train_mask)[1] for Y in targets.values()] + [probe(acts0[h], ev.full, ev.train_mask)[1]]
        print(f"{lab:<20}" + "".join(f"{v:>14.4f}" for v in vals))


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
