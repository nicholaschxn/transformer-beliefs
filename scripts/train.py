"""Train the 4-layer transformer on a registry process and save the run.

    python scripts/train.py --process mess3_mix --out runs/
    python scripts/train.py --process wing_mix --quick          # smoke test
"""
import argparse
import os
import time

import torch

from beliefgeom.data import EvalSet
from beliefgeom.models import DeepConfig, TrainConfig, make_deep_model
from beliefgeom.processes import REGISTRY, build_process
from beliefgeom.runs import save_run
from beliefgeom.training import Sampler, checkpoint_steps, kl_to_optimal, stable_decay, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--process", default="mess3_mix", choices=sorted(REGISTRY))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--n-eval", type=int, default=1024, help="held-out sequences for KL and probes")
    ap.add_argument("--quick", action="store_true", help="600 steps and 512 eval sequences")
    ap.add_argument("--no-ckpts", action="store_true", help="don't store training checkpoints (~50 MB)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    model_cfg = DeepConfig()
    train_cfg = TrainConfig.quick() if args.quick else TrainConfig()
    n_eval = 512 if args.quick else args.n_eval

    proc = build_process(args.process)
    print(f"process '{args.process}': {proc.describe()}")
    ev = EvalSet.sample(proc, n_eval, model_cfg.n_ctx, device=args.device)
    print(ev.summary())

    run_name = f"{args.process}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M')}"
    model = make_deep_model(model_cfg, d_vocab=proc.V + 1, seed=args.seed, device=args.device)
    t0 = time.time()
    result = train(model, Sampler(proc, model_cfg.n_ctx - 1, model_cfg.batch_size, bos=True, seed=args.seed, device=args.device),
                   lambda m: kl_to_optimal(m, ev), n_steps=train_cfg.n_steps, lr=train_cfg.lr,
                   ckpt_steps=checkpoint_steps(train_cfg, model_cfg.n_checkpoints), eval_every=model_cfg.eval_every,
                   lr_schedule=stable_decay(train_cfg.stable_steps, train_cfg.decay_steps, train_cfg.lr_end / train_cfg.lr),
                   desc=f"4-layer on {args.process}", device=args.device)
    final_kl = kl_to_optimal(result["model"], ev, n=ev.n_seq)
    print(f"done in {time.time() - t0:.0f}s; final KL to optimal = {final_kl:.2e} nats/token")
    save_run(os.path.join(args.out, run_name + ".pt"), run_name=run_name, process_name=args.process, seed=args.seed,
             proc=proc, spec=REGISTRY[args.process], model_cfg=model_cfg, train_cfg=train_cfg, model=result["model"],
             log=result["log"], final_kl=final_kl, ev=ev, ckpts=None if args.no_ckpts else result["ckpts"])


if __name__ == "__main__":
    main()
