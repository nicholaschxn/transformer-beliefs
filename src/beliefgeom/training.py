"""Training loop, learning-rate schedule, data sampling and KL-to-optimal evaluation."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .data import with_bos


class Sampler:
    """Callable returning n fresh sequences from the process (optionally with BOS prepended)."""

    def __init__(self, proc, length, batch_size, bos=False, seed=0, device="cpu"):
        self.proc, self.length, self.batch_size, self.bos, self.device = proc, length, batch_size, bos, device
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def __call__(self, n):
        toks, _ = self.proc.sample(n, self.length, device=self.device, gen=self.gen)
        return with_bos(toks, self.proc.V) if self.bos else toks


@torch.no_grad()
def kl_to_optimal(model, ev, n=256, chunk=256):
    """Mean KL(p* || q) over the first n eval sequences and all positions.
    q is the full softmax, so probability mass put on BOS counts as error."""
    n, V, tot = min(n, ev.n_seq), ev.proc.V, 0.0
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        logq = F.log_softmax(model(ev.toks[i:j, :-1]).float(), -1)[..., :V]
        p = ev.p_star_t[i:j]
        tot += (p * (torch.log(p + 1e-12) - logq)).sum(-1).mean(-1).sum().item()
    return tot / n


def stable_decay(stable_steps, decay_steps, lr_end_frac):
    """lr multiplier: 1 for stable_steps, then cosine from 1 to lr_end_frac over decay_steps."""
    def f(s):
        if s < stable_steps:
            return 1.0
        t = min(s - stable_steps, decay_steps) / max(decay_steps, 1)
        return lr_end_frac + (1 - lr_end_frac) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def checkpoint_steps(train_cfg, n_checkpoints):
    """Log-spaced checkpoints, plus step 0, the start of the decay and the final step."""
    ns = train_cfg.n_steps
    return sorted(set([0, train_cfg.stable_steps, ns] +
                      [int(s) for s in np.unique(np.geomspace(1, ns, n_checkpoints).astype(int))]))


def train(model, sample_fn, kl_fn, *, n_steps, lr, ckpt_steps=(), eval_every=250, chunk_batches=50,
          plateau=None, min_steps=0, desc="", verbose=True, store=None, amp=True, lr_schedule=None, device="cpu"):
    """Next-token cross-entropy training with AdamW (no weight decay).

    sample_fn(n_seqs) -> tokens [n_seqs, len] and has a .batch_size; kl_fn(model) -> float.
    store: dict that receives checkpoints and the log while training runs, so an interrupted
        run can still be saved.
    lr_schedule: step -> lr multiplier, fixed in advance (deep models).
    plateau: dict(factor, patience, threshold, min_lr_frac) for ReduceLROnPlateau on KL with
        early stopping and restoring the best model (1-layer models).
    """
    use_amp = amp and device == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_schedule) if lr_schedule is not None else None
    sched = None
    if plateau:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=plateau["factor"], patience=plateau["patience"],
                                                           threshold=plateau["threshold"], threshold_mode="rel")
    bs = sample_fn.batch_size
    ckpt_steps = set(int(s) for s in ckpt_steps)
    store = {} if store is None else store
    ckpts = store.setdefault("ckpts", {})
    log = store.setdefault("log", dict(step=[], kl=[], loss=[], lr=[]))
    grab = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best = (float("inf"), None, 0)
    run_loss, data = None, None
    pbar = tqdm(range(n_steps + 1), desc=desc, disable=not verbose)
    for step in pbar:
        store["step"] = step
        if step in ckpt_steps:
            ckpts[step] = grab()
        if step % eval_every == 0 or step == n_steps or step in ckpt_steps:
            model.eval(); k_ = kl_fn(model); model.train()
            cur_lr = opt.param_groups[0]["lr"]
            log["step"].append(step); log["kl"].append(k_); log["loss"].append(run_loss); log["lr"].append(cur_lr)
            if plateau and k_ < best[0]:
                best = (k_, grab(), step)
            pbar.set_postfix(kl=f"{k_:.2e}", lr=f"{cur_lr:.1e}")
            if verbose:
                loss_str = f"{run_loss:.4f}" if run_loss is not None else "  —   "
                pbar.write(f"step {step:>6}  KL {k_:.3e}  loss {loss_str}  lr {cur_lr:.1e}")
            if sched is not None and step > 0 and step % eval_every == 0:
                sched.step(k_)
                if step >= min_steps and opt.param_groups[0]["lr"] < plateau["min_lr_frac"] * lr:
                    if verbose:
                        pbar.write(f"early stop at step {step} (lr fell to {opt.param_groups[0]['lr']:.1e})")
                    break
        if step == n_steps:
            break
        if step % chunk_batches == 0:
            data = sample_fn(min(chunk_batches, n_steps - step) * bs)
        batch = data[(step % chunk_batches) * bs:(step % chunk_batches + 1) * bs]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if lr_sched is not None:
            lr_sched.step()
        run_loss = loss.item() if run_loss is None else 0.98 * run_loss + 0.02 * loss.item()
    final_kl = log["kl"][-1]
    if plateau and best[1] is not None and best[0] < final_kl:
        model.load_state_dict(best[1])
        final_kl = best[0]
        if verbose:
            print(f"restored best model from step {best[2]} (KL {best[0]:.2e})")
    return dict(model=model.eval(), ckpts=ckpts, log=log, final_kl=final_kl)
