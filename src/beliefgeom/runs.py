"""Saving and loading a trained run (weights, settings, log, process definition, eval set)."""
import os
import time
from dataclasses import asdict

import torch

from .data import EvalSet
from .models import DeepConfig, TrainConfig, config_from_dict
from .processes import Nonergodic


def save_run(path, *, run_name, process_name, seed, proc, spec, model_cfg, train_cfg, model, log, final_kl, ev,
             ckpts=None):
    """The file stores the process itself (transition matrices, mu, names), not just its registry
    name, plus the exact evaluation sequences, so a loaded run is analysed on identical contexts."""
    payload = dict(
        format_version=1, run_name=run_name, process_name=process_name, seed=seed,
        created=time.strftime("%Y-%m-%d %H:%M"),
        process=dict(names=proc.names, mu=proc.mu.tolist(), comp_T=[T.copy() for T in proc.comp_T], spec=spec),
        model_hparams=asdict(model_cfg), train_cfg=asdict(train_cfg), d_vocab=proc.V + 1,
        state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        log=log, final_kl=final_kl,
        eval_toks=ev.toks.cpu().to(torch.int16), eval_comp=torch.tensor(ev.comp),
        ckpts=ckpts or {})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)
    print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB{', with checkpoints' if ckpts else ''})")
    return path


def load_run(path, device="cpu"):
    """Returns the raw payload plus rebuilt `proc`, `model_cfg`, `train_cfg` and `ev`."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    p = saved["process"]
    spec = p.get("spec") or {}
    kinds = [kind for kind, _ in spec.get("components", [])] or None
    proc = Nonergodic(p["comp_T"], p["mu"], p["names"], kinds=kinds)
    saved["proc"] = proc
    saved["model_cfg"] = config_from_dict(DeepConfig, saved["model_hparams"])
    saved["train_cfg"] = config_from_dict(TrainConfig, saved["train_cfg"])
    saved["ev"] = EvalSet(proc, saved["eval_toks"].long().to(device), saved["eval_comp"].numpy())
    return saved
