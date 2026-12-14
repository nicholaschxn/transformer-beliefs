"""Model and training configurations, and the two transformer architectures."""
from dataclasses import dataclass, fields

from transformer_lens import HookedTransformer, HookedTransformerConfig


@dataclass
class DeepConfig:
    """4-layer model from the post's appendix (field names match saved runs)."""
    n_layers: int = 4
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    d_mlp: int = 512
    n_ctx: int = 128
    init_std: float = 0.02
    batch_size: int = 512
    n_checkpoints: int = 11
    eval_every: int = 250


@dataclass
class TrainConfig:
    """Constant lr for stable_steps, then cosine decay to lr_end over decay_steps."""
    lr: float = 1e-3
    lr_end: float = 1e-5
    stable_steps: int = 2_500
    decay_steps: int = 5_000

    @property
    def n_steps(self):
        return self.stable_steps + self.decay_steps

    @classmethod
    def quick(cls):
        return cls(stable_steps=300, decay_steps=300)


@dataclass
class ShallowConfig:
    """1-layer models (constrained-belief paper, App. B), exact enumeration at n_ctx."""
    d_model: int = 64
    d_mlp: int = 256
    n_ctx: int = 10
    batch_size: int = 128
    lr: float = 1e-3
    max_tokens: int = 200_000_000
    min_tokens: int = 15_000_000

    @classmethod
    def quick(cls):
        return cls(max_tokens=1_500_000, min_tokens=1_000_000)


def config_from_dict(cls, d):
    """Build a config dataclass from a (possibly older) saved dict, ignoring unknown keys."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def make_deep_model(cfg: DeepConfig, d_vocab, seed=0, device="cpu"):
    """RMSNorm, rotary positions, gated GELU MLP. d_vocab = process tokens + BOS."""
    tl_cfg = HookedTransformerConfig(
        n_layers=cfg.n_layers, d_model=cfg.d_model, n_heads=cfg.n_heads, d_head=cfg.d_head, d_mlp=cfg.d_mlp,
        n_ctx=cfg.n_ctx, d_vocab=d_vocab, act_fn="gelu", gated_mlp=True, normalization_type="RMS",
        positional_embedding_type="rotary", rotary_dim=cfg.d_head, initializer_range=cfg.init_std,
        seed=seed, device=device)
    return HookedTransformer(tl_cfg)


def make_shallow_model(cfg: ShallowConfig, n_heads, d_vocab, seed=0, device="cpu"):
    """1 layer, LayerNorm + ReLU, learned positions, no BOS."""
    tl_cfg = HookedTransformerConfig(
        d_model=cfg.d_model, d_head=cfg.d_model // n_heads, n_heads=n_heads, d_mlp=cfg.d_mlp, n_layers=1,
        n_ctx=cfg.n_ctx, d_vocab=d_vocab, act_fn="relu", normalization_type="LN", seed=seed, device=device)
    return HookedTransformer(tl_cfg)
