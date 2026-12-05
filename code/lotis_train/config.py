"""Training configuration.

Reads the authors' released `final_config.yaml` for the MODEL and TRAINING
sections -- the repo's own `lotis/config.py` parses the file and then discards
the TRAINING block, so there was nothing to reuse.

Every value below is either taken verbatim from that file or from the paper's
appendix F.2, and each carries a note saying which. Where the two disagree the
disagreement is recorded rather than silently resolved.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict

import yaml

DEFAULT_CONFIG = "/home/weicong/lotis/final_config.yaml"


@dataclass
class ModelConfig:
    """From final_config.yaml MODEL, cross-checked against localizer.py:232-251.

    NOTE input_patches is (14, 14) -- a 14x14 token grid, i.e. DINOv3 ViT-B/16 at
    224 px. The paper's "ViT-B/14" is a typo for the patch GRID size; the
    checkpoint and the released weights are both B/16. `model.py:800-801` hard
    -validates the incoming feature grid against this.
    """
    feature_dim: int = 768
    input_patches: tuple = (14, 14)
    hidden_dim: int = 256
    num_heads: int = 8
    num_blocks: int = 12
    head_depth: int = 3
    max_seq_len: int = 40
    dropout: float = 0.1
    attention_dropout: float = 0.1
    droppath: float = 0.1
    rope_freq_seq: int = 100
    rope_freq_spat: int = 500
    heads: list = field(default_factory=lambda: ["center"])
    mini_batch_size: int = -1
    layernorm_type: str = "RMSNorm"


@dataclass
class OptimConfig:
    """From final_config.yaml TRAINING.OPTIM plus appendix F.2."""
    optimizer: str = "muon"
    lr: float = 5e-4
    warmup_steps: int = 2000          # appendix F.2
    min_lr_frac: float = 0.0          # cosine to zero (not stated; conservative)
    weight_decay: float = 0.05        # "cautious weight decay", appendix F.2
    grad_clip: float = 1.0            # appendix F.2
    momentum: float = 0.95            # Muon, Nesterov, appendix F.2
    ns_steps: int = 5
    # THE unresolved hyper-parameter -- see optim/muon.py and plan risk 3
    muon_scale: str = "muon"
    # CWD (arXiv 2510.12402) is what appendix F.2's "cautious weight decay"
    # means; the released final_config.yaml carries a commented-out
    # `#USE_CWD: true`, consistent with it having been on. `adamw_mask_scope`
    # is gone: it was the ICML'24 mask, a different method.
    muon_wd_mode: str = "cwd"
    adamw_wd_mode: str = "cwd"
    adamw_precond_mask: str = "none"   # ICML'24 cautious mask; not asked for by F.2
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8


@dataclass
class DataConfig:
    """From final_config.yaml DATASET. The authors' own pipeline consumes
    PRE-EXTRACTED features (`TYPE: "pre"`, `HAS_FEATS: true`), which is direct
    confirmation that caching DINOv3 features outside the training loop is what
    the paper did, not an optimisation we invented."""
    feature_root: str = "/home/weicong/lotis_data/feats"
    data_type: str = "pre"
    has_feats: bool = True
    num_workers: int = 4


@dataclass
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)

    # From final_config.yaml TRAINING
    traj_multiplier: int = 8      # queries per trajectory -> effective batch 64
    batch_size: int = 8           # trajectories per step
    epochs: int = 40
    augment_rotation: bool = False
    augment_dino: bool = False
    frame_mask_prob: float = 0.0
    temporal_rope_jitter: bool = False
    jitter_range: float = 2.0

    # Loss (appendix F.2 weights; forms ambiguous, see losses.py)
    lambda_pos: float = 10.0
    lambda_vis: float = 1.0
    lambda_dist: float = 6.0
    pos_form: str = "l1"
    dist_form: str = "l1"
    iter_gamma: float = 0.8
    iter_norm: str = "K"

    # Runtime
    seed: int = 0
    max_steps: int = 0            # 0 => derive from epochs * steps_per_epoch
    steps_per_epoch: int = 0      # 0 => derive from dataset size
    out_dir: str = "/home/weicong/lotis_runs/exp1"
    log_every: int = 10
    ckpt_every_epochs: int = 1
    keep_last: int = 3
    bf16: bool = True
    source: str = ""      # which yaml this was read from, for the run log

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.traj_multiplier

    @property
    def loss_weights(self):
        from .losses import LossWeights
        return LossWeights(pos=self.lambda_pos, vis=self.lambda_vis, dist=self.lambda_dist,
                           pos_form=self.pos_form, dist_form=self.dist_form,
                           gamma=self.iter_gamma, iter_norm=self.iter_norm)


def _num(v, default):
    """Coerce a YAML scalar to float, tolerating the scientific-notation trap.

    PyYAML implements YAML 1.1, where `5e-4` is NOT a float -- the resolver
    requires a dot (`5.0e-4`). The authors' final_config.yaml writes `LR: 5e-4`,
    so it loads as the *string* "5e-4" and silently poisons everything
    downstream. Observed the hard way: TypeError deep inside the optimizer
    constructor.
    """
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f"expected a number for a config field, got {v!r}") from None


def load_config(path: str = DEFAULT_CONFIG, overrides: dict | None = None) -> TrainConfig:
    """Load final_config.yaml into a TrainConfig, then apply `overrides`."""
    cfg = TrainConfig()
    cfg.source = path if (path and os.path.exists(path)) else "<defaults>"
    if path and os.path.exists(path):
        raw = yaml.safe_load(open(path)) or {}
        m = raw.get("MODEL", {})
        t = raw.get("TRAINING", {})
        o = t.get("OPTIM", {})
        lw = t.get("LOSS_WEIGHTS", {})
        d = raw.get("DATASET", {})

        cfg.model = ModelConfig(
            hidden_dim=m.get("HIDDEN_DIM", cfg.model.hidden_dim),
            num_heads=m.get("NUM_HEADS", cfg.model.num_heads),
            num_blocks=m.get("NUM_BLOCKS", cfg.model.num_blocks),
            head_depth=m.get("HEAD_DEPTH", cfg.model.head_depth),
            max_seq_len=m.get("MAX_SEQ_LEN", cfg.model.max_seq_len),
            dropout=m.get("DROPOUT_RATE", cfg.model.dropout),
            attention_dropout=m.get("ATTENTION_DROPOUT_RATE", cfg.model.attention_dropout),
            droppath=m.get("DROPPATH_RATE", cfg.model.droppath),
            rope_freq_seq=m.get("ROPE_FREQ_SEQ", cfg.model.rope_freq_seq),
            rope_freq_spat=m.get("ROPE_FREQ_SPAT", cfg.model.rope_freq_spat),
            heads=m.get("PREDICTION_HEADS", cfg.model.heads),
            mini_batch_size=m.get("MINI_BATCH_SIZE", cfg.model.mini_batch_size),
            layernorm_type=m.get("LAYERNORM_TYPE", cfg.model.layernorm_type),
        )
        cfg.optim = OptimConfig(
            optimizer=o.get("OPTIMIZER", cfg.optim.optimizer),
            lr=_num(o.get("LR"), cfg.optim.lr),
            weight_decay=_num(o.get("WEIGHT_DECAY"), cfg.optim.weight_decay),
            grad_clip=_num(o.get("GRADIENT_CLIP_NORM"), cfg.optim.grad_clip),
        )
        cfg.traj_multiplier = int(t.get("TRAJ_MULTIPLIER", cfg.traj_multiplier))
        cfg.batch_size = int(t.get("BATCH_SIZE", cfg.batch_size))
        cfg.epochs = int(t.get("EPOCHS", cfg.epochs))
        cfg.augment_rotation = bool(t.get("AUGMENT_ROTATION", cfg.augment_rotation))
        cfg.frame_mask_prob = _num(t.get("FRAME_MASK_PROB"), cfg.frame_mask_prob)
        cfg.temporal_rope_jitter = bool(t.get("TEMPORAL_ROPE_JITTER", cfg.temporal_rope_jitter))
        cfg.jitter_range = _num(t.get("JITTER_RANGE"), cfg.jitter_range)

        cfg.lambda_pos = _num(lw.get("CENTER_MSE"), cfg.lambda_pos)
        cfg.lambda_vis = _num(lw.get("VISIBILITY"), cfg.lambda_vis)
        cfg.lambda_dist = _num(lw.get("DISTANCES_MSE"), cfg.lambda_dist)

        cfg.data.data_type = d.get("TYPE", cfg.data.data_type)
        cfg.data.has_feats = bool(d.get("HAS_FEATS", cfg.data.has_feats))
        cfg.data.num_workers = int(d.get("NUM_WORKERS", cfg.data.num_workers))

    for k, v in (overrides or {}).items():
        if "." in k:
            head, tail = k.split(".", 1)
            sub = getattr(cfg, head)
            if not hasattr(sub, tail):
                raise KeyError(f"no such config field {k!r}")
            setattr(sub, tail, v)
        else:
            if not hasattr(cfg, k):
                raise KeyError(f"no such config field {k!r}")
            setattr(cfg, k, v)
    return cfg


def to_dict(cfg: TrainConfig) -> dict:
    return asdict(cfg)
