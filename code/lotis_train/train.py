"""LoTIS training loop.

Two data paths, one loop:

    python -m lotis_train.train --overfit --steps 800          # Stage 2 gate
    python -m lotis_train.train --shards ~/lotis_data/feats    # real data

The overfit path trains on one fixed synthetic batch and expects all three
losses to drive to zero; a failure there is a bug in the plumbing, not a
hyper-parameter problem. It stays because it is the only cheap end-to-end check
of the jagged-NestedTensor path, and that path is where the fragility lives.

Design notes that matter:

  * `traj_query_counts` and `skip_traj_encoding=False` are both mandatory. The
    first routes the forward into the trajectory branch rather than `decode()`,
    which raises `NotImplementedError` (`model.py:702-703`); the second is what
    populates `self.spatial_pos` in the first place (`model.py:780`).
  * The batch element is 8 trajectories x 8 queries = 64 pairs, matching the
    paper's effective batch (appendix F.2).
  * Targets are built PER PAIR (`build_pair_targets`). Every query of a
    trajectory has its own camera and therefore its own labels; the trajectory-
    keyed `build_targets` would supervise every query after the first against
    another query's projection.
  * Nothing is written to the repo or to the system outside `--out`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time

import numpy as np
import torch

from . import losses as L
from .config import TrainConfig, load_config, to_dict
from .model_build import build_model, count_params, strip_compile_prefix
from .optim.cautious_adamw import CautiousAdamW
from .optim.groups import split_params, describe
from .optim.muon import Muon
from .optim.schedule import warmup_cosine, set_lr


# Exit code for "stepped aside for another GPU user". Distinct from 0 (finished)
# and 1 (failure) so a supervisor can tell "resume me later" from "broken".
# Sub-128 because 128+N is reserved for death-by-signal 0..N.
EXIT_PREEMPTED = 75

# Written by the signal handlers and read between optimizer steps.
_PREEMPT = {"sig": 0}


# --------------------------------------------------------------------------
# GPU etiquette: the user's standing constraint is that other people's jobs win.
# --------------------------------------------------------------------------

def gpu_neighbours() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return []
    mine = os.getpid()
    others = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts and parts[0].isdigit() and int(parts[0]) != mine:
            others.append(line)
    return others


def report_gpu(block: bool) -> None:
    others = gpu_neighbours()
    if not others:
        print("[gpu] no other compute processes visible")
        return
    print(f"[gpu] {len(others)} other process(es) already on the GPU:")
    for o in others:
        print(f"       {o}")
    print("[gpu] sharing; this job is small and will not evict them")
    if block:
        raise SystemExit("--gpu-guard set and the GPU is busy")


# --------------------------------------------------------------------------


def v(t) -> float:
    """Scalar float from a possibly-grad-tracking tensor, without the warning."""
    return float(t.detach()) if torch.is_tensor(t) else float(t)


class Batch:
    """The five things `forward_step` needs, and nothing else."""
    __slots__ = ("traj_values", "offsets", "seq_lens", "traj_query_counts",
                 "query_features", "n_pairs", "s_max", "visible_frac")

    def __init__(self, traj_values, offsets, seq_lens, traj_query_counts,
                 query_features, visible_frac):
        self.traj_values = traj_values
        self.offsets = offsets
        self.seq_lens = seq_lens
        self.traj_query_counts = traj_query_counts
        self.query_features = query_features
        self.n_pairs = int(query_features.shape[0])
        self.s_max = int(seq_lens.max())
        self.visible_frac = visible_frac


def synth_batch(cfg, args, device):
    from .data.synth import make_batch
    n_traj = args.n_traj or cfg.batch_size
    n_q = args.n_queries or cfg.traj_multiplier
    b = make_batch(n_traj=n_traj, n_queries_per_traj=n_q,
                   feature_dim=cfg.model.feature_dim,
                   patch=cfg.model.input_patches[0],
                   seed=cfg.seed, device=device)
    out = Batch(b.traj_values, b.offsets, b.seq_lens, b.traj_query_counts,
                b.query_features, float(b.vis.sum() / max(b.mask.sum(), 1)))
    targets = L.Targets(coords=b.coords, vis=b.vis, dist=b.dist, mask=b.mask)
    return out, targets


def real_batch(shards, cfg, args, device, rng, n_traj):
    """`n_traj` trajectories, each contributing `traj_multiplier` of its queries.

    Sampling is over TRAJECTORIES, not pairs: the model's batch element is a
    trajectory repeated once per query, so drawing pairs independently would
    duplicate trajectories and break the repeat counts the forward relies on.

    The per-trajectory count is TRAJ_MULTIPLIER, not "every query it happens to
    have". Appendix F.2 gives the paper's batch as "N_T=8 trajectories encoded
    once, each paired with 8x query -> effective batch 64", and
    final_config.yaml spells that out as `TRAJ_MULTIPLIER: 8` with "queries per
    trajectory -> effective batch 64". Taking all of a trajectory's queries
    instead is invisible while a trajectory holds exactly traj_multiplier of
    them -- true of every corpus until the full one, which is the paper's own
    850000/25000 = 34 -- and past that it silently multiplies the batch by
    34/8, which is what OOM'd the full run on its first backward.
    """
    n_q = int(getattr(args, "n_queries", None) or cfg.traj_multiplier)
    idx = rng.choice(len(shards), size=n_traj, replace=False)
    trajs, seq_lens, counts, queries, pair_labels = [], [], [], [], []

    for k in idx:
        s, i = shards.index[int(k)]
        t = shards.trajectory(s, i, args.dist_norm)
        qf, pl = t["query_features"], list(t["pair_labels"])
        if len(pl) > n_q:
            # sorted, so the query order stays aligned with the label order
            sel = np.sort(rng.choice(len(pl), size=n_q, replace=False))
            qf, pl = qf[sel], [pl[j] for j in sel]
        trajs.append(t["traj_features"])
        seq_lens.append(t["seq_len"])
        counts.append(len(pl))
        queries.append(qf)
        pair_labels.extend(pl)

    # Off by default: `drop_frames` returns its inputs untouched at p <= 0, so
    # the default path is the one every run so far took. See `augment.py` for
    # why this is a deviation from the paper rather than a restoration of it.
    from .augment import drop_frames
    trajs, pair_labels, seq_lens, counts = drop_frames(
        trajs, pair_labels, seq_lens, counts,
        float(getattr(args, "aug_frames", 0.0) or 0.0),
        int(getattr(args, "aug_min_frames", 4) or 4), rng)

    seq_lens = np.asarray(seq_lens, np.int64)
    offsets = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int64)
    b = Batch(
        traj_values=torch.from_numpy(np.concatenate(trajs)).float().to(device),
        offsets=torch.from_numpy(offsets).to(device),
        seq_lens=torch.from_numpy(seq_lens).to(device),
        traj_query_counts=torch.tensor(counts, dtype=torch.int32, device=device),
        query_features=torch.from_numpy(np.concatenate(queries)).float().to(device),
        visible_frac=float(np.mean([p[:, 2].mean() for p in pair_labels])),
    )
    targets = L.build_pair_targets(
        [torch.from_numpy(p) for p in pair_labels], b.s_max, device)
    return b, targets


def build_optimizers(model, cfg: TrainConfig, muon_wd: float = 0.0):
    muon_p, adamw_p = split_params(model)
    print(f"[optim] muon : {describe(muon_p)}")
    print(f"[optim] adamw: {describe(adamw_p)}")
    if not muon_p:
        raise SystemExit("no Muon parameters -- the split is wrong")

    muon = Muon([p for _, p in muon_p], lr=cfg.optim.lr,
                momentum=cfg.optim.momentum, nesterov=True,
                ns_steps=cfg.optim.ns_steps, scale_mode=cfg.optim.muon_scale,
                weight_decay=muon_wd, wd_mode=cfg.optim.muon_wd_mode)
    # The default is 0.0, which is what every run so far used. That is worth
    # stating plainly because it is very likely WRONG: `final_config.yaml` has a
    # single `OPTIM` block -- one `OPTIMIZER: "muon"` and one
    # `WEIGHT_DECAY: 0.05` -- with no Muon/AdamW split and no second decay. So
    # the config reads as 0.05 applying to the optimizer, period, while this
    # code decays only the AdamW group and holds the Muon group -- 27.20 M of
    # 29.54 M parameters, 92% of the network -- at exactly zero. `Muon.__init__`
    # does implement the decay; it was simply handed 0. Kept opt-in rather than
    # defaulted on so that the stage-5 run in flight stays reproducible.
    # Every launcher from `optimization_train` on passes --muon-wd 0.05, and the
    # Muon side now applies it as CWD (wd_mode="cwd") rather than unconditionally.

    adamw = CautiousAdamW([p for _, p in adamw_p], lr=cfg.optim.lr,
                          betas=cfg.optim.betas, eps=cfg.optim.eps,
                          weight_decay=cfg.optim.weight_decay,
                          wd_mode=cfg.optim.adamw_wd_mode,
                          precond_mask=cfg.optim.adamw_precond_mask)
    return muon, adamw


def forward_step(model, batch):
    njt = torch.nested.nested_tensor_from_jagged(batch.traj_values, offsets=batch.offsets)
    return model(None, None, njt, batch.seq_lens, batch.query_features,
                 skip_traj_encoding=False, traj_query_counts=batch.traj_query_counts)


def save_checkpoint(path: str, model, optimizers, step: int, epoch: int,
                    cfg: TrainConfig, best: float, data_rng=None) -> None:
    # Saved WITHOUT the `._orig_mod` prefix so the same file loads both here and
    # through `nav_eval`'s `TrajectoryLocalizer.from_checkpoint`.
    #
    # `data_rng` is the trajectory-sampling Generator. It is separate from the
    # three global RNG states below and has to be parked explicitly -- the
    # global ones do not cover it.
    torch.save({
        "model": strip_compile_prefix(model.state_dict()),
        "optimizers": [o.state_dict() for o in optimizers],
        "step": step,
        "epoch": epoch,
        "best": best,
        "config": to_dict(cfg),
        "rng": {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
            "data": None if data_rng is None else data_rng.bit_generator.state,
        },
    }, path)
    print(f"[ckpt] wrote {path}", flush=True)


def prune_checkpoints(out_dir: str, keep: int) -> None:
    import glob
    cks = sorted(glob.glob(os.path.join(out_dir, "epoch_*.pt")))
    for old in cks[:-keep] if keep > 0 else []:
        os.remove(old)
        print(f"[ckpt] pruned {os.path.basename(old)}", flush=True)


def prune_step_checkpoints(out_dir: str, keep: int) -> None:
    """`prune_checkpoints` only looks at `epoch_*.pt`; step files need their own."""
    import glob
    cks = sorted(glob.glob(os.path.join(out_dir, "step_*.pt")))
    for old in cks[:-keep] if keep > 0 else []:
        os.remove(old)
        print(f"[ckpt] pruned {os.path.basename(old)}", flush=True)


def unwrap_state_dict(raw) -> dict:
    """Flat released dict, `{'model': ...}` wrapper, or `{'state_dict': ...}`."""
    if not isinstance(raw, dict):
        raise SystemExit(f"checkpoint top level is {type(raw).__name__}, expected dict")
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(raw.get(key), dict):
            return strip_compile_prefix(raw[key])
    return strip_compile_prefix(raw)


def load_weights_only(model, path: str, strict: bool = True) -> dict:
    """Initialise weights from `path`; never touch optimizer/step/epoch/best/RNG.

    This is deliberately NOT `--resume`. `--resume` continues a run: it needs
    optimizers, step, epoch, best and the RNG states, and the released
    `final_model.pth` has none of them. Faking a wrapper to route it through
    `--resume` would smuggle in three hidden deviations (step != 0, best != inf,
    fabricated optimizer state); `--init-from` is a fresh run with a given
    initialisation and says so.
    """
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Our own training wrappers carry numpy/python RNG state, which
        # weights_only cannot rebuild. Not a downloaded artefact.
        raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = unwrap_state_dict(raw)

    mine = model.state_dict()
    missing = [k for k in mine if k not in sd]
    unexpected = [k for k in sd if k not in mine]
    dtype_mismatch = [k for k in sd
                      if k in mine and sd[k].dtype != mine[k].dtype]
    if strict and (missing or unexpected):
        for k in missing[:10]:
            print(f"[init]   missing    {k}")
        for k in unexpected[:10]:
            print(f"[init]   unexpected {k}")
        raise SystemExit(f"{path}: key set mismatch ({len(missing)} missing, "
                         f"{len(unexpected)} unexpected); --init-nonstrict overrides")
    model.load_state_dict(sd, strict=strict)

    # A nonzero norm proves nothing -- a fresh init is nonzero too. Count the
    # tensors that are bit-identical to the file instead; that is what
    # `verify_loaded_weights.py` established as the load evidence.
    mine = model.state_dict()
    identical = sum(1 for k, v in sd.items()
                    if k in mine and torch.equal(mine[k].detach().cpu(),
                                                 v.detach().cpu()))
    return {"keys": len(sd), "missing": len(missing), "unexpected": len(unexpected),
            "identical": identical, "dtype_mismatch": len(dtype_mismatch)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/weicong/lotis/final_config.yaml")
    ap.add_argument("--overfit", action="store_true",
                    help="train on one fixed synthetic batch (Stage 2 gate)")
    ap.add_argument("--shards", default="/home/weicong/lotis_data/feats",
                    help="directory of shards for the real-data path")
    ap.add_argument("--dist-norm", default="visible", choices=["visible", "all"],
                    help="distance normalisation; 'visible' is the Stage 3 finding")
    ap.add_argument("--accum", type=int, default=2,
                    help="micro-batches per optimizer step. The paper's effective "
                         "batch is 8 trajectories x 8 queries = 64 pairs, which "
                         "needs ~45 GB at realistic trajectory lengths and does "
                         "not fit beside anyone else on a 49 GB card. Measured "
                         "peak is LINEAR in pairs and nearly flat in frames "
                         "(32 pairs/61 frames = 18.6 GB, 32 pairs/116 frames = "
                         "18.0 GB), so splitting into micro-batches and summing "
                         "the per-micro mean losses reproduces the same effective "
                         "batch exactly. Use --accum 1 only on an idle card.")
    ap.add_argument("--epochs", type=int, default=0, help="0 = config")
    ap.add_argument("--steps", type=int, default=600, help="--overfit only")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after this many optimizer steps (0 = no limit)")
    ap.add_argument("--n-traj", type=int, default=0, help="--overfit only")
    ap.add_argument("--n-queries", type=int, default=0, help="--overfit only")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--muon-scale", default=None, choices=["muon", "sqrt", "none"])
    ap.add_argument("--muon-wd", type=float, default=0.0,
                    help="weight decay for the Muon group. Default 0.0 keeps "
                         "prior runs reproducible; final_config.yaml's single "
                         "WEIGHT_DECAY: 0.05 says this should be 0.05.")
    ap.add_argument("--muon-wd-mode", default=None, choices=["cwd", "decoupled"],
                    help="Muon decay rule; 'cwd' (default) masks each coordinate "
                         "by I(update*weight>=0), 'decoupled' is the old "
                         "unconditional version")
    ap.add_argument("--adamw-wd-mode", default=None,
                    choices=["cwd", "decoupled", "legacy"],
                    help="AdamW decay rule; 'legacy' reproduces pre-2026-10-26 arms")
    ap.add_argument("--precond-mask", default=None, choices=["none", "grad"],
                    help="ICML'24 Cautious-optimizer mask on the AdamW update; "
                         "'none' (default) because appendix F.2 asks only for CWD")
    ap.add_argument("--aug-frames", type=float, default=0.0,
                    help="per-frame dropout probability applied when sampling a "
                         "trajectory (0 disables). NOT the authors' "
                         "AUGMENT_ROTATION/AUGMENT_DINO, which their config "
                         "leaves false -- see lotis_train/augment.py.")
    ap.add_argument("--aug-min-frames", type=int, default=4,
                    help="floor for --aug-frames so a trajectory cannot collapse")
    ap.add_argument("--pos-form", default=None, choices=["l1", "mse"])
    ap.add_argument("--dist-form", default=None, choices=["l1", "mse"])
    ap.add_argument("--iter-norm", default=None, choices=["K", "sum"])
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/home/weicong/lotis_runs/overfit")
    ap.add_argument("--resume", default="", help="checkpoint to continue from")
    ap.add_argument("--init-from", default="",
                    help="initialise WEIGHTS from this checkpoint (flat or wrapper). "
                         "Does not restore optimizer state, step, epoch, best or RNG; "
                         "use --resume to continue a run.")
    ap.add_argument("--init-nonstrict", action="store_true",
                    help="allow missing/unexpected keys when loading --init-from "
                         "(the counts are printed either way)")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="stop after N optimizer steps WITHOUT shortening the LR "
                         "schedule (unlike --max-steps, which truncates total_steps "
                         "and therefore also warmup and the cosine denominator)")
    ap.add_argument("--ckpt-steps", type=int, default=0,
                    help="write step_XXXXXX.pt every N optimizer steps")
    ap.add_argument("--keep-steps", type=int, default=0,
                    help="keep only the last K step_*.pt (0 = keep all)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--plot-every", type=int, default=50)
    ap.add_argument("--ckpt-every-epochs", type=int, default=1)
    ap.add_argument("--keep-last", type=int, default=3)
    ap.add_argument("--gpu-guard", action="store_true",
                    help="refuse to start if anyone else is on the GPU")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    overrides = {}
    if args.lr is not None:
        overrides["optim.lr"] = args.lr
    if args.muon_scale:
        overrides["optim.muon_scale"] = args.muon_scale
    if args.muon_wd_mode:
        overrides["optim.muon_wd_mode"] = args.muon_wd_mode
    if args.adamw_wd_mode:
        overrides["optim.adamw_wd_mode"] = args.adamw_wd_mode
    if args.precond_mask:
        overrides["optim.adamw_precond_mask"] = args.precond_mask
    if args.pos_form:
        overrides["pos_form"] = args.pos_form
    if args.dist_form:
        overrides["dist_form"] = args.dist_form
    if args.iter_norm:
        overrides["iter_norm"] = args.iter_norm
    if args.seed:
        overrides["seed"] = args.seed
    overrides["out_dir"] = args.out

    cfg = load_config(args.config, overrides)
    os.makedirs(cfg.out_dir, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    report_gpu(args.gpu_guard)

    print(f"[cfg] source={cfg.source}")
    print(f"[cfg] model: hidden={cfg.model.hidden_dim} blocks={cfg.model.num_blocks} "
          f"heads={cfg.model.num_heads} head_depth={cfg.model.head_depth} "
          f"patch={tuple(cfg.model.input_patches)} ln={cfg.model.layernorm_type}")
    print(f"[cfg] batch: {cfg.batch_size} traj x {cfg.traj_multiplier} q = "
          f"{cfg.effective_batch} pairs")
    print(f"[cfg] lr={cfg.optim.lr} wd={cfg.optim.weight_decay} clip={cfg.optim.grad_clip} "
          f"muon_scale={cfg.optim.muon_scale}")
    print(f"[cfg] wd rules: muon={cfg.optim.muon_wd_mode} "
          f"adamw={cfg.optim.adamw_wd_mode} "
          f"precond_mask={cfg.optim.adamw_precond_mask} muon_wd={args.muon_wd}")
    print(f"[cfg] loss: pos={cfg.lambda_pos}({cfg.pos_form}) vis={cfg.lambda_vis} "
          f"dist={cfg.lambda_dist}({cfg.dist_form}) gamma={cfg.iter_gamma} "
          f"norm={cfg.iter_norm}")
    if args.tag:
        print(f"[run] tag={args.tag}")

    model = build_model(cfg.model, use_nested_tensor=True, compile_=False, device=device)

    if args.init_from and args.resume:
        raise SystemExit("--init-from and --resume are different experiments; pick one")
    if args.init_from:
        if os.path.exists(os.path.join(cfg.out_dir, "metrics.jsonl")):
            raise SystemExit(f"{cfg.out_dir} already holds metrics.jsonl; "
                             "--init-from needs a fresh --out")
        rep = load_weights_only(model, args.init_from,
                                strict=not args.init_nonstrict)
        print(f"[init] {args.init_from}: {rep['keys']} tensors, "
              f"{rep['missing']} missing / {rep['unexpected']} unexpected, "
              f"bit-identical {rep['identical']}/{rep['keys']}, "
              f"dtype mismatches {rep['dtype_mismatch']}")

    # Out dirs are never reused; the record makes that checkable after the fact
    # even when a run is launched by hand instead of through the shell script.
    with open(os.path.join(cfg.out_dir, "run_meta.json"), "w") as f:
        json.dump({
            "argv": sys.argv,
            "init_from": args.init_from or None,
            "stop_after": args.stop_after,
            "ckpt_steps": args.ckpt_steps,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": (torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None),
            "git": subprocess.run(["git", "rev-parse", "HEAD"],
                                  capture_output=True, text=True,
                                  cwd=os.path.dirname(os.path.dirname(__file__))
                                  ).stdout.strip(),
        }, f, indent=2)

    model.train()
    total, trainable = count_params(model)
    print(f"[model] {total/1e6:.2f} M params ({trainable/1e6:.2f} M trainable), "
          f"{getattr(model, '_layerscale_fixed', 0)} LayerScale gammas forced fp32")

    muon, adamw = build_optimizers(model, cfg, muon_wd=args.muon_wd)
    optimizers = [muon, adamw]

    resuming = bool(args.resume)
    if resuming:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(strip_compile_prefix(ck["model"]))
        for o, sd in zip(optimizers, ck["optimizers"]):
            o.load_state_dict(sd)
        print(f"[resume] {args.resume} at epoch {ck['epoch']} step {ck['step']}, "
              f"best {ck['best']:.6f}")

        # The checkpoint has always carried the three global RNG states, but
        # nothing ever read them back: a resumed run restarted the dropout
        # stream (and every other torch draw) from step 0. Restore them, and
        # restore the trajectory-sampling Generator as well.
        rs = ck.get("rng") or {}
        if rs.get("torch") is not None:
            torch.set_rng_state(rs["torch"].cpu().to(torch.uint8))
        if rs.get("numpy") is not None:
            np.random.set_state(rs["numpy"])
        if rs.get("python") is not None:
            random.setstate(rs["python"])
        if rs.get("data") is not None:
            rng.bit_generator.state = rs["data"]
            print("[resume] rng restored: torch/numpy/python/data")
        else:
            # Checkpoints written before the data Generator was persisted carry
            # no `data` state. Plainly re-seeding would replay the epoch-0
            # trajectory order for roughly the first 11 of the 27 remaining
            # epochs here, so key the seed off (seed, step) instead.
            rng = np.random.default_rng(cfg.seed * 1000003 + int(ck["step"]))
            print("[resume] rng: torch/numpy/python restored; data stream re-seeded "
                  "from (seed, step) -- this checkpoint predates `data` persistence")

    # ---- data ------------------------------------------------------------
    shards = None
    if args.overfit:
        batch, targets = synth_batch(cfg, args, device)
        steps_per_epoch = args.steps
        total_steps = args.steps
        print(f"[data] synthetic: {batch.n_pairs} pairs, "
              f"seq_lens={batch.seq_lens.tolist()}, s_max={batch.s_max}")
    else:
        from .data.shard import ShardSet
        shards = ShardSet(args.shards)
        print(f"[data] {args.shards}")
        print(f"[data] {shards.describe()}")
        print(f"[data] dist_norm={args.dist_norm}")
        if len(shards) < cfg.batch_size:
            raise SystemExit(f"{len(shards)} trajectories < batch_size {cfg.batch_size}")
        micro = max(1, cfg.batch_size // max(1, args.accum))
        print(f"[data] micro-batch {micro} traj x {cfg.traj_multiplier} q = "
              f"{micro * cfg.traj_multiplier} pairs, x{args.accum} accumulation "
              f"= {cfg.batch_size * cfg.traj_multiplier} pairs per step")
        steps_per_epoch = max(1, len(shards) // cfg.batch_size)
        total_steps = steps_per_epoch * (args.epochs or cfg.epochs)
        print(f"[data] steps/epoch={steps_per_epoch} "
              f"epochs={args.epochs or cfg.epochs} total_steps={total_steps}")
    if args.max_steps and args.stop_after:
        raise SystemExit("--max-steps shortens total_steps (and warmup with it); "
                         "--stop-after deliberately does not. Pick one.")
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    # Appendix F.2 says 2000 warmup steps. Cap at a QUARTER of the run rather
    # than a tenth: a 10% cap silently rewrites the schedule on a long run
    # (10480 steps would warm up for 1048 instead of 2000 -- the paper's value
    # never applies), while a short diagnostic run still needs a warmup it can
    # afford. The cap is a guard for short runs, not a redefinition.
    warmup = min(cfg.optim.warmup_steps, max(1, total_steps // 4))
    stop_at = args.stop_after or total_steps
    if stop_at > total_steps:
        raise SystemExit(f"--stop-after {stop_at} > total_steps {total_steps}")
    print(f"[sched] warmup={warmup} (config {cfg.optim.warmup_steps}) "
          f"total={total_steps} stop_at={stop_at}")

    log_path = os.path.join(cfg.out_dir, "metrics.jsonl")
    log_f = open(log_path, "a")

    # The card is shared and other people's jobs win, so the run has to be able
    # to step aside at a step boundary rather than be killed mid-epoch with no
    # checkpoint. A handler only records the signal; the loop below acts on it
    # between optimizer steps, where a checkpoint is exactly resumable.
    _PREEMPT["sig"] = 0

    def _on_preempt(signum, _frame):
        _PREEMPT["sig"] = signum

    signal.signal(signal.SIGTERM, _on_preempt)
    signal.signal(signal.SIGINT, _on_preempt)

    t0 = time.time()
    best = float(ck["best"]) if resuming else float("inf")
    step = int(ck["step"]) if resuming else 0
    start_epoch = int(ck["epoch"]) if resuming else 0
    done = step
    # `done` is absolute -- it survives a resume -- so it cannot be the
    # denominator for THIS session's wall-clock. Count what this process ran:
    # the 2026-10-30 optimization_train resume reported 2944.5 ms/step for a
    # session that really ran 2496 of its 3136 steps (3.70 s/step), and the
    # number was quoted back as throughput before anyone noticed.
    session_steps = 0

    for epoch in range(start_epoch, args.epochs or cfg.epochs):
        if done >= stop_at:
            break
        ep_t0 = time.time()
        ep_loss, ep_n = 0.0, 0

        for _ in range(steps_per_epoch):
            if done >= stop_at:
                break

            lr = warmup_cosine(done, total_steps, warmup, cfg.optim.lr, cfg.optim.min_lr_frac)
            set_lr(optimizers, lr)
            for o in optimizers:
                o.zero_grad(set_to_none=True)

            # Each micro-batch contributes its OWN MEAN loss and gradients are
            # summed. Since the loss is a masked mean over pairs, that is
            # exactly the gradient of the mean over the whole effective batch --
            # not an approximation. The paper's 64-pair batch is reproduced by
            # accumulating, not by shrinking it.
            n_acc = 1 if args.overfit else args.accum
            micro = 1 if args.overfit else max(1, cfg.batch_size // max(1, args.accum))
            recs = []
            for m in range(n_acc):
                if args.overfit:
                    b, t = batch, targets          # the one fixed synthetic batch
                else:
                    b, t = real_batch(shards, cfg, args, device, rng, micro)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=(cfg.bf16 and not args.no_bf16 and device == "cuda")):
                    # Named `out`, not `o`: `o` is the optimizer in the loops
                    # around this one, and shadowing it there is the kind of
                    # collision that keeps working until it silently does not.
                    out = L.compute_loss(forward_step(model, b), t, cfg.loss_weights)

                l_micro = out["total"]
                if not torch.isfinite(l_micro):
                    print(f"[step {done}] NON-FINITE LOSS {l_micro.item()} -- stopping", flush=True)
                    save_checkpoint(os.path.join(cfg.out_dir, "nan.pt"), model, optimizers,
                                    done, epoch, cfg, best, data_rng=rng)
                    log_f.close()
                    raise SystemExit(1)

                (l_micro / n_acc).backward()
                recs.append({
                    "total": float(l_micro.detach()),
                    "iter_total": [v(p["total"]) for p in out["per_iter"]],
                    "comp": {k: v(out["per_iter"][-1][k]) for k in ("l_pos", "l_vis", "l_dist")},
                    "comp_k0": {k: v(out["per_iter"][0][k]) for k in ("l_pos", "l_vis", "l_dist")},
                    "n_pairs": b.n_pairs,
                    "n_frames_valid": out["stats"]["n_frames_valid"],
                    "visible_frac": out["stats"]["visible_frac"],
                })
                del out, l_micro          # the graph must go before the next micro-batch

            # Clipping is effectively a no-op for the Muon half: Newton-Schulz
            # normalises by the Frobenius norm before iterating, so the
            # orthogonal factor is invariant to a positive rescaling of the
            # gradient, and clip_grad_norm_ applies exactly one global scale.
            # Kept because that is what the paper specifies.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.grad is not None],
                cfg.optim.grad_clip if cfg.optim.grad_clip > 0 else float("inf"))
            for o in optimizers:
                o.step()

            val = float(np.mean([r["total"] for r in recs]))
            best = min(best, val)
            ep_loss += val
            ep_n += 1

            if done % args.log_every == 0 or done == stop_at - 1:
                mean_iter = np.mean([r["iter_total"] for r in recs], axis=0)
                rec = {
                    "step": done, "epoch": epoch, "lr": lr, "total": val,
                    "grad_norm": float(grad_norm),
                    "accum": n_acc,
                    "iter_total": mean_iter.tolist(),
                    "comp": {k: float(np.mean([r["comp"][k] for r in recs]))
                             for k in ("l_pos", "l_vis", "l_dist")},
                    "comp_k0": {k: float(np.mean([r["comp_k0"][k] for r in recs]))
                                for k in ("l_pos", "l_vis", "l_dist")},
                    "n_pairs": sum(r["n_pairs"] for r in recs),
                    "n_frames_valid": float(np.mean([r["n_frames_valid"] for r in recs])),
                    "visible_frac": float(np.mean([r["visible_frac"] for r in recs])),
                    "elapsed": time.time() - t0,
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(f"[step {done:6d} e{epoch}] total={val:9.5f}  "
                      + " ".join(f"k{k}={mean_iter[k]:.4f}" for k in range(len(mean_iter)))
                      + f"  | pos={rec['comp']['l_pos']:.4f} vis={rec['comp']['l_vis']:.4f} "
                        f"dist={rec['comp']['l_dist']:.4f} "
                        f"| gnorm={float(grad_norm):.3f} lr={lr:.2e} "
                        f"pairs={rec['n_pairs']}", flush=True)

            if args.plot_every and done % args.plot_every == 0:
                try:
                    from .viz.lossplot import load_jsonl, plot
                    plot(load_jsonl(log_path), os.path.join(cfg.out_dir, "loss.png"),
                         title=f"{os.path.basename(cfg.out_dir)}  step {done}")
                except Exception as e:      # plotting must never kill a run
                    print(f"[viz] skipped: {e}", flush=True)

            done += 1
            session_steps += 1
            if args.ckpt_steps and done % args.ckpt_steps == 0:
                save_checkpoint(os.path.join(cfg.out_dir, f"step_{done:06d}.pt"),
                                model, optimizers, done, epoch, cfg, best, data_rng=rng)
                prune_step_checkpoints(cfg.out_dir, args.keep_steps)

            if _PREEMPT["sig"]:
                save_checkpoint(os.path.join(cfg.out_dir, "last.pt"),
                                model, optimizers, done, epoch, cfg, best, data_rng=rng)
                log_f.close()
                print(f"[preempt] signal={_PREEMPT['sig']} at step {done} -- "
                      f"last.pt written, resume continues from here", flush=True)
                raise SystemExit(EXIT_PREEMPTED)

        # `ep_n` is the steps THIS run spent inside the epoch; after a resume
        # mid-epoch, or a --stop-after cut, that is fewer than the epoch holds.
        # Printing the bare `ep_n` as "the epoch" made a 3136-step epoch look
        # like a 2496-step one.
        print(f"[epoch {epoch}] mean loss {ep_loss/max(ep_n,1):.5f} over {ep_n} "
              f"of {steps_per_epoch} steps, {time.time()-ep_t0:.1f}s", flush=True)

        if (epoch + 1) % args.ckpt_every_epochs == 0 or done >= stop_at:
            save_checkpoint(os.path.join(cfg.out_dir, f"epoch_{epoch:04d}.pt"),
                            model, optimizers, done, epoch + 1, cfg, best, data_rng=rng)
            save_checkpoint(os.path.join(cfg.out_dir, "last.pt"),
                            model, optimizers, done, epoch + 1, cfg, best, data_rng=rng)
            prune_checkpoints(cfg.out_dir, args.keep_last)

    log_f.close()
    secs = time.time() - t0
    print(f"\n[done] {done} steps total, {session_steps} in this run, {secs:.1f}s "
          f"({secs/max(session_steps,1)*1000:.1f} ms/step), best total={best:.6f}")
    print(f"[done] metrics -> {log_path}")
    print(f"[done] curve   -> {os.path.join(cfg.out_dir, 'loss.png')}")


if __name__ == "__main__":
    main()
