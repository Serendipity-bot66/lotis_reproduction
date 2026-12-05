"""Stage 3 -- the calibration gate. The one cheap test that can invalidate a
GPU-week.

Runs the released `final_model.pth` through OUR losses and metrics on real
generated samples, and asks whether it beats a constant predictor.

The failure this catches: if our projection, coordinate normalisation or
distance normalisation disagree with the authors', the released model -- trained
on theirs -- will look no better than predicting the image centre. That is
indistinguishable, by loss alone, from "our data is fine but the model is old".
So rather than assert one convention and hope, evaluate the model under a small
set of candidate conventions and let the numbers pick: a right convention
separates cleanly from every wrong one, and a wrong one collapses onto the
baseline. The sweep turns an unanswerable question ("is 0.089 good?") into an
answerable one ("is 0.089 better than 0.312, and is it the best of five?").

Metrics are reported in normalised units AND in pixels, because pixels are the
only number with an external referent -- 0.09 normalised means nothing until it
is 31 px in a 512-wide image.

    PYTHONPATH=. python -m lotis_train.validate \
        --checkpoint ~/lotis/final_model.pth --shard ~/lotis_work/calib/shard_0000.npz
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import losses as L
from .config import load_config
from .model_build import build_model, strip_compile_prefix

DEFAULT_CHECKPOINT = "/home/weicong/lotis/final_model.pth"
DEFAULT_SHARD = "/home/weicong/lotis_work/calib/shard_0000.npz"


# --------------------------------------------------------------------------
# Candidate conventions. Each maps stored raw quantities to a target label.
# --------------------------------------------------------------------------

def _row_col(uv, W, H):
    """Ours: coords are (row, col), row from the image y axis, /(n-1) mapping."""
    return np.stack([2.0 * uv[:, 1] / (H - 1) - 1.0,
                     2.0 * uv[:, 0] / (W - 1) - 1.0], -1)


COORD_VARIANTS = {
    "row_col/(n-1)": _row_col,
    "col_row/(n-1)": lambda uv, W, H: _row_col(uv, W, H)[:, ::-1],
    "row_col/n": lambda uv, W, H: np.stack([2.0 * (uv[:, 1] + 0.5) / H - 1.0,
                                            2.0 * (uv[:, 0] + 0.5) / W - 1.0], -1),
    "flip_row": lambda uv, W, H: _row_col(uv, W, H) * np.array([-1.0, 1.0]),
    "flip_col": lambda uv, W, H: _row_col(uv, W, H) * np.array([1.0, -1.0]),
}

DIST_VARIANTS = {
    "max_all": lambda d, vis: d / max(float(d.max()), 1e-6),
    "max_visible": lambda d, vis: d / max(float(d[vis].max()) if vis.any() else 1e-6, 1e-6),
    "fixed_40m": lambda d, vis: d / 40.0,
}

# Candidates for the occlusion rule. `labels.py::occlusion_mask` currently takes
# the MIN depth over a 3x3 window, which is strictly stricter than a single-pixel
# test -- any surface within the window counts as nearer. Which one the released
# model expects has never been tested, and it decides the mask on the coordinate
# loss as well as l_vis, so it is worth the same treatment as the other two
# conventions.
VIS_VARIANTS = {
    "in-frame only":   ("none", 0.0),
    "pixel  tol=0.05": ("px", 0.05),
    "pixel  tol=0.15": ("px", 0.15),
    "pixel  tol=0.30": ("px", 0.30),
    "min3x3 tol=0.05": ("min", 0.05),
    "min3x3 tol=0.15": ("min", 0.15),
    "min3x3 tol=0.30": ("min", 0.30),
}


def visible_for(mode: str, tol: float, z, in_frame, d_px, d_min):
    """in-frame AND (nothing nearer than the point). Returns a bool array."""
    if mode == "none":
        return np.asarray(in_frame, bool)
    d = d_px if mode == "px" else d_min
    return np.asarray(in_frame, bool) & (z <= d + tol)


@dataclass
class CalibBatch:
    """Duck-typed to satisfy `train.forward_step` without importing its data path."""
    traj_values: torch.Tensor
    offsets: torch.Tensor
    seq_lens: torch.Tensor
    traj_query_counts: torch.Tensor
    query_features: torch.Tensor


# --------------------------------------------------------------------------


def load_shard(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    out = {k: z[k] for k in z.files if k != "meta"}
    out["meta"] = meta
    out["traj_offsets"] = out["traj_offsets"].astype(np.int64)
    return out


ARRAY_KEYS = ("traj_features", "query_features", "query_rgb224", "uv", "z",
              "visible", "in_frame", "d_px", "d_min", "dist_m", "img_wh")


def load_shards(paths: list[str]) -> dict:
    """One merged view over several shard files.

    Offsets are REBUILT from the concatenated seq_lens / counts rather than
    shifted by each shard's last value. Shifting is where this goes wrong: a
    shard whose arrays are already pair-indexed does not simply append its
    offsets, and an off-by-one there silently scrambles every label.

    Valid because each shard's arrays are already in pair order, so plain
    concatenation puts pair p of shard 2 right after the last pair of shard 1.
    """
    if len(paths) == 1:
        return load_shard(paths[0])
    parts = [load_shard(p) for p in paths]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ARRAY_KEYS}
    seq_lens = np.concatenate([p["seq_lens"] for p in parts])
    counts = np.concatenate([p["traj_query_counts"] for p in parts])

    out["seq_lens"] = seq_lens
    out["traj_query_counts"] = counts
    out["traj_offsets"] = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int64)
    out["query_offsets"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    pair_offsets = [0]
    for i, s_i in enumerate(seq_lens):
        for _ in range(int(counts[i])):
            pair_offsets.append(pair_offsets[-1] + int(s_i))
    out["pair_offsets"] = np.asarray(pair_offsets, np.int64)
    out["meta"] = dict(parts[0]["meta"])
    out["meta"]["n_shards"] = len(paths)
    out["meta"]["n_traj"] = int(len(seq_lens))
    out["meta"]["n_pairs"] = int(counts.sum())
    return out


def resolve_shards(path: str) -> list[str]:
    """`--shard` accepts a .npz, or a directory of `shard_*.npz`."""
    import glob
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "shard_*.npz")))
        if not files:
            raise SystemExit(f"no shard_*.npz under {path}")
        return files
    return [path]


def load_model(ckpt_path: str, cfg, device: str, train_mode: bool = False):
    model = build_model(cfg.model, use_nested_tensor=True, compile_=False, device="cpu")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
        raw = raw["model"]
    elif isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        raw = raw["state_dict"]
    sd = strip_compile_prefix(raw)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        # Not fatal, but a silent partial load would make every number below
        # meaningless, so say it loudly and at the top of the output.
        print(f"[ckpt] !! missing={len(missing)} unexpected={len(unexpected)}")
        for k in list(missing)[:5]:
            print(f"[ckpt]    missing   {k}")
        for k in list(unexpected)[:5]:
            print(f"[ckpt]    unexpected {k}")
    n = sum(p.numel() for p in model.parameters())
    print(f"[ckpt] {os.path.basename(ckpt_path)}: {len(sd)} tensors, {n/1e6:.2f} M params, "
          f"{len(missing)} missing / {len(unexpected)} unexpected")
    model = model.to(device)
    # eval() is the honest setting -- the released model is being used the way
    # the authors use it. It also moves the nested-tensor path into a
    # configuration the authors' own eval code never exercises (theirs is
    # non-nested), so `--train-mode` exists as an escape hatch if it misbehaves.
    return model.train() if train_mode else model.eval()


def make_batch(sh: dict, idx: list[int], device: str) -> tuple[CalibBatch, dict]:
    """Batch `idx` trajectories, each with ALL of its queries.

    Every query of a trajectory is taken, because that is the training batch
    shape (`TRAJ_MULTIPLIER` queries per trajectory) and a validation that uses
    a different one would be validating a code path training never takes.

    Raw quantities come back flattened PER PAIR -- p = trajectory*Q + j -- in
    exactly the order the model will emit its output rows, since a pair's
    labels are its trajectory's frames projected into that query's camera.
    """
    toff = sh["traj_offsets"]
    qoff = sh["query_offsets"]
    poff = sh["pair_offsets"]

    parts = [sh["traj_features"][toff[i]:toff[i + 1]] for i in idx]
    seq_lens = np.asarray([toff[i + 1] - toff[i] for i in idx], np.int64)
    counts = np.asarray([qoff[i + 1] - qoff[i] for i in idx], np.int32)
    offsets = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int64)

    pairs = [p for i in idx for p in range(int(qoff[i]), int(qoff[i + 1]))]
    b = CalibBatch(
        traj_values=torch.from_numpy(np.concatenate(parts)).float().to(device),
        offsets=torch.from_numpy(offsets).to(device),
        seq_lens=torch.from_numpy(seq_lens).to(device),
        traj_query_counts=torch.from_numpy(counts).to(device),
        query_features=torch.from_numpy(sh["query_features"][pairs]).float().to(device),
    )
    raw = {k: [sh[k][poff[p]:poff[p + 1]] for p in pairs]
           for k in ("uv", "z", "dist_m", "d_px", "d_min")}
    raw["visible"] = [sh["visible"][poff[p]:poff[p + 1]].astype(bool) for p in pairs]
    raw["in_frame"] = [sh["in_frame"][poff[p]:poff[p + 1]].astype(bool) for p in pairs]
    raw["wh"] = [sh["img_wh"][p] for p in pairs]
    raw["pairs"] = pairs
    return b, raw


def pad_targets(variant_coords: list[np.ndarray], vis: list[np.ndarray],
                dist: list[np.ndarray], s_max: int, device: str):
    """Pad to [P, S_max, ..] exactly the way the model pads its own output.

    Padding with zeros is not neutral: `prediction_head.py:238` pads the
    prediction with 0, and for the visibility head that is *logit 0*, i.e. 50%
    confident. Every metric below therefore carries its own mask; nothing may
    be averaged over the padded region.
    """
    P = len(variant_coords)
    c = np.zeros((P, s_max, 2), np.float32)
    v = np.zeros((P, s_max), np.float32)
    d = np.zeros((P, s_max), np.float32)
    m = np.zeros((P, s_max), np.float32)
    for i in range(P):
        n = len(variant_coords[i])
        c[i, :n] = variant_coords[i]
        v[i, :n] = vis[i].astype(np.float32)
        d[i, :n] = dist[i]
        m[i, :n] = 1.0
    T = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
    return L.Targets(coords=T(c), vis=T(v), dist=T(d), mask=T(m))


def f1_from_logits(logits: torch.Tensor, vis: torch.Tensor, mask: torch.Tensor):
    pred = (logits > 0) & (mask > 0)
    true = (vis > 0.5) & (mask > 0)
    tp = float((pred & true).sum())
    fp = float((pred & ~true).sum())
    fn = float((~pred & true).sum())
    if tp == 0:
        return 0.0, 0.0, 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec), prec, rec


def vis_sweep(vis_acc: dict) -> dict:
    """Score every candidate occlusion rule against the same fixed predictions.

    The model is not retrained or re-run per variant -- only the ground truth
    changes -- so a difference between variants is a difference in LABELS, which
    is exactly the question. Ranking is by F1, but the honest read is the pair
    (precision, recall): a rule that shifts both up is the better rule.
    """
    logit = torch.from_numpy(np.concatenate(vis_acc["logit"]))
    ones = torch.ones(logit.shape[0])
    z = np.concatenate(vis_acc["z"])
    inf = np.concatenate(vis_acc["in_frame"])
    d_px = np.concatenate(vis_acc["d_px"])
    d_min = np.concatenate(vis_acc["d_min"])

    out = {}
    for name, (mode, tol) in VIS_VARIANTS.items():
        tgt = visible_for(mode, tol, z, inf, d_px, d_min)
        f1, prec, rec = f1_from_logits(
            logit, torch.from_numpy(tgt.astype(np.float32)), ones)
        out[name] = {"f1": f1, "prec": prec, "rec": rec, "frac": float(tgt.mean())}
    return out


@torch.no_grad()
def run(model, sh: dict, args, device: str) -> dict:
    from scipy.stats import spearmanr

    off = sh["traj_offsets"]
    n = len(sh["seq_lens"])
    order = list(range(n))[:args.samples or n]

    # variant -> accumulated per-frame predictions/targets
    acc = {name: {"err": [], "err_px": []} for name in COORD_VARIANTS}
    dist_acc = {name: {"p": [], "t": []} for name in DIST_VARIANTS}
    # Raw occlusion inputs, kept so every candidate rule can be scored against
    # the SAME model output rather than re-running the forward pass per variant.
    vis_acc = {"logit": [], "in_frame": [], "z": [], "d_px": [], "d_min": []}
    loss_acc: dict[str, list] = {}

    t0 = time.time()
    n_pairs_done = 0
    for bi in range(0, len(order), args.batch_traj):
        idx = order[bi:bi + args.batch_traj]
        batch, raw = make_batch(sh, idx, device)
        pred = forward(model, batch)
        p_coords, p_logits, p_dists = (last(pred["center"]["coords"]),
                                       last(pred["visibility"]["logits"]),
                                       last(pred["distances"]["values"]))
        s_max = p_coords.shape[1]

        # Per PAIR, not per trajectory -- each pair has its own query camera and
        # therefore its own labels. Using len(idx) here silently truncated the
        # target lists to one entry per trajectory.
        n_pair = len(raw["pairs"])
        vis = [r.astype(np.float32) for r in raw["visible"]]
        coords_by_variant = {
            name: [fn(raw["uv"][k], int(raw["wh"][k][0]), int(raw["wh"][k][1]))
                   for k in range(n_pair)]
            for name, fn in COORD_VARIANTS.items()
        }
        dist_by_variant = {
            name: [fn(raw["dist_m"][k], raw["visible"][k]) for k in range(n_pair)]
            for name, fn in DIST_VARIANTS.items()
        }

        pc = p_coords.float().cpu().numpy()
        pl = p_logits.float().cpu().numpy().squeeze(-1)
        pd = p_dists.float().cpu().numpy()

        for k in range(len(vis)):
            nk = len(vis[k])
            if nk == 0:
                continue
            w, h = int(raw["wh"][k][0]), int(raw["wh"][k][1])
            vm = raw["visible"][k]                     # visible frames only from here on

            # Visibility is scored on every valid frame -- "this one is not
            # visible" is itself a prediction worth grading.
            vis_acc["logit"].append(pl[k, :nk])
            vis_acc["in_frame"].append(raw["in_frame"][k])
            vis_acc["z"].append(raw["z"][k])
            vis_acc["d_px"].append(raw["d_px"][k])
            vis_acc["d_min"].append(raw["d_min"][k])

            # Coordinates and distance are NOT. Those two heads are only ever
            # supervised on visible frames, and an invisible target has been
            # clipped to the image border by `labels.py:181-182` -- a position
            # the model could not produce even if it were perfect, because it is
            # off-screen. Averaging them in put the metric at 1.37 (i.e. "the
            # opposite corner") on a model whose predictions are demonstrably
            # within 4 px. Both flags below exist because of that one mistake.
            if not vm.any():
                continue
            for name in COORD_VARIANTS:
                d = pc[k, :nk] - coords_by_variant[name][k]
                acc[name]["err"].append(np.abs(d).mean(-1)[vm])
                px = np.stack([d[:, 1] * (w - 1) / 2.0, d[:, 0] * (h - 1) / 2.0], -1)
                acc[name]["err_px"].append(np.linalg.norm(px, axis=-1)[vm])
            for name in DIST_VARIANTS:
                dist_acc[name]["p"].append(pd[k, :nk][vm])
                dist_acc[name]["t"].append(dist_by_variant[name][k][vm])

        # The gate's literal question: what does OUR loss say about THEIR model?
        T = pad_targets(coords_by_variant["row_col/(n-1)"], vis,
                        dist_by_variant["max_visible"], s_max, device)
        out = L.compute_loss({"center": {"coords": [p_coords]},
                              "visibility": {"logits": [p_logits]},
                              "distances": {"values": [p_dists]}},
                             T, args.loss_weights)
        for k in ("l_pos", "l_vis", "l_dist", "total"):
            loss_acc.setdefault(k, []).append(float(out["per_iter"][0][k]))

        n_pairs_done += len(raw["pairs"])
        if (bi // args.batch_traj) % 10 == 0:
            print(f"[eval] {bi+len(idx)}/{len(order)} traj, {n_pairs_done} pairs  "
                  f"{time.time()-t0:.0f}s", flush=True)

    return {
        "coord": {name: {"l1": float(np.mean(np.concatenate(v["err"]))),
                         "l1_px": float(np.mean(np.concatenate(v["err_px"]))),
                         "median_px": float(np.median(np.concatenate(v["err_px"])))}
                  for name, v in acc.items()},
        # Spearman is invariant to a per-pair rescaling, so it cannot separate
        # `max_all` from `max_visible` WITHIN a pair -- what separates them is
        # the scale the model puts on each pair relative to the others. Hence
        # the means: whichever normalisation the authors used, the model's own
        # outputs should sit on that scale.
        "dist": {name: {"rho": float(spearmanr(np.concatenate(v["p"]),
                                               np.concatenate(v["t"]))[0]),
                        "pred_mean": float(np.concatenate(v["p"]).mean()),
                        "tgt_mean": float(np.concatenate(v["t"]).mean())}
                 for name, v in dist_acc.items()},
        "vis": vis_sweep(vis_acc),
        "loss": {k: float(np.mean(v)) for k, v in loss_acc.items()},
        "n_pairs": n_pairs_done,
    }


def forward(model, batch: CalibBatch) -> dict:
    """One forward, in the same call shape the training loop uses.

    Reusing `train.forward_step`'s exact argument list is deliberate: anything
    else risks validating a code path the training loop never takes, which is
    precisely the class of mistake this gate exists to find.
    """
    from .train import forward_step

    return forward_step(model, batch)


def last(x):
    """The final recursive iteration, whether the model returned a list or not.

    `model.py:694-696` hands back all K iterations in training mode and only the
    last one in eval. Which one we get depends on `--train-mode`, and the
    metrics must not care.
    """
    return x[-1] if isinstance(x, (list, tuple)) else x


def labelled_baseline(sh: dict, order: list[int]) -> dict:
    """What a constant predictor scores. The bar the author's model must clear.

    Scored on the same frames the model is scored on -- visible ones for the
    coordinate baseline. Grading the baseline over every frame while grading the
    model over visible frames would make the baseline look far worse than it is
    and turn the gate into a rubber stamp.
    """
    qoff, poff = sh["query_offsets"], sh["pair_offsets"]
    coord_err, px_err, vis, masks = [], [], [], []
    for i in order:
        for p in range(int(qoff[i]), int(qoff[i + 1])):
            sl = slice(poff[p], poff[p + 1])
            uv, W, H = sh["uv"][sl], int(sh["img_wh"][p][0]), int(sh["img_wh"][p][1])
            v = sh["visible"][sl].astype(bool)
            if not len(uv) or not v.any():
                continue
            tgt = _row_col(uv, W, H)[v]
            coord_err.append(np.abs(tgt).mean(-1))              # predict (0, 0)
            px = np.stack([tgt[:, 1] * (W - 1) / 2.0, tgt[:, 0] * (H - 1) / 2.0], -1)
            px_err.append(np.linalg.norm(px, axis=-1))
            # ...but the visibility baseline is over every frame: "predict
            # visible everywhere" is only a meaningful straw man at the true
            # base rate.
            vis.append(sh["visible"][sl].astype(bool))
            masks.append(np.ones(len(uv), np.float32))
    coord = float(np.mean(np.concatenate(coord_err)))
    px = float(np.mean(np.concatenate(px_err)))
    v = np.concatenate(vis)
    m = np.concatenate(masks)
    p = float((v * m).sum() / m.sum())
    # predicting "visible" everywhere: recall 1, precision p
    return {"coord_l1": coord, "coord_l1_px": px, "vis_f1": 2 * p / (1 + p) if p else 0.0,
            "vis_frac": p, "dist_rho": 0.0}


@torch.no_grad()
def qa_overlay(model, sh: dict, order: list[int], variant: str, args, device: str) -> str:
    """Draw the author's prediction and our target on the 224 square the model sees.

    The table reports 31 px; this shows what 31 px looks like, and whether the
    error is a plausible near-miss or a systematic offset that the sweep should
    already have flagged.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = os.path.join(os.path.dirname(args.shard) or ".", "qa")
    os.makedirs(out_dir, exist_ok=True)
    col_first = variant.startswith("col_row")
    written = 0

    for bi in range(0, len(order), args.batch_traj):
        if written >= args.qa:
            break
        idx = order[bi:bi + args.batch_traj]
        batch, raw = make_batch(sh, idx, device)
        p = last(forward(model, batch)["center"]["coords"]).float().cpu().numpy()

        for k in range(len(raw["pairs"])):
            if written >= args.qa:
                break
            nk = len(raw["visible"][k])
            if nk == 0:
                continue
            W, H = int(raw["wh"][k][0]), int(raw["wh"][k][1])
            tgt = COORD_VARIANTS[variant](raw["uv"][k], W, H)
            rgb = sh["query_rgb224"][raw["pairs"][k]]
            gh, gw = rgb.shape[:2]

            def to_px(c):
                col, row = (c[:nk, 0], c[:nk, 1]) if col_first else (c[:nk, 1], c[:nk, 0])
                return (col + 1) / 2 * (gw - 1), (row + 1) / 2 * (gh - 1)

            tx, ty = to_px(tgt)
            px_, py_ = to_px(p[k])

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(rgb)
            vis = raw["visible"][k]
            ax.plot(np.stack([tx[vis], px_[vis]]), np.stack([ty[vis], py_[vis]]),
                    "-", c="white", lw=0.8, alpha=0.6, zorder=2)
            ax.scatter(tx, ty, s=42, c="#2E7D8F", edgecolors="white", linewidths=0.7,
                       label="target (ours)", zorder=3)
            ax.scatter(px_, py_, s=42, c="#E08A3C", marker="x", linewidths=1.6,
                       label="author's prediction", zorder=4)
            err = np.linalg.norm(np.stack([tx - px_, ty - py_]), axis=0)[vis]
            med, mean = (np.median(err), err.mean()) if err.size else (float("nan"),) * 2
            ax.legend(fontsize=8, loc="upper right")
            ax.set_title(f"{variant}  S={nk}  visible={int(vis.sum())}\n"
                         f"median {med:.1f} px   mean {mean:.1f} px", fontsize=9)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"calib_{written:03d}.png"), dpi=110)
            plt.close(fig)
            written += 1
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--shard", default=DEFAULT_SHARD)
    ap.add_argument("--config", default="/home/weicong/lotis/final_config.yaml")
    ap.add_argument("--samples", type=int, default=0, help="0 = all")
    ap.add_argument("--batch-traj", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--train-mode", action="store_true",
                    help="run the model with dropout active (the overfit gate's path)")
    ap.add_argument("--qa", type=int, default=0,
                    help="write this many predicted-vs-target overlays for the winning variant")
    ap.add_argument("--gpu-guard", action="store_true")
    a = ap.parse_args()

    from .train import report_gpu
    report_gpu(a.gpu_guard)

    # `~` is a shell convention, not a filesystem one -- an unexpanded path
    # silently resolves against the cwd instead of the home directory.
    a.shard = os.path.abspath(os.path.expanduser(a.shard))
    a.checkpoint = os.path.abspath(os.path.expanduser(a.checkpoint))
    if a.out:
        a.out = os.path.abspath(os.path.expanduser(a.out))

    cfg = load_config(a.config)
    a.loss_weights = cfg.loss_weights

    files = resolve_shards(a.shard)
    sh = load_shards(files)
    meta = sh["meta"]
    print(f"[data] {a.shard}"
          + (f"  ({len(files)} shards)" if len(files) > 1 else ""))
    n_traj = len(sh["seq_lens"])
    n_pairs = len(sh["query_features"])
    print(f"[data] {n_traj} trajectories, {n_pairs} pairs ({meta.get('query_per_traj', 1)} "
          f"queries each), {int(sh['traj_offsets'][-1])} trajectory frames, "
          f"convention={meta['convention']}, seed={meta['seed']}")
    print(f"[data] visible fraction {float(sh['visible'].mean()):.3f}, "
          f"in-frame fraction {float(sh['in_frame'].mean()):.3f}")

    model = load_model(a.checkpoint, cfg, a.device, train_mode=a.train_mode)
    res = run(model, sh, a, a.device)
    order = list(range(len(sh["seq_lens"])))[:a.samples or len(sh["seq_lens"])]
    base = labelled_baseline(sh, order)

    # Name the checkpoint that was actually passed. This line used to read
    # "losses on the AUTHOR's model" no matter which checkpoint it scored, which
    # is exactly the wrong thing to get wrong: these numbers are the headline of
    # an "ours vs the authors" comparison, so mislabelling them silently swaps
    # the two models' results.
    print(f"\n=== our losses on {os.path.basename(a.checkpoint)} "
          f"({res['n_pairs']} pairs) ===")
    print(f"  l_pos={res['loss']['l_pos']:.4f}  l_vis={res['loss']['l_vis']:.4f}  "
          f"l_dist={res['loss']['l_dist']:.4f}  total={res['loss']['total']:.4f}")

    print(f"\n=== coordinate convention sweep (L1 over VISIBLE frames) ===")
    print(f"  {'variant':16s} {'L1 norm':>9s} {'mean px':>9s} {'med px':>8s} "
          f"{'baseline':>9s} {'gain':>7s}")
    ranked = sorted(res["coord"].items(), key=lambda kv: kv[1]["l1"])
    for name, m in ranked:
        gain = base["coord_l1"] / m["l1"] if m["l1"] > 0 else math.inf
        print(f"  {name:16s} {m['l1']:9.4f} {m['l1_px']:9.1f} {m['median_px']:8.1f} "
              f"{base['coord_l1']:9.4f} {gain:6.2f}x")
    winner = ranked[0][0]
    print(f"  -> best: {winner}")

    print(f"\n=== distance normalisation sweep (Spearman rho, visible) ===")
    print(f"  {'variant':16s} {'rho':>8s} {'pred mean':>10s} {'target mean':>12s}")
    for name, d in sorted(res["dist"].items(), key=lambda kv: -kv[1]["rho"]):
        print(f"  {name:16s} {d['rho']:+8.4f} {d['pred_mean']:10.4f} {d['tgt_mean']:12.4f}")
    # The predictions are identical across variants -- only the target they are
    # paired with changes -- so the variant whose target MEAN matches the
    # prediction mean is the scale the authors trained on.
    pm = next(iter(res["dist"].values()))["pred_mean"]
    winner_d = min(res["dist"], key=lambda n: abs(res["dist"][n]["tgt_mean"] - pm))
    print(f"  -> predicted mean {pm:.4f}; closest target scale: {winner_d} "
          f"({res['dist'][winner_d]['tgt_mean']:.4f})")

    print(f"\n=== occlusion-rule sweep (model fixed, threshold logit>0) ===")
    print(f"  {'rule':18s} {'F1':>7s} {'prec':>7s} {'rec':>7s} {'vis frac':>9s} "
          f"{'always-visible':>15s}")
    vs = sorted(res["vis"].items(), key=lambda kv: -kv[1]["f1"])
    for name, d in vs:
        straw = 2 * d["frac"] / (1 + d["frac"]) if d["frac"] else 0.0
        print(f"  {name:18s} {d['f1']:7.4f} {d['prec']:7.4f} {d['rec']:7.4f} "
              f"{d['frac']:9.3f} {straw:15.4f}")
    win_vis, best_vis = vs[0]
    print(f"  -> best: {win_vis}   (current rule in labels.py: "
          f"{res['vis'].get('min3x3 tol=0.15', {}).get('f1', float('nan')):.4f})")

    m = res["coord"][winner]
    ok_coord = m["l1"] < 0.7 * base["coord_l1"]
    ok_vis = best_vis["f1"] > 2 * best_vis["frac"] / (1 + best_vis["frac"]) + 0.05
    ok_dist = max(d["rho"] for d in res["dist"].values()) > 0.2
    verdict = "PASS" if (ok_coord and ok_vis and ok_dist) else "FAIL"
    print(f"\n=== GATE: {verdict} ===")
    print(f"  coord   {m['l1']:.4f} vs baseline {base['coord_l1']:.4f}  "
          f"({'ok' if ok_coord else 'TOO CLOSE TO BASELINE'})")
    print(f"  vis     F1 {best_vis['f1']:.4f} under '{win_vis}' "
          f"({best_vis['prec']:.2f}/{best_vis['rec']:.2f} P/R)  "
          f"({'ok' if ok_vis else 'TOO CLOSE TO BASELINE'})")
    print(f"  dist    best rho {max(d['rho'] for d in res['dist'].values()):+.4f}  "
          f"({'ok' if ok_dist else 'NO RANK SIGNAL'})")

    if a.qa:
        d = qa_overlay(model, sh, order, winner, a, a.device)
        print(f"[qa] {a.qa} overlays -> {d}")

    out = os.path.join(os.path.dirname(a.shard) or ".", "calib.json")
    if a.out:
        out = a.out
    # Drop the per-sample camera list: it is one entry per sample and would
    # dominate the file, while the distributions are what a reader wants.
    slim = {k: v for k, v in meta.items() if k != "cameras"}
    with open(out, "w") as f:
        json.dump({"checkpoint": a.checkpoint, "shard": a.shard, "config": a.config,
                   "verdict": verdict, "winner": winner, "baseline": base,
                   "model": res, "meta": slim}, f, indent=2)
    print(f"\n[out] {out}")
    print("[out] PASS on coords means our labels agree with the authors'; FAIL means "
          "fix the labels before spending GPU-days, not the model.")


if __name__ == "__main__":
    main()
