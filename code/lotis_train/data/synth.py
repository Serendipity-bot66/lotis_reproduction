"""Synthetic batch for the Stage 2 overfit gate.

WHAT THIS DOES AND DOES NOT TEST.

It tests the plumbing: jagged-NestedTensor assembly, the pair ordering produced
by `traj_query_counts`, target packing, the padding mask, all three loss heads,
the Muon/AdamW split, BF16 autocast, gradient clipping, and that a step produces
a finite gradient. If the three losses do not drive to ~0 on a fixed batch of 32
pairs, one of those is broken.

It does NOT test the labels. The targets here are a deterministic function of
the features, so "the loss went to zero" only says the model fit them. Whether
our projected coordinates, occlusion mask and distance normalisation agree with
the authors' is a separate and far more expensive question, and it is the whole
job of Stage 3 (run the released `final_model.pth` through our loss).

The targets are deliberately shaped like the real ones -- coords in [-1, 1] via
tanh, distances in [0, 1], visibility a hard 0/1 boundary -- so the loss
surfaces behave the same way they will on real data.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SynthBatch:
    traj_values: torch.Tensor      # [sum(S_i), 14, 14, 768]  -> NJT over dim 0
    offsets: torch.Tensor          # [B + 1] int64
    seq_lens: torch.Tensor         # [B] int64
    traj_query_counts: torch.Tensor  # [B] int32
    query_features: torch.Tensor   # [sum(counts), 14, 14, 768]
    coords: torch.Tensor           # [P, S_max, 2]
    vis: torch.Tensor              # [P, S_max]
    dist: torch.Tensor             # [P, S_max]
    mask: torch.Tensor             # [P, S_max]

    @property
    def n_pairs(self) -> int:
        return self.query_features.shape[0]


def make_batch(n_traj: int = 4, n_queries_per_traj: int = 8, s_range=(8, 20),
               feature_dim: int = 768, patch: int = 14, seed: int = 0,
               device: str = "cpu", dtype=torch.float32) -> SynthBatch:
    """One fixed, learnable batch. Call once; reuse every step for overfitting."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    seq_lens = torch.randint(s_range[0], s_range[1] + 1, (n_traj,), generator=g)
    # Deliberately ragged: uniform lengths would hide the padding mask entirely.
    if n_traj > 1 and len(set(seq_lens.tolist())) == 1:
        seq_lens[0] = seq_lens[0] + 1

    total_frames = int(seq_lens.sum())
    traj_values = torch.randn(total_frames, patch, patch, feature_dim,
                              generator=g, dtype=torch.float32)

    offsets = torch.zeros(n_traj + 1, dtype=torch.int64)
    offsets[1:] = seq_lens.cumsum(0)

    counts = torch.full((n_traj,), n_queries_per_traj, dtype=torch.int32)
    n_pairs = int(counts.sum())
    query_features = torch.randn(n_pairs, patch, patch, feature_dim,
                                 generator=g, dtype=torch.float32)

    # ---- targets: a deterministic, learnable function of the features -------
    # feat_i = [ query_pool ; frame_pool_i ]  ->  driven by cross-attention.
    q_pool = query_features.mean(dim=(1, 2))                    # [P, C]
    t_pool = traj_values.mean(dim=(1, 2))                       # [F, C]

    # Pooled features are means over 196 patches, so each entry is ~N(0, 1/196)
    # and a naive unit-scale projection of them lands every distance target on
    # sigmoid(0.1) ~ 0.52 -- a near-constant label that pins L_dist at its own
    # variance no matter how well the head learns. Renormalise the pooled
    # vectors to unit length and draw the projections at unit scale so the
    # targets actually spread over their range.
    W_c = torch.randn(2, 2 * feature_dim, generator=g)
    W_d = torch.randn(1, 2 * feature_dim, generator=g)
    w_v = torch.randn(2 * feature_dim, generator=g)

    s_max = int(seq_lens.max())
    coords = torch.zeros(n_pairs, s_max, 2)
    vis = torch.zeros(n_pairs, s_max)
    dist = torch.zeros(n_pairs, s_max)
    mask = torch.zeros(n_pairs, s_max)

    pair = 0
    for i in range(n_traj):
        s_i = int(seq_lens[i])
        # each trajectory is repeated `counts[i]` times in the model's batch
        for j in range(int(counts[i])):
            q = q_pool[pair]
            feat = torch.cat([q.unsqueeze(0).expand(s_i, -1), t_pool[offsets[i]:offsets[i + 1]]], dim=-1)
            feat = torch.nn.functional.normalize(feat, dim=-1)
            coords[pair, :s_i] = torch.tanh(feat @ W_c.T)
            dist[pair, :s_i] = torch.sigmoid(feat @ W_d.T).squeeze(-1)
            vis[pair, :s_i] = (feat @ w_v > 0).float()
            mask[pair, :s_i] = 1.0
            pair += 1

    T = lambda x: x.to(device=device, dtype=dtype)  # noqa: E731
    return SynthBatch(
        traj_values=T(traj_values),
        offsets=offsets.to(device),
        seq_lens=seq_lens.to(device),
        traj_query_counts=counts.to(device),
        query_features=T(query_features),
        coords=T(coords),
        vis=T(vis),
        dist=T(dist),
        mask=T(mask),
    )
