"""Train-time augmentation -- OURS, not the authors'.

Read this before citing it as part of the reproduction. The authors' released
`final_config.yaml` turns every augmentation knob OFF:

    AUGMENT_ROTATION: false
    AUGMENT_DINO: false
    FRAME_MASK_PROB: 0.0
    TEMPORAL_ROPE_JITTER: false

So unlike the Muon weight decay (where the config says 0.05 and we pass 0.0,
i.e. we are demonstrably wrong), reviving augmentation is a deviation from the
paper, not a restoration of it. Nothing here should be described as "the
author's augmentation".

WHY IT IS STILL WORTH TRYING. Every knob being off is exactly what makes the
overfitting problem worse: with a fixed camera per sample and no augmentation,
one sample presented 15-40 times is the same tensor 15-40 times. The measured
signature was a coord L1 of 0.0124 on a training shard against 0.1225 on a
held-out shard -- a 10x gap, with the training number far below anything the
released model reaches anywhere.

WHAT IS IMPLEMENTED, AND WHY ONLY THIS. Only augmentations that leave the label
provably untouched are admissible here, because the labels are per (pair, frame)
2D projections computed at generation time; an augmentation that moves the
picture without moving its labels trains the model on a lie. Frame dropout
qualifies: dropping trajectory frame k removes exactly one row from every pair's
label array, so what remains is still the projection of the frames that remain.

Rotation of the query image was NOT implemented. Rotating a 14x14 patch grid is
cheap and exact only for multiples of 90 degrees, which is a strange camera
change to train on, and rotating by an arbitrary angle would require resampling
the features and would leave the sub-patch label positions wrong.
"""
from __future__ import annotations

import numpy as np


def drop_frames(trajs, labels, seq_lens, counts, p: float, min_frames: int,
                rng: np.random.Generator):
    """Drop each trajectory frame independently with probability `p`.

    `trajs[i]` is [S_i, D]; `labels[j]` is [S_i, 4] for pair j, and trajectory i
    owns the `counts[i]` consecutive label arrays starting at its running offset.
    Both are masked by the same boolean, so the pairing between a frame and its
    label row is preserved exactly.

    `min_frames` guards against a trajectory collapsing to one or zero frames:
    the recurrence and the RoPE indexing need a sequence to exist. A trajectory
    that would fall below it is re-drawn as an exact `min_frames`-subset instead,
    which keeps the result random rather than quietly reverting to no dropout.

    Returns fresh lists; the inputs are not modified.
    """
    if p <= 0.0:
        return trajs, labels, seq_lens, counts

    out_t, out_l, out_s, out_c = [], [], [], []
    j = 0
    for t, s, c in zip(trajs, seq_lens, counts):
        s = int(s)
        keep = rng.random(s) >= p
        n_keep = int(keep.sum())
        if n_keep < min_frames:
            keep = np.zeros(s, bool)
            take = min(min_frames, s)
            if take:
                keep[rng.choice(s, size=take, replace=False)] = True
            n_keep = int(keep.sum())
        out_t.append(t[keep])
        out_s.append(n_keep)
        out_c.append(c)
        for k in range(c):
            out_l.append(labels[j + k][keep])
        j += c
    return out_t, out_l, out_s, out_c
