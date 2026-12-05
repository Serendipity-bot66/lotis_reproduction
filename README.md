# LoTIS Reproduction — ERG2081 Final Project

Reproduction of **LoTIS: Learning to Localize Reference Trajectories in Image-Space
for Visual Navigation** (Busch, Vahs, Yang, Ortega Peimbert, Cai, Tumova, Andersson;
arXiv:2602.18803v2), carried out at CUHK-Shenzhen for ERG2081.

The authors released the model code and the navigation-evaluation harness, but not the
training pipeline, the data generator, or the training corpus. This repository contains
our reimplementation of the training pipeline, the evaluation configs we added, the
trained checkpoint, per-episode simulation metrics, real-robot videos, and the LaTeX
source of the final report.

## What is here

| Path | Contents |
|---|---|
| `code/lotis_train/` | Training pipeline written for this project: data shards, synthetic and real data generation, augmentation, losses, MUON + AdamW with cautious weight decay, schedules, validation |
| `code/nav_eval_configs/` | Method configs (`lotis_method_*.yaml`) and dataset configs for the authors' `nav_eval` harness |
| `code/scripts/` | Scripts that produce every figure and table in the report |
| `results/eval/` | Per-episode metrics for 3,560 Gibson/HM3D episodes (trajectory arrays stripped) |
| `results/training/` | Full-run `metrics.jsonl`, loss curves, warm-start metrics |
| `results/tables/` | Success-rate and SPL comparison with the paper (Markdown and LaTeX) |
| `results/figures/` | Report figures (PDF) |
| `videos/` | Four real-robot runs: handheld reference, forward on-trajectory, backward on-trajectory, forward off-trajectory |
| `paper/` | `main.tex` (IEEEtran) and the compiled `main.pdf` |
| `weights/model_only.pth` | Our full-scale (40-epoch) checkpoint, stored with Git LFS |

## Results at a glance

Simulation, 3,560 episodes over Gibson and HM3D, ten conditions each:

| Metric | Value |
|---|---|
| Success-rate entries matching the paper exactly | 9 / 20 |
| Mean absolute success-rate deviation | 1.01 pp |
| Mean absolute SPL deviation | 0.89 pp |
| Largest success-rate disagreement | -3.3 pp (Gibson backward on-trajectory, cross-camera) and +4.4 pp (HM3D backward on-trajectory, cross-camera) |

The evaluation harness therefore reproduces the paper. When we trained the model
ourselves from scratch at paper scale (40 epochs, 125,439 steps, 5.2 days on one
RTX 4090 48 GB), offline localisation accuracy matched the authors' checkpoint
(0.0824 vs 0.0826 L1 distance) while closed-loop navigation did not: 71.1% versus
94.1% success rate on HM3D, with every failure a timeout. A 3,136-step warm start
from the authors' weights reaches 88.2% success rate. The report analyses the
divergence in Sections VI and VIII.

## Real-robot platform

Unitree Go2 EDU with a Jetson Orin NX, 640x480 camera. Reference walkthrough 26.4 s,
encoded at 8.6 to 9.7 s into a 4.58 GB feature set; query encoding 30 ms, inference
19 ms, and the closed loop takes 569-573 ms per decision (about 1.75 Hz). Runs with a camera at the reference height succeed.
Runs with a mismatched camera height (the cross-camera condition) failed in every
attempt, which is the main deployment limitation we report.

## Reproducing

1. Clone the authors' repository (`https://github.com/KTH-RPL/lotis`) for `nav_eval`,
   the model definition, and DINOv3 loading.
2. Copy `code/lotis_train/` into the repository root and `code/nav_eval_configs/*`
   into `nav_eval/configs/`. The dataset YAMLs expect the corpus layout described in
   `code/lotis_train/datagen/`.
3. Install PyTorch and the DINOv3 weights (`dinov3_vitb16_pretrain.pth`, not
   redistributed here).
4. Train with `python -m lotis_train.train --config code/lotis_train/config.py`.
   The full run uses effective batch size 64 and 40 epochs.
5. Evaluate with `nav_eval` using `lotis_method_ours.yaml` and the matching dataset
   config. Episode metrics land in `results/eval`.
6. Regenerate figures with the scripts in `code/scripts/`. Each script prints the
   paths it expects.

The 349 GB training corpus is not redistributed. `code/lotis_train/datagen/`
regenerates it from Habitat scenes and the public LILocBench trajectories.

## Not included

- `final_model.pth` from the authors (113 MB): download it from
  `https://github.com/KTH-RPL/lotis`.
- DINOv3 backbone weights (license-gated by Meta).
- Raw RGB-D frames and feature shards for the corpus.

## License

Our code in `code/` and `weights/` is released under the MIT License (see `LICENSE`).
LoTIS itself is MIT licensed by KTH-RPL; DINOv3 has its own license. The report text
and figures are course work and are not licensed for redistribution.

## Citation

```bibtex
@article{busch2026lotis,
  title   = {Learning to Localize Reference Trajectories in Image-Space for Visual Navigation},
  author  = {Finn Lukas Busch and Matti Vahs and Quantao Yang and Jes{\'u}s Gerardo Ortega Peimbert and Yixi Cai and Jana Tumova and Olov Andersson},
  journal = {arXiv preprint arXiv:2602.18803},
  year    = {2026}
}
```
