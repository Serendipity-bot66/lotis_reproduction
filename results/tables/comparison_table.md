# LoTIS 复现结果与论文对照

对照对象：论文 Table I 的 **LoTIS + obstacle avoidance** 栏
（依据：评测配置 `use_geodesic_follower: true` 即论文所述避障组件）

## GIBSON  (10 条件 × 1520 次运行)

| 条件 | 相机 | 论文 SR | 复现 SR | ΔSR | 论文 SPL | 复现 SPL | ΔSPL |
|---|---|---:|---:|---:|---:|---:|---:|
| Forward, on-traj | matched | 100.0 | 100.0 | +0.0 **✓** | 99.9 | 99.9 | +0.0 |
| Forward, on-traj | cross | 98.0 | 98.7 | +0.7 | 96.1 | 96.7 | +0.6 |
| Backward, on-traj | matched | 97.4 | 97.4 | +0.0 **✓** | 89.9 | 90.6 | +0.7 |
| Backward, on-traj | cross | 89.5 | 86.2 | -3.3 | 83.6 | 80.5 | -3.1 |
| Forward, off-traj | matched | 98.7 | 98.0 | -0.7 | 93.9 | 94.4 | +0.5 |
| Forward, off-traj | cross | 94.7 | 94.7 | +0.0 **✓** | 87.8 | 87.2 | -0.6 |
| Backward, off-traj | matched | 96.7 | 96.7 | +0.0 **✓** | 87.6 | 87.4 | -0.2 |
| Backward, off-traj | cross | 90.8 | 89.5 | -1.3 | 81.9 | 81.7 | -0.2 |
| Any point, off-traj | matched | 98.0 | 98.0 | +0.0 **✓** | 92.4 | 93.3 | +0.9 |
| Any point, off-traj | cross | 95.4 | 97.4 | +2.0 | 87.9 | 87.1 | -0.8 |

- **SR 完全一致 5/10**；平均绝对偏差 **0.80 pp**，最大 3.30 pp
- **SPL 平均绝对偏差 0.76 pp**，最大 3.10 pp

## HM3D  (10 条件 × 2040 次运行)

| 条件 | 相机 | 论文 SR | 复现 SR | ΔSR | 论文 SPL | 复现 SPL | ΔSPL |
|---|---|---:|---:|---:|---:|---:|---:|
| Forward, on-traj | matched | 100.0 | 100.0 | +0.0 **✓** | 99.8 | 99.8 | +0.0 |
| Forward, on-traj | cross | 97.5 | 97.5 | +0.0 **✓** | 96.7 | 96.7 | +0.0 |
| Backward, on-traj | matched | 96.1 | 94.1 | -2.0 | 90.7 | 89.2 | -1.5 |
| Backward, on-traj | cross | 84.8 | 89.2 | +4.4 | 80.2 | 83.3 | +3.1 |
| Forward, off-traj | matched | 95.1 | 94.1 | -1.0 | 89.6 | 88.9 | -0.7 |
| Forward, off-traj | cross | 92.2 | 91.7 | -0.5 | 85.1 | 84.2 | -0.9 |
| Backward, off-traj | matched | 92.6 | 90.7 | -1.9 | 83.2 | 81.7 | -1.5 |
| Backward, off-traj | cross | 86.8 | 89.2 | +2.4 | 76.2 | 77.9 | +1.7 |
| Any point, off-traj | matched | 94.1 | 94.1 | +0.0 **✓** | 90.0 | 89.6 | -0.4 |
| Any point, off-traj | cross | 94.1 | 94.1 | +0.0 **✓** | 88.2 | 88.7 | +0.5 |

- **SR 完全一致 4/10**；平均绝对偏差 **1.22 pp**，最大 4.40 pp
- **SPL 平均绝对偏差 1.03 pp**，最大 3.10 pp

## 汇总

| | Gibson | HM3D | 合计 |
|---|---:|---:|---:|
| 条件数 | 10 | 10 | 20 |
| episodes | 1520 | 2040 | 3560 |
| **SR 完全一致** | **5/10** | **4/10** | **9/20** |
| SR 平均绝对偏差 | 0.80 pp | 1.22 pp | 1.01 pp |
| SPL 平均绝对偏差 | 0.76 pp | 1.03 pp | 0.89 pp |

**未复现部分**：真机实验（Table II）、消融实验（Table A1）、基线对比（ViNT / FAINT / NoMaD，`nav_eval` 仅提供 `lotis` 一个方法）。

