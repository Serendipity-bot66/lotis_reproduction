import os, numpy as np, habitat_sim, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
for _f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"]:
    try: _fm.fontManager.addfont(_f)
    except Exception as _e: print("font skip:", _f)
matplotlib.rcParams["font.family"] = "Noto Sans CJK SC"
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib import cm

from nav_eval.config import load_config
from nav_eval.habitat import discover_scenes, HabitatRuntime
from nav_eval.dataset import NavigationDataset
from lotis import TrajectoryLocalizer

SCENES = "/media/hdd1/weicong/habitat-data"
EVALDS = "/home/weicong/lotis-eval/extracted/gibson"
OUT = "/home/weicong/lotis_work/viz"

loc = TrajectoryLocalizer.from_checkpoint(
    checkpoint_path="final_model.pth", config_path="final_config.yaml",
    device="cuda", dinov3_weights="/home/weicong/lotis/dinov3_vitb16_pretrain.pth",
    dinov3_repo="./dinov3")

CASES = [
  ("on_start_forward_matched_camera",  "on_traj",  "forward",    False),
  ("off_start_forward_cross_camera",   "off_traj", "forward",    True),
  ("on_start_backward_cross_camera",   "on_traj",  "backward",   True),
  ("off_start_any_cross_camera",       "off_traj", "goal_point", True),
]

cfg = load_config("nav_eval/configs/datasets/gibson.yaml")
for sd in cfg.simulator.scene_datasets:
    sd.data_path = SCENES
scene_infos = discover_scenes(cfg.simulator.scene_datasets)
by_id = {s["scene_id"]: s for s in scene_infos}

def render(rt, pos, rot, rel=None):
    st = habitat_sim.AgentState()
    st.position = np.asarray(pos, dtype=np.float32)
    st.rotation = rot
    rt.sim.agents[0].set_state(st)
    rt.reset_camera_rotation(0)
    if rel is not None:
        rt.update_rel_camera_rotation(0, habitat_sim.utils.common.quat_from_coeffs(np.asarray(rel, dtype=np.float32)))
    return rt.get_observations([0], [habitat_sim.SensorType.COLOR])[0]["color_sensor"][:, :, :3]

for name, qt, tm, aug in CASES:
    print(f"\n=== {name} ===")
    ds = NavigationDataset(dataset_path=EVALDS, max_queries_per_trajectory=2,
                           use_augmented=aug, query_type=qt, tracking_mode=tm)
    ep = next(iter(ds))
    info = by_id[ep["scene_id"]]
    rt = HabitatRuntime(cfg.simulator)
    rt.initialize(info["scene_path"], info["scene_dataset_config"], info["needs_lighting"])
    rt.load_navmesh()

    # 1) 参考轨迹帧（用轨迹相机参数）
    cp = ep["metadata"]["camera_params"]
    rt.update_camera_params(0, cp["fov"], cp["height"], cp["aspect_ratio"])
    rels = ep.get("aug_rel_rotations") or [None]*len(ep["rotations"])
    frames = [render(rt, p, r, rel) for p, r, rel in zip(ep["poses"], ep["rotations"], rels)]

    # 2) query 视图（用 query 相机参数）
    qcp = ep["query_pose"]["camera_params"]
    rt.update_camera_params(0, qcp["fov"], qcp["height"], qcp["aspect_ratio"])
    qview = render(rt, ep["query_pose"]["position"],
                   habitat_sim.utils.common.quat_from_coeffs(np.asarray(ep["query_pose"]["rotation"], dtype=np.float32)))

    # 3) LoTIS
    enc = loc.encode_trajectory(frames)
    res = loc.localize(qview, enc)
    rt.close()

    if tm == "backward": goal_idx = 0
    elif tm == "goal_point": goal_idx = ep["goal_point_id"]
    else: goal_idx = len(frames) - 1

    # ---- 绘图 ----
    n = len(frames)
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1.45, 1.45], hspace=0.28, wspace=0.08)

    idxs = np.linspace(0, n-1, 8).astype(int)
    for k, i in enumerate(idxs):
        ax = fig.add_subplot(gs[0, k//2] if False else gs[0, min(k//2, 3)])
    # 上一行改为 8 格
    fig.clf()
    gs = fig.add_gridspec(3, 8, height_ratios=[1, 1.6, 1.6], hspace=0.22, wspace=0.06)
    for k, i in enumerate(idxs):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(frames[i]); ax.set_title(f"traj[{i}]", fontsize=9)
        ax.axis("off")
        if i == goal_idx:
            for s in ax.spines.values(): s.set_color("lime"); s.set_linewidth(3)

    ax = fig.add_subplot(gs[1, :5]); ax.imshow(qview); ax.axis("off")
    ax.set_title(f"query view + LoTIS prediction   (vis>0.5 阈值)", fontsize=11)

    h, w = qview.shape[:2]
    vis = res.visibility > 0.5
    vi = np.where(vis)[0]
    if vi.size:
        c = res.coords[vis]
        px, py = (c[:,1]+1)/2*w, (c[:,0]+1)/2*h
        col = cm.jet(vi/max(1, n-1))
        d = res.distances[vis]; dmin, dmax = d.min(), d.max()
        norm = (d-dmin)/(dmax-dmin) if dmax > dmin else np.zeros_like(d)
        ax.scatter(px, py, c=col, s=140*(1-0.65*norm), edgecolors="white", linewidths=1.2, zorder=3)
        cons = vi[1:] == vi[:-1]+1
        for a, b in zip(np.where(cons)[0], np.where(cons)[0]+1):
            ax.plot([px[a], px[b]], [py[a], py[b]], c="white", lw=2.0, alpha=0.85, zorder=2)
        if goal_idx in vi:
            g = int(np.where(vi == goal_idx)[0][0])
            ax.scatter([px[g]], [py[g]], marker="*", s=900, c="yellow",
                       edgecolors="red", linewidths=2.2, zorder=4)
            ax.annotate("GOAL", (px[g], py[g]), color="yellow", fontsize=11, weight="bold",
                        xytext=(px[g]+18, py[g]-18), zorder=5,
                        bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.65))

    ax = fig.add_subplot(gs[1, 5:]); ax.imshow(frames[goal_idx]); ax.axis("off")
    ax.set_title(f"goal frame  traj[{goal_idx}]", fontsize=11)

    ax = fig.add_subplot(gs[2, :5]); ax.axis("off")
    ax.plot(range(n), res.visibility, "-o", ms=3.5, c="tab:blue")
    ax.axhline(0.5, ls="--", c="red", lw=1); ax.axvline(goal_idx, ls=":", c="green", lw=2)
    ax.set_ylim(-0.05, 1.05); ax.set_xlabel("trajectory frame"); ax.set_ylabel("visibility")
    ax.set_title("逐帧可见性预测（红线=阈值0.5，绿线=goal 帧）", fontsize=11)

    ax = fig.add_subplot(gs[2, 5:]); ax.axis("off")
    ax.plot(range(n), res.distances, "-o", ms=3.5, c="tab:orange")
    ax.axvline(goal_idx, ls=":", c="green", lw=2)
    ax.set_xlabel("trajectory frame"); ax.set_ylabel("distance (m)")
    ax.set_title("逐帧相对距离预测", fontsize=11)

    fig.suptitle(f"{name}   |   scene={ep['scene_id']} traj={ep['trajectory_id']} query={ep['query_id']}"
                 f"   |   closest_frame={res.closest_frame()}   visible={len(res.visible_indices())}/{n}",
                 fontsize=13, y=0.985)
    p = f"{OUT}/{name}.png"
    fig.savefig(p, dpi=95, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✅ 已保存 {p}   closest={res.closest_frame()}  可见={len(res.visible_indices())}/{n}")

print("\n完成")
