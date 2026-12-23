#!/usr/bin/env python3
"""
阶段 2 第 1 步：看看相机看到什么，并检查"像素 → 3D 坐标"算得对不对（不调用模型）

做的事：
  1. 按阶段 1 的任务和 seed 摆好场景
  2. 渲染一张 RGB-D 图像，在上面画出 MOKA 风格的候选点（P1, P2, ...）和 5×5 网格（a1 ... e5）
  3. 用两种方法把每个物体换算回世界坐标，和仿真器里的真实位置比，打印误差：
       方法 1：候选点像素 + 该像素的深度 → 3D（MOKA 原文的做法）
       方法 2：物体整个掩码的 3D 点 → 包围盒中心（我们的改进）
  4. 把网格每一格的中心换算到桌面上
  5. 保存三张图：原图、带标记的图（之后要发给模型的就是这张）、深度图

运行（必须在 cap 目录下）：
  cd ~/agent_ws/stage1/cap
  python ~/agent_ws/stage2/look.py --task A1 --seed 0 --view top
  python ~/agent_ws/stage2/look.py --task A1 --seed 0 --view front
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "stage1"))

import numpy as np  # noqa: E402
from bench import TASKS, TabletopBench  # noqa: E402
from marks import (candidates, draw_marks, grid_tiles, object_masks, object_xyz,  # noqa: E402
                   pixel_to_world, render)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="A1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", default="top", choices=["top", "front"], help="top 俯视（MOKA 用的）；front 阶段 1 视频的斜视角")
    ap.add_argument("--size", type=int, default=480, help="图像边长（像素）")
    ap.add_argument("--contour", type=int, default=0, help="每个物体在轮廓上多取几个候选点（MOKA 原文的做法）")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "look"))
    a = ap.parse_args()

    import imageio
    os.makedirs(a.out, exist_ok=True)
    b = TabletopBench().reset(TASKS[a.task], a.seed)
    cam = render(b.env, size=a.size, view=a.view)
    masks = object_masks(b.env, cam, b.objects)
    cands = candidates(masks, k_contour=a.contour)

    print(f"任务 {a.task} seed={a.seed}：{TASKS[a.task].instruction}")
    print(f"视角 {a.view}，图像 {a.size}×{a.size}，焦距 {cam['K'][0, 0]:.0f} 像素，"
          f"相机在 ({cam['t'][0]:.2f}, {cam['t'][1]:.2f}, {cam['t'][2]:.2f})\n")
    print(f"{'标签':<5}{'物体':<14}{'像素 (u, v)':<16}{'深度':>8}   {'真实 xy':<18}{'方法1 误差':>10}{'方法2 误差':>10}")
    e1s, e2s = [], []
    for lab, name, u, v in cands:
        true = np.asarray(b.env.get_obj_pos(name), np.float32)
        est1 = pixel_to_world(u, v, cam)                 # 方法 1：一个像素的深度
        est2 = object_xyz(masks[name], cam)              # 方法 2：整个物体的 3D 点
        e1 = float(np.linalg.norm(est1[:2] - true[:2])) * 1000
        e2 = float(np.linalg.norm(est2[:2] - true[:2])) * 1000
        e1s.append(e1); e2s.append(e2)
        d = cam["depth"][int(v), int(u)]
        print(f"{lab:<5}{name:<14}({u:5.1f}, {v:5.1f})   {d:5.3f} m   ({true[0]:+.3f}, {true[1]:+.3f})   "
              f"{e1:7.1f} mm{e2:7.1f} mm")
    print(f"\n水平误差  方法 1：平均 {np.mean(e1s):.1f} mm，最大 {np.max(e1s):.1f} mm   "
          f"方法 2：平均 {np.mean(e2s):.1f} mm，最大 {np.max(e2s):.1f} mm\n")

    print("网格每格中心对应桌面上的哪里（四个角和中间）：")
    tiles = grid_tiles(a.size)
    for lab in ["a5", "e5", "c3", "a1", "e1"]:
        u, v = tiles[lab]
        w = pixel_to_world(u, v, cam)
        print(f"  {lab}: 像素 ({u:5.1f}, {v:5.1f}) → (x={w[0]:+.3f}, y={w[1]:+.3f}, z={w[2]:+.3f})")

    stem = os.path.join(a.out, f"{a.task}_s{a.seed}_{a.view}")
    imageio.imwrite(stem + "_raw.png", cam["color"])
    imageio.imwrite(stem + "_marks.png", draw_marks(cam["color"], cands))
    dvis = cam["depth"]
    lo, hi = np.percentile(dvis, 1), np.percentile(dvis, 99)
    dvis = ((hi - dvis.clip(lo, hi)) / (hi - lo) * 255).astype(np.uint8)     # 近处亮、远处暗
    imageio.imwrite(stem + "_depth.png", dvis)
    np.savez_compressed(stem + "_cam.npz", color=cam["color"], depth=cam["depth"], seg=cam["seg"],
                        K=cam["K"], R=cam["R"], t=cam["t"],
                        labels=np.array([c[0] for c in cands]), names=np.array([c[1] for c in cands]),
                        uv=np.array([(c[2], c[3]) for c in cands], np.float32))
    print(f"\n已保存：{stem}_raw.png、_marks.png、_depth.png、_cam.npz")


if __name__ == "__main__":
    main()
