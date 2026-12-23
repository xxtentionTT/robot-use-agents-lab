#!/usr/bin/env python3
"""
阶段 1 的可视化：让每个回合都"看得见"。

  Recorder      挂在 bench 上，实验过程中记录：
                  - 字幕事件（LLM 说了什么、执行了什么动作、结果如何），和视频帧对齐
                  - 关键帧：开局一张 + 每个动作之后一张（不录视频也会记，开销很小）
  write_video   把视频帧叠加上字幕：顶部是方法名和指令，底部滚动显示最近的事件，结尾显示成功/失败
  storyboard    把关键帧横向拼成一张图，每张下面写着刚执行的动作和结果
  side_by_side  把几个视频并排拼在一起（同一个任务、同一个 seed、不同方法）

只用英文字幕（OpenCV/PIL 默认字体不支持中文），方法名、动作本来也都是英文。
"""
import os
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {  # 字幕颜色（RGB）
    "action": (255, 255, 255), "ok": (90, 220, 110), "fail": (255, 95, 95), "refused": (255, 170, 60),
    "llm": (130, 190, 255), "note": (230, 210, 120),
}
METHOD_LABEL = {
    "plan": "PLAN  (open-loop plan, no feedback)",
    "saycan": "SAYCAN  (LLM score x feasibility)",
    "im": "INNER MONOLOGUE  (language feedback)",
    "cap": "CODE AS POLICIES  (writes code)",
    "cap_check": "CaP + RETRY EXAMPLE  (example checks return values)",
    "cap_check2": "CaP + RETRY IN MATCHING EXAMPLE",
    "cap_lenient": "CaP + LENIENT HARNESS  (harmless imports removed)",
    "cap_official": "CaP OFFICIAL  (original prompts + fgen)",
}


def _font(size, bold=False):
    for p in ([f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
               f"/usr/share/fonts/truetype/dejavu/DejaVuSansMono{'-Bold' if bold else ''}.ttf"]):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


F_HEAD, F_BODY, F_BIG, F_SMALL = _font(17, True), _font(15), _font(34, True), _font(13)


def _kind_of(msg):
    if msg.startswith("success"):
        return "ok"
    if msg.startswith("refused"):
        return "refused"
    return "fail"


class Recorder:
    def __init__(self):
        self.reset(None)

    def reset(self, env):
        self.env = env
        self.events = []      # (帧序号, 文字, 类型)
        self.keyframes = []   # (图像, 标签, 类型)

    def _frame_idx(self):
        cv = getattr(self.env, "cache_video", None) if self.env is not None else None
        return len(cv) if cv is not None else 0

    def caption(self, text, kind="note"):
        self.events.append((self._frame_idx(), str(text), kind))

    def snapshot(self, label, kind="note"):
        if self.env is None:
            return
        img = np.asarray(self.env.get_camera_image())[..., :3]
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        self.keyframes.append((img.copy(), str(label), kind))


# ------------------------------------------------------------------ 画面板
def _text_panel(w, h, lines, bg=(24, 26, 32)):
    """lines: [(文字, 颜色, 字体)]；超出宽度自动换行，超出高度只保留最后几行"""
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    wrapped = []
    for text, color, font in lines:
        avg = max(font.getlength("abcdefghij") / 10, 1)
        for i, part in enumerate(textwrap.wrap(text, width=max(int((w - 20) / avg), 10)) or [""]):
            wrapped.append(("   " + part if i else part, color, font))
    y, lh = 8, 21
    keep = wrapped[-max((h - 8) // lh, 1):]
    for text, color, font in keep:
        d.text((10, y), text, fill=color, font=font)
        y += lh
    return np.asarray(im)


def _header(w, method, task_id, instruction):
    label = METHOD_LABEL.get(method, method.upper())
    return _text_panel(w, 70, [(label, (255, 255, 255), F_HEAD),
                               (f"[{task_id}] {instruction}", (200, 200, 200), F_BODY)], bg=(40, 44, 58))


def _banner(img, success, reason):
    im = Image.fromarray(img.copy())
    d = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    cy = int(h * 0.14)   # 放在画面上方的背景区域，不挡住桌面
    d.rectangle([0, cy - 40, w, cy + 40], fill=(0, 0, 0, 170))
    text = "SUCCESS" if success else "FAILED"
    col = COLORS["ok"] if success else COLORS["fail"]
    d.text((w // 2 - F_BIG.getlength(text) / 2, cy - 36), text, fill=col, font=F_BIG)
    if reason:
        d.text((w // 2 - F_SMALL.getlength(reason) / 2, cy + 12), reason, fill=(230, 230, 230), font=F_SMALL)
    return np.asarray(im)


# ------------------------------------------------------------------ 视频
def write_video(path, frames, events, method, task_id, instruction, success, reason="", fps=12, scale=1.5):
    """frames：仿真录下的原始帧；events：Recorder.events"""
    if not frames:
        return False
    import imageio
    first = np.asarray(frames[0])[..., :3]
    H, W = int(first.shape[0] * scale), int(first.shape[1] * scale)
    head = _header(W, method, task_id, instruction)
    panels = {}

    def panel_for(n_events):
        if n_events not in panels:   # 同样的字幕只画一次
            lines = [(t, COLORS.get(k, (255, 255, 255)), F_BODY) for _, t, k in events[:n_events][-6:]]
            panels[n_events] = _text_panel(W, 150, lines)
        return panels[n_events]

    out = []
    ev_idx = [e[0] for e in events]
    for i, f in enumerate(frames):
        img = cv2.resize(np.asarray(f)[..., :3].astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
        n = sum(1 for e in ev_idx if e <= i)
        out.append(np.vstack([head, img, panel_for(n)]))
    # 结尾：最后一帧加上成功/失败横幅，停留 2.5 秒
    last = cv2.resize(np.asarray(frames[-1])[..., :3].astype(np.uint8), (W, H))
    end = np.vstack([head, _banner(last, success, reason), panel_for(len(events))])
    out += [end] * int(fps * 2.5)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    imageio.mimwrite(path, out, fps=fps, macro_block_size=2, quality=7)
    return True


# ------------------------------------------------------------------ 故事板
def storyboard(path, keyframes, method, task_id, instruction, success, reason="", thumb=300, per_row=5):
    """关键帧横向拼图：开局 → 每个动作之后；每张下面写动作和结果"""
    if not keyframes:
        return False
    cells = []
    for k, (img, label, kind) in enumerate(keyframes):
        t = cv2.resize(img, (thumb, thumb), interpolation=cv2.INTER_AREA)
        cap = _text_panel(thumb, 92, [(f"{k}. {label}" if k else label, COLORS.get(kind, (255, 255, 255)),
                                       F_SMALL)])
        last = k == len(keyframes) - 1   # 最后一张用绿/红色粗边框表示结果，不遮挡画面
        bw = 6 if last else 3
        col = (COLORS["ok"] if success else COLORS["fail"]) if last else (60, 60, 60)
        border = np.empty((thumb + 92 + 2 * bw, thumb + 2 * bw, 3), np.uint8)
        border[:] = col
        border[bw:-bw, bw:-bw] = np.vstack([t, cap])
        if bw != 3:   # 保持每格尺寸一致
            border = cv2.resize(border, (thumb + 6, thumb + 92 + 6), interpolation=cv2.INTER_AREA)
        cells.append(border)
    rows = []
    for r in range(0, len(cells), per_row):
        row = cells[r:r + per_row]
        while len(row) < per_row and r > 0:
            row.append(np.full_like(cells[0], 24))
        rows.append(np.hstack(row))
    grid = np.vstack(rows) if len(rows) > 1 else rows[0]
    head = _header(grid.shape[1], method, task_id, instruction)
    foot = _text_panel(grid.shape[1], 34, [(("SUCCESS" if success else f"FAILED  ({reason})"),
                                            COLORS["ok"] if success else COLORS["fail"], F_HEAD)])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(np.vstack([head, grid, foot])).save(path)
    return True


# ------------------------------------------------------------------ 并排对比
def side_by_side(paths, out_path, fps=12):
    """把几个视频并排；短的视频用最后一帧补齐"""
    import imageio
    vids = [list(imageio.mimread(p, memtest=False)) for p in paths]
    n = max(len(v) for v in vids)
    h = max(v[0].shape[0] for v in vids)
    frames = []
    for i in range(n):
        row = []
        for v in vids:
            f = v[min(i, len(v) - 1)][..., :3]
            if f.shape[0] != h:
                f = np.vstack([f, np.zeros((h - f.shape[0], f.shape[1], 3), np.uint8)])
            row.append(f)
            row.append(np.full((h, 6, 3), 255, np.uint8))
        frames.append(np.hstack(row[:-1]))
    imageio.mimwrite(out_path, frames, fps=fps, macro_block_size=2, quality=7)
    return out_path


# ------------------------------------------------------------------ 命令行：并排对比视频
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="把同一个任务、同一个 seed 下不同条件的视频并排拼起来")
    ap.add_argument("run_dir", help="实验目录，比如 runs/stage1")
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conds", nargs="+", required=True, help="条件名，比如 plan_qwen im_qwen")
    a = ap.parse_args()
    paths = [os.path.join(a.run_dir, "videos", c, f"{a.task}_s{a.seed}.mp4") for c in a.conds]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit("找不到这些视频（跑实验时要加 --video）：\n  " + "\n  ".join(missing))
    out = os.path.join(a.run_dir, "compare", f"{a.task}_s{a.seed}__{'__vs__'.join(a.conds)}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print("已生成", side_by_side(paths, out))
