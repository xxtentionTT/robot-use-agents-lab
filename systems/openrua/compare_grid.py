#!/usr/bin/env python3
"""compare_grid.py: side-by-side comparison video of robot episodes from different systems.

Each tile is one episode, played on the robot's own clock (time the agent spent
thinking, while the simulation was paused, is cut out), with a caption and a
green (success) or red (failure) frame.

Usage:
    python3 compare_grid.py OUT.mp4 --tile SRC::TITLE::SUBTITLE::OK [--tile ...]
                            [--cols 2] [--height 360] [--fps 20] [--camera agentview]

SRC is either
  - an mp4 file (played at its own frame rate), or
  - an OpenRUA trial directory recorded with --record (frames/ is used: one frame
    per simulation step, played at --sim-dt seconds per step, default 0.05).
OK is 1 (success) or 0 (failure). An optional fifth field "hflip" mirrors that
clip left-right (the stage-3 LeRobot LIBERO videos are saved mirrored).

Example:
    python3 compare_grid.py e4_milk.mp4 \
      --tile ~/stage3/.../smolvla_self_t7_milk.mp4::SmolVLA::阶段 3 VLA::1 \
      --tile runs/libero_pro/codex-milk-01/trials/libero_object_swap-7/seed0::OpenRUA + Codex::看图自己找::1
"""
import argparse, json, shutil, subprocess
from pathlib import Path

import imageio.v2 as iio2
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def find_font(size):
    """A font that can draw Chinese, if the system has one."""
    for pattern in ("Noto Sans CJK SC", "Noto Sans CJK", "WenQuanYi", "Droid Sans Fallback", "DejaVu Sans"):
        path = None
        if shutil.which("fc-match"):
            out = subprocess.run(["fc-match", "-f", "%{file}", pattern], capture_output=True, text=True).stdout.strip()
            path = out or None
        if path and Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def load_clip(src, camera, sim_dt):
    """Return (list of RGB arrays, seconds per frame)."""
    p = Path(src).expanduser()
    if p.is_dir():
        idx = p / "frames" / "index.jsonl"
        if not idx.exists():
            raise SystemExit(f"{p} has no frames/index.jsonl (was it recorded with --record?)")
        frames = []
        for line in open(idx):
            rec = json.loads(line)
            names = [f for f in rec["files"] if camera in f]
            if names:
                frames.append(np.asarray(Image.open(p / "frames" / names[0]).convert("RGB")))
        if not frames:
            raise SystemExit(f"no '{camera}' frames in {p}")
        return frames, sim_dt
    meta = iio.immeta(p)
    fps = float(meta.get("fps") or 20)
    frames = [np.asarray(f)[..., :3] for f in iio.imiter(p)]
    return frames, 1.0 / fps


def fit(img, w, h):
    """Letterbox an RGB array into w x h."""
    im = Image.fromarray(img)
    s = min(w / im.width, h / im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
    canvas = Image.new("RGB", (w, h), (17, 17, 17))
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tile", action="append", required=True)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--sim-dt", type=float, default=0.05)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the last frame of the longest clip")
    a = ap.parse_args()

    tiles = []
    for spec in a.tile:
        parts = spec.split("::")
        if len(parts) not in (4, 5):
            raise SystemExit(f"--tile needs SRC::TITLE::SUBTITLE::OK[::hflip], got {spec!r}")
        src, title, sub, ok = parts[:4]
        frames, spf = load_clip(src, a.camera, a.sim_dt)
        if len(parts) == 5 and parts[4].strip() == "hflip":
            frames = [f[:, ::-1] for f in frames]  # mirror left-right (a clip saved mirrored)
        tiles.append(dict(frames=frames, spf=spf, title=title, sub=sub, ok=ok.strip() == "1",
                          dur=len(frames) * spf))
        print(f"{title}: {len(frames)} frames, {len(frames) * spf:.1f} s on the robot's clock")

    H = a.height
    W = round(H * 4 / 3)
    cap = round(H * 0.2)
    border = 6
    rows = (len(tiles) + a.cols - 1) // a.cols
    TW, TH = W + 2 * border, H + cap + 2 * border
    total = max(t["dur"] for t in tiles) + a.hold
    n_out = int(total * a.fps)
    f_title, f_sub, f_clock = find_font(round(H * 0.07)), find_font(round(H * 0.05)), find_font(round(H * 0.06))

    writer = iio2.get_writer(a.out, fps=a.fps, codec="libx264", quality=None, pixelformat="yuv420p",
                             ffmpeg_params=["-crf", "23", "-preset", "veryfast"], macro_block_size=2)
    for k in range(n_out):
        t = k / a.fps
        sheet = Image.new("RGB", (a.cols * TW, rows * TH), "white")
        draw = ImageDraw.Draw(sheet)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, a.cols)
            x0, y0 = c * TW, r * TH
            j = min(int(t / tile["spf"]), len(tile["frames"]) - 1)
            done = t >= tile["dur"]
            color = (31, 138, 76) if tile["ok"] else (194, 59, 50)
            draw.rectangle([x0, y0, x0 + TW - 1, y0 + TH - 1], fill=color if done else (210, 208, 200))
            sheet.paste(fit(tile["frames"][j], W, H), (x0 + border, y0 + border))
            clock = f"{min(t, tile['dur']):4.1f} s"
            draw.text((x0 + border + 8, y0 + border + 6), clock, fill="white", font=f_clock,
                      stroke_width=2, stroke_fill="black")
            if done:
                mark = "成功" if tile["ok"] else "失败"
                draw.text((x0 + W - 70, y0 + border + 6), mark, fill="white", font=f_clock,
                          stroke_width=2, stroke_fill=color)
            draw.rectangle([x0 + border, y0 + border + H, x0 + border + W - 1, y0 + TH - border - 1], fill="white")
            draw.text((x0 + border + 8, y0 + border + H + 4), tile["title"], fill="black", font=f_title)
            draw.text((x0 + border + 8, y0 + border + H + 4 + round(H * 0.085)), tile["sub"], fill=(80, 80, 80), font=f_sub)
        writer.append_data(np.asarray(sheet))
    writer.close()
    print(f"wrote {a.out}: {n_out} frames, {total:.1f} s")


if __name__ == "__main__":
    main()
