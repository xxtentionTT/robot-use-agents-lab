#!/usr/bin/env python3
"""scene_grid.py: first camera frame of each OpenRUA trial, as one labelled grid.

Usage:
    python3 scene_grid.py <runs_glob> <out.png> [--camera agentview] [--cols 2]

Example (E0, the initial scenes):
    python3 scene_grid.py 'runs/libero_pro/e0-*' e0_scenes.png

Each tile: the trial's first frame from videos/<camera>.mp4, captioned with
suite, task id, seed and the task sentence from result.json.
"""
import argparse, glob, json, textwrap
from pathlib import Path

import imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont

ORDER = ["object", "spatial", "goal", "10"]


def first_frame(trial, camera):
    vids = sorted(trial.glob(f"videos/*{camera}*.mp4"))
    if vids:
        for frame in iio.imiter(vids[0]):
            return Image.fromarray(frame).convert("RGB")
    pics = sorted(trial.glob(f"frames/**/*{camera}*.*"))
    pics = [p for p in pics if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    if pics:
        return Image.open(pics[0]).convert("RGB")
    return None


def sort_key(res):
    suite = res.get("task_suite", "")
    fam = next((i for i, f in enumerate(ORDER) if f"_{f}_" in suite + "_"), 9)
    return (fam, "task" in suite, res.get("task_id", 0), res.get("init_state_id", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--width", type=int, default=480)
    a = ap.parse_args()

    tiles = []
    for rj in glob.glob(str(Path(a.runs) / "trials" / "*" / "seed*" / "result.json")):
        trial = Path(rj).parent
        res = json.load(open(rj))
        img = first_frame(trial, a.camera)
        if img is None:
            print(f"no {a.camera} frame in {trial}")
            continue
        tiles.append((sort_key(res), res, img))
    if not tiles:
        raise SystemExit("no trials with frames found")
    tiles.sort(key=lambda t: t[0])

    W = a.width
    H = round(W * tiles[0][2].height / tiles[0][2].width)
    cap_h = 64
    rows = (len(tiles) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (a.cols * W + (a.cols + 1) * 8, rows * (H + cap_h) + (rows + 1) * 8), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        f1 = ImageFont.load_default(size=15)
        f2 = ImageFont.load_default(size=13)
    except TypeError:
        f1 = f2 = ImageFont.load_default()
    for k, (_, res, img) in enumerate(tiles):
        r, c = divmod(k, a.cols)
        x, y = 8 + c * (W + 8), 8 + r * (H + cap_h + 8)
        sheet.paste(img.resize((W, H)), (x, y))
        head = f"{res.get('task_suite')}  task {res.get('task_id')}  seed {res.get('init_state_id')}"
        draw.text((x, y + H + 4), head, fill="black", font=f1)
        for i, line in enumerate(textwrap.wrap(res.get("task_language", ""), 60)[:2]):
            draw.text((x, y + H + 24 + 17 * i), line, fill=(70, 70, 70), font=f2)
    sheet.save(a.out)
    print(f"wrote {a.out}: {len(tiles)} scenes")


if __name__ == "__main__":
    main()
