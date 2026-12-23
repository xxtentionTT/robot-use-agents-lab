import json, sys, os
import numpy as np
import av
from PIL import Image, ImageDraw, ImageFont

name, tid = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for l in open(f"runs/probe/{name}.jsonl")]
rows = [r for r in rows if r["task_id"] == tid and r["init_id"] == 0]
rows.sort(key=lambda r: (r["swapped"], r["target"]))

COLORS = {"correct": (40, 180, 70), "original": (220, 50, 50), "other": (240, 150, 30), "none": (130, 130, 130)}
CELL, BAR, BORDER = 256, 44, 6
font = ImageFont.load_default(size=15) if hasattr(ImageFont, "load_default") else None


def read_frames(path):
    with av.open(path) as c:
        return [Image.fromarray(f.to_ndarray(format="rgb24")).resize((CELL, CELL)) for f in c.decode(video=0)]


clips = [read_frames(f"runs/probe/videos/{name}_t{tid}_{r['target']}.mp4") for r in rows]
n = max(len(c) for c in clips)
cols = 3
rows_n = (len(clips) + cols - 1) // cols
W, H = cols * (CELL + 2 * BORDER), rows_n * (CELL + 2 * BORDER + BAR)

out_path = f"runs/probe/grid_{name}_t{tid}.mp4"
container = av.open(out_path, mode="w")
stream = container.add_stream("libx264", rate=20)
stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
for t in range(n):
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, (r, clip) in enumerate(zip(rows, clips)):
        x, y = (i % cols) * (CELL + 2 * BORDER), (i // cols) * (CELL + 2 * BORDER + BAR)
        finished = t >= len(clip) - 1
        color = COLORS[r["outcome"]] if finished else (200, 200, 200)
        d.rectangle([x, y, x + CELL + 2 * BORDER - 1, y + CELL + 2 * BORDER + BAR - 1], fill=color)
        canvas.paste(clip[min(t, len(clip) - 1)], (x + BORDER, y + BORDER))
        tag = "original" if not r["swapped"] else "swapped"
        got = ", ".join(r["placed"]) or "nothing"
        d.text((x + 8, y + CELL + BORDER + 4), f"say: {r['target'].replace('_', ' ')}  ({tag})",
               fill=(255, 255, 255), font=font)
        d.text((x + 8, y + CELL + BORDER + 22), f"got: {got.replace('_', ' ')}" if finished else "running...",
               fill=(255, 255, 255), font=font)
    frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
    for p in stream.encode(frame):
        container.mux(p)
for p in stream.encode():
    container.mux(p)
container.close()
print("已保存", out_path, f"({n} 帧)")
