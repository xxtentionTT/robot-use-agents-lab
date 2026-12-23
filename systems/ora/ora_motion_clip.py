"""Cut a robot-motion-only clip out of an ORA replay video.

Usage: python3 -I ora_motion_clip.py CELL_DIR OUT.mp4 [--camera agentview] [--until SECONDS]
CELL_DIR is one folder of ora_e2_out/ (it holds replay/ and run/). The replay video runs on the
replay clock (wall time while the agent thinks, simulated time while the robot moves), so the
stretches where an action executes play at the robot's real speed; this script keeps only those.
--until drops actions that start after that replay time (seconds).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_replay_ora import ffmpeg_exe  # noqa: E402


def motion_windows(run):
    rows = [json.loads(l) for l in (run / "native/execution-capture/timeline.jsonl").open()]
    win = {}
    for r in rows:
        if r.get("action_id"):
            w = win.setdefault(r["action_id"], {"w0": r["captured_unix_s"], "s0": r["sim_time_s"]})
            w["w1"], w["s1"] = r["captured_unix_s"], r["sim_time_s"]
    win = sorted(win.values(), key=lambda w: w["w0"])
    origin = rows[0]["captured_unix_s"]
    out, shift = [], 0.0
    for w in win:  # same mapping as make_replay_ora.build_clock
        r0 = w["w0"] - origin + shift
        sd = w["s1"] - w["s0"]
        out.append((round(r0, 2), round(r0 + sd, 2)))
        shift += sd - (w["w1"] - w["w0"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("out")
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--until", type=float)
    a = ap.parse_args()
    cell = Path(a.cell)
    wins = [w for w in motion_windows(cell / "run") if a.until is None or w[0] <= a.until]
    expr = "+".join(f"between(t,{s:.2f},{e + 0.1:.2f})" for s, e in wins)
    src = cell / "replay" / "videos" / f"{a.camera}.mp4"
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-vf",
           f"select='{expr}',setpts=N/10/TB", "-r", "10", "-c:v", "libx264", "-crf", "20",
           "-pix_fmt", "yuv420p", a.out]
    subprocess.run(cmd, check=True)
    print(f"{a.out}: {len(wins)} actions, {sum(e - s for s, e in wins):.1f} s of robot motion")


if __name__ == "__main__":
    main()
