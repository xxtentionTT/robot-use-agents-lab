"""Build an interactive replay page for one ORA run (same page design as the OpenRUA replay).

Usage: python3 -I make_replay_ora.py RUN_DIR OUT_DIR [--title T]
RUN_DIR is outputs/ora-interactive/runs/<run_id>/; OUT_DIR gets index.html, videos/, img/.

ORA steps the simulator faster than real time, so the recorded wall clock squeezes each
motion into a fraction of a second. The page uses a replay clock instead: wall time while
the agent thinks (the simulator is paused), simulated time while the robot moves. Every
event time is mapped onto that clock; the videos are rendered on it at 10 fps.
"""
import argparse
import bisect
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from ora_parse import parse  # noqa: E402

KIND = {"vision_ground": "sense", "grasp_plan": "sense", "geometry_query": "sense", "observe": "sense",
        "move_pose": "move", "set_gripper": "grip", "compute": "code",
        "check_task": "check", "finish_episode": "check"}


def build_clock(run):
    """Return (frames, to_replay): frames carry their replay time; to_replay maps wall unix time."""
    rows = [json.loads(l) for l in (run / "native/execution-capture/timeline.jsonl").open()]
    windows = {}
    for r in rows:
        if r.get("action_id"):
            w = windows.setdefault(r["action_id"], {"w0": r["captured_unix_s"], "s0": r["sim_time_s"]})
            w["w1"], w["s1"] = r["captured_unix_s"], r["sim_time_s"]
    win = sorted(windows.values(), key=lambda w: w["w0"])
    origin = rows[0]["captured_unix_s"]

    def to_replay(u):
        shift = 0.0
        for w in win:
            wd, sd = w["w1"] - w["w0"], w["s1"] - w["s0"]
            if u >= w["w1"]:
                shift += sd - wd
            elif u > w["w0"]:
                frac = (u - w["w0"]) / wd if wd > 0 else 1.0
                return round(w["w0"] - origin + shift + frac * sd, 3)
        return round(u - origin + shift, 3)

    frames = []
    for r in rows:
        if r.get("action_id"):
            w = windows[r["action_id"]]
            t = to_replay(w["w0"]) + (r["sim_time_s"] - w["s0"])
        else:
            t = to_replay(r["captured_unix_s"])
        frames.append({"t": round(t, 3), "images": r["images"]})
    frames.sort(key=lambda f: f["t"])
    return frames, to_replay, origin, sum(w["s1"] - w["s0"] for w in win)


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # ships a static ffmpeg; ORA's own .venv has it
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found: install it or run with ORA's .venv/bin/python (has imageio-ffmpeg)")


def render_video(run, frames, cam, end_t, dst, fps=10, size=512):
    times = [f["t"] for f in frames]
    cache = {}
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size}x{size}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(end_t * fps) + 1
    for k in range(n):
        i = max(0, bisect.bisect_right(times, k / fps) - 1)
        path = frames[i]["images"][cam]["path"]
        if path not in cache:
            cache.clear()
            im = Image.open(run / "native/execution-capture" / path).convert("RGB")
            cache[path] = im.resize((size, size), Image.LANCZOS).tobytes()
        proc.stdin.write(cache[path])
    proc.stdin.close()
    if proc.wait():
        sys.exit(f"ffmpeg failed for {cam}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    tr = parse(run)
    res = tr["result"]
    frames, to_replay, origin, robot_s = build_clock(run)
    t0 = tr["t0_unix"]
    R = lambda rel: None if rel is None else to_replay(t0 + rel)  # noqa: E731

    (out / "videos").mkdir(parents=True, exist_ok=True)
    (out / "img").mkdir(exist_ok=True)
    imgs, turns = {}, []
    for i, c in enumerate(tr["calls"]):
        cmds, images = [], []
        for tc in c["tools"]:
            kind = KIND.get(tc["name"], "other")
            t1 = tc.get("t_receipt") or tc.get("t_result") or tc["t_call"]
            out_lines = []
            if tc.get("result"):
                out_lines.append("结果：" + str(tc["result"]))
            if tc.get("receipt"):
                r = tc["receipt"]
                out_lines.append(f"执行回执：{r['status']}{' · ' + r['failure'] if r.get('failure') else ''}")
                if r.get("summary"):
                    out_lines.append("  " + r["summary"])
                out_lines.append(f"  手爪位置 {r['pose']} m · 夹爪开度 {r['gripper']:.3f} · 底层控制步 {r['native_actions']}"
                                 f"（{r['native_actions'] * 0.05:.2f} 秒仿真时间）" if r.get("gripper") is not None else "")
            cmds.append({"t0": R(tc["t_call"]), "t1": R(t1),
                         "cmd": f"{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})",
                         "out": "\n".join(x for x in out_lines if x), "exit": 0 if tc.get("ok", True) else 1,
                         "kind": kind,
                         "failed": bool(tc.get("receipt") and tc["receipt"]["status"] not in ("reached", None))})
            for p in tc.get("images", []):
                src = run / p
                if src.is_file():
                    name = f"{tc['name']}-{len(imgs):02d}"
                    dst = out / "img" / (name + ".jpg")
                    Image.open(src).convert("RGB").save(dst, quality=85)
                    imgs[name] = "img/" + dst.name
                    images.append(name)
        end = max([x["t1"] for x in cmds if x["t1"] is not None] + [R(c.get("t_response", c["t_request"]))])
        turns.append({"i": i + 1, "think0": R(c["t_request"]), "call": R(c.get("t_response")), "end": end,
                      "reasoning": c.get("reasoning", ""),
                      "messages": [{"t": R(c.get("t_response")), "text": c["content"]}] if c.get("content") else [],
                      "code": "", "cmds": cmds, "images": images, "kinds": sorted({x["kind"] for x in cmds}),
                      "obs": c.get("obs_step")})

    allc = [x for t in turns for x in t["cmds"]]
    ms = []
    mv = [x for x in allc if x["kind"] == "move"]
    if mv:
        ms.append({"t": mv[0]["t0"], "label": "第一次移动手臂"})
    closes = [x for x in allc if x["kind"] == "grip" and '"close"' in x["cmd"]]
    if closes:
        ms.append({"t": closes[0]["t0"], "label": "闭合夹爪"})
    opens = [x for x in allc if x["kind"] == "grip" and '"open"' in x["cmd"] and closes and x["t0"] > closes[0]["t0"]]
    if opens:
        ms.append({"t": opens[0]["t0"], "label": "松开夹爪"})
    term = [x for x in allc if "environment_terminated" in x["out"]]
    if term:
        ms.append({"t": term[0]["t1"], "label": "评测器判定成功，回合自动结束"})
    fin = [x for x in allc if x["cmd"].startswith("finish_episode")]
    if fin:
        ms.append({"t": fin[0]["t0"], "label": "agent 报告完成"})

    end_t = max([frames[-1]["t"]] + [t["end"] or 0 for t in turns]) + 0.5
    videos = {}
    for cam, label in (("agentview", "agentview（场景相机）"), ("wrist", "wrist（手腕相机）")):
        dst = out / "videos" / f"{cam}.mp4"
        render_video(run, frames, cam, end_t, dst)
        videos[label] = "videos/" + dst.name

    ws = run / "sandbox/workspace"
    files = {}
    for f in ("contract/task.md", "contract/episode-prefix.md", "AGENTS.md"):
        if (ws / f).is_file():
            files[f] = (ws / f).read_text(errors="replace")[:30000]
    task_text = files.get("contract/task.md", "").strip()
    prompt = files.get("contract/episode-prefix.md", "").replace("{{TASK}}", task_text).strip() or task_text

    m = json.loads((run / "runtime-metrics.json").read_text())
    wl, lat = m.get("workload", {}), m.get("latency", {})
    task = files.get("contract/task.md", "").strip() or a.title
    plan = json.loads((run / "plan.json").read_text()) if (run / "plan.json").is_file() else {}
    suite, _, tnum = str(plan.get("task", "")).rpartition("-t")
    final = next((tc["args"].get("reason", "") for c in tr["calls"] for tc in c["tools"]
                  if tc["name"] == "finish_episode"), "")
    data = {
        "title": a.title or plan.get("task_instruction") or task, "task": task, "suite": suite or plan.get("task", ""),
        "task_id": int(tnum) if tnum.isdigit() else tnum, "seed": plan.get("seed"), "tier": plan.get("result_tier"),
        "agent": "ORA (Pi 核心)", "model": "deepseek-flash", "effort": "low",
        "success": res.get("official_success"), "termination": (res.get("environment_status") or {}).get("reason"),
        "turns_reported": res.get("model_calls"), "decisions": res.get("decisions"),
        "active_s": lat.get("episode_wall_s"), "sim_s": round(robot_s, 2),
        "tokens_in": wl.get("input_tokens"), "tokens_cached": wl.get("cached_input_tokens"),
        "tokens_out": wl.get("output_tokens"), "tokens_reason": wl.get("reasoning_output_tokens"),
        "final": final, "prompt": prompt, "duration": end_t, "videos": videos, "imgs": imgs,
        "timeline": end_t, "turns": turns, "milestones": sorted(ms, key=lambda x: x["t"]), "files": files,
    }
    page = (Path(__file__).with_name("replay_template_ora.html")).read_text()
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("__DATA__", blob).replace("__TITLE__", html.escape(data["title"]))
    (out / "index.html").write_text(page)
    print(f"wrote {out/'index.html'}: {len(turns)} model calls, {len(allc)} tool calls, {len(imgs)} images, "
          f"replay {end_t:.1f}s, robot {robot_s:.2f}s")


if __name__ == "__main__":
    main()
