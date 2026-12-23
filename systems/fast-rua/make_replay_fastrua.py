"""Build the replay page for one Fast-RUA episode (same page design as the ORA / OpenRUA replays).

Usage: python3 -I make_replay_fastrua.py RECORD_DIR OUT_DIR [--frames VIDEO_DIR] [--diag TEXT]

RECORD_DIR  one episode record of the harness (runs/<RUN>/<task>_s<seed>-<time>/): result.json,
            transcript.json, events.jsonl, pictures/, frames/.
VIDEO_DIR   the per-step camera frames that record_video.patch saved for this episode
            (runs/<RUN>/video/<task>_s<seed>-<time>/{agentview,wrist}/NNNN.jpg). Without it the video
            only changes once per turn (the harness's own frame after each cell that moved the robot).
OUT_DIR     gets index.html, videos/{agentview,wrist}.mp4 and img/. Open index.html in a browser.

Replay clock: while the model writes a turn the simulator is paused, so that stretch runs on the wall
clock (the model's measured request time) with a still picture. While a cell runs, each robot motion
lasts its simulated time (20 Hz control steps, 0.05 s each), which is how fast the robot really moves;
the other robot calls (measure, find, look, ...) last their measured wall time.
Needs Pillow and ffmpeg (system ffmpeg, or imageio-ffmpeg in the Python that runs this).
"""
import argparse
import bisect
import html
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from PIL import Image

STEP_S = 0.05
MOTION = {"goto", "arc", "home", "carry", "gripper", "wait"}
SENSE = {"measure", "find", "to_world", "to_pixel", "state", "task"}
RESULT_EVENTS = {"goto", "arc", "home", "carry", "gripper", "wait"}


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found: sudo apt install -y ffmpeg")


def text_of(content):
    if isinstance(content, list):
        return " ".join(x.get("text", "") for x in content if isinstance(x, dict))
    return str(content or "")


def read_turns(rec):
    """Turns from transcript.json: code, robot reply, the pictures look() returned, step at the end."""
    tr = json.loads((rec / "transcript.json").read_text())
    system = text_of(tr[0]["content"]) if tr and tr[0].get("role") == "system" else ""
    card = "\n".join(x.get("text", "") for x in tr[1]["content"]
                     if isinstance(x, dict) and x.get("type") == "text" and not x.get("text", "").startswith("[picture"))
    turns, pics, t = [], {}, 0
    for m in tr[1:]:
        role = m.get("role")
        if role == "assistant":
            t += 1
            code = ""
            for c in m.get("tool_calls") or []:
                try:
                    code = json.loads(c["function"]["arguments"]).get("code", "")
                except (ValueError, KeyError, AttributeError):
                    code = str(c.get("function", {}).get("arguments", ""))
            turns.append({"i": t, "code": code, "reply": "", "step1": None})
        elif role == "tool" and turns:
            txt = text_of(m.get("content"))
            turns[-1]["reply"] = txt
            st = re.findall(r"— step (\d+) of", txt)
            turns[-1]["step1"] = int(st[-1]) if st else None
        for n, label in re.findall(r"\[picture (\d+): ([^\]]+)\]", text_of(m.get("content"))):
            pics.setdefault(t, []).append((int(n), label))
    return system, card.strip(), turns, pics


def read_calls(rec):
    """Robot calls of each turn in order, from events.jsonl: name, args, wall seconds, physics seconds,
    and the printed result of motions (goto, gripper, ...)."""
    calls, think, tokens = {}, {}, {}
    turn, pending = 0, {}
    for line in (rec / "events.jsonl").open():
        e = json.loads(line)
        k = e.get("kind")
        if k == "reply":
            turn = e["turn"]
            think[turn] = e.get("seconds") or 0.0
            tokens[turn] = (e.get("usage") or {}).get("completion")
        elif k in RESULT_EVENTS and not e.get("dry_run"):
            pending.setdefault(k, []).append(e.get("result") if isinstance(e.get("result"), dict) else {})
        elif k == "robot_call_timing" and turn:
            name = e.get("name", "")
            dry = "dry_run=True" in str(e.get("args", ""))
            res = pending[name].pop(0) if (pending.get(name) and not dry) else {}
            calls.setdefault(turn, []).append({"name": name, "args": e.get("args", ""), "s": e.get("s") or 0.0,
                                               "physics_s": e.get("physics_s") or 0.0, "result": res})
    return calls, think, tokens


def split_steps(motions, total):
    """Steps of each motion call: from its printed result when it says, else shared by physics time."""
    known = [c["result"].get("steps") if isinstance(c["result"].get("steps"), int) else None for c in motions]
    rest = total - sum(k for k in known if k)
    free = [i for i, k in enumerate(known) if k is None]
    weight = sum(motions[i]["physics_s"] for i in free)
    out = [k or 0 for k in known]
    if free and rest > 0:
        shares = [(motions[i]["physics_s"] / weight if weight else 1 / len(free)) * rest for i in free]
        base = [int(x) for x in shares]
        left = rest - sum(base)
        for j in sorted(range(len(free)), key=lambda j: base[j] - shares[j])[:left]:
            base[j] += 1
        for i, b in zip(free, base):
            out[i] = b
    return out


def kind_of(c):
    if c["name"] == "look":
        return "look"
    if c["name"] == "gripper":
        return "grip"
    if c["name"] in MOTION:
        return "move" if c.get("steps") else "other"
    return "sense" if c["name"] in SENSE else "other"


def render_video(seq, end_t, dst, fps=20, size=320):
    """seq: sorted [(replay time, image path)]; the picture at time t is the last one at or before t."""
    times = [t for t, _ in seq]
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size}x{size}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last, buf = None, None
    for k in range(int(end_t * fps) + 1):
        i = max(0, bisect.bisect_right(times, k / fps) - 1)
        if seq[i][1] != last:
            last = seq[i][1]
            buf = Image.open(last).convert("RGB").resize((size, size), Image.LANCZOS).tobytes()
        proc.stdin.write(buf)
    proc.stdin.close()
    if proc.wait():
        sys.exit(f"ffmpeg failed for {dst}")


def model_name(rec):
    """The run's MODEL.txt (written by run_f3b.sh) says which checkpoint was served; older runs were all 27B-RL."""
    f = rec.resolve().parent / "MODEL.txt"
    m = re.findall(r"^model=(\w+)", f.read_text(), re.M) if f.is_file() else []
    return {"sft": "Fast-RUA-27B-SFT", "base": "Qwen3.8-27B 原版（不思考）"}.get(m[-1] if m else "", "Fast-RUA-27B-RL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("out")
    ap.add_argument("--frames", default="")
    ap.add_argument("--diag", default="")
    a = ap.parse_args()
    rec, out = Path(a.record), Path(a.out)
    res = json.loads((rec / "result.json").read_text())
    system, card, turns, pics = read_turns(rec)
    calls, think, tokens = read_calls(rec)
    frames_dir = Path(a.frames) if a.frames else None
    if frames_dir and not (frames_dir / "agentview").is_dir():
        frames_dir = None

    # ---- the replay clock ----
    cur, step, step_t, cmds_all = 0.6, 0, {0: 0.0}, []
    for t in turns:
        t["think0"] = round(cur, 3)
        t["sec"] = round(think.get(t["i"], 0.0), 2)
        t["out_tok"] = tokens.get(t["i"])
        cur += t["sec"]
        t["call"] = round(cur, 3)
        t["step0"] = step
        t1 = t["step1"] if t["step1"] is not None else step
        cl = calls.get(t["i"], [])
        motions = [c for c in cl if c["name"] in MOTION and c["physics_s"] > 0]
        for c, n in zip(motions, split_steps(motions, t1 - step)):
            c["steps"] = n
        cmds = []
        for c in cl:
            n = c.get("steps", 0)
            t0 = cur
            if n:
                for j in range(1, n + 1):
                    step_t[step + j] = round(t0 + j * STEP_S, 3)
                step += n
                cur += n * STEP_S
            else:
                cur += max(c["s"], 0.04)
            args = c["args"] if len(c["args"]) < 160 else c["args"][:157] + "..."
            k = kind_of(c)
            cmds.append({"t0": round(t0, 3), "t1": round(cur, 3), "kind": k, "steps": n,
                         "cmd": f"robot.{c['name']}({args})", "short": f"{c['name']}({args[:38]}{'…' if len(args) > 38 else ''})",
                         "failed": bool(c["result"].get("blocked") or c["result"].get("stalled")
                                        or c["result"].get("reached") is False)})
        if step < t1:  # steps the calls did not account for
            for j in range(step + 1, t1 + 1):
                step_t[j] = round(cur, 3)
            step = t1
        t.update({"step1": t1, "end": round(cur, 3), "cmds": cmds, "kinds": sorted({x["kind"] for x in cmds}),
                  "blocked": t["reply"].count("BLOCKED"),
                  "reply_open": bool(re.search(r"BLOCKED|slipped|NOT FOUND|nothing found|EpisodeOver", t["reply"]))})
        cmds_all += cmds
        cur += 0.25
    end_t = round(cur + 0.5, 3)
    duration = end_t + 1.0

    # ---- videos ----
    (out / "videos").mkdir(parents=True, exist_ok=True)
    (out / "img").mkdir(exist_ok=True)
    videos, coarse = {}, frames_dir is None
    for cam, label in (("agentview", "agentview（正面相机）"), ("wrist", "wrist（手腕相机）")):
        seq = []
        if frames_dir:
            for f in sorted((frames_dir / cam).glob("*.jpg")):
                s = int(f.stem)
                if s in step_t:
                    seq.append((step_t[s], f))
        else:
            start = sorted((rec / "pictures").glob(f"*_start_{cam}.jpg"))
            if start:
                seq.append((0.0, start[0]))
            for f in sorted((rec / "frames").glob(f"cell*_{cam}.jpg")):
                n = int(re.findall(r"cell(\d+)_", f.name)[0])
                tt = next((x for x in turns if x["i"] == n), None)
                if tt:
                    seq.append((tt["end"], f))
        seq.sort(key=lambda x: x[0])
        if not seq:
            continue
        if seq[0][0] > 0:
            seq.insert(0, (0.0, seq[0][1]))
        dst = out / "videos" / f"{cam}.mp4"
        render_video(seq, duration, dst)
        videos[label] = "videos/" + dst.name

    # ---- pictures the model saw ----
    imgs = {}
    for tn, lst in pics.items():
        for n, label in lst:
            src = sorted((rec / "pictures").glob(f"{n:03d}_*.jpg"))
            if not src:
                continue
            im = Image.open(src[0]).convert("RGB")
            if im.width > 720:
                im = im.resize((720, round(im.height * 720 / im.width)), Image.LANCZOS)
            name = f"p{n:03d}"
            im.save(out / "img" / f"{name}.jpg", quality=82)
            imgs[name] = {"src": f"img/{name}.jpg", "label": f"图 {n}：{label}"}
            if tn > 0:
                next(x for x in turns if x["i"] == tn).setdefault("images", []).append(name)
    for t in turns:
        t.setdefault("images", [])

    # ---- milestones ----
    ms = []
    mv = [c for c in cmds_all if c["kind"] == "move"]
    if mv:
        ms.append({"t": mv[0]["t0"], "label": "第一次移动手臂"})
    close = [c for c in cmds_all if c["kind"] == "grip" and "close" in c["cmd"]]
    if close:
        ms.append({"t": close[0]["t0"], "label": "闭合夹爪"})
        op = [c for c in cmds_all if c["kind"] == "grip" and "open" in c["cmd"] and c["t0"] > close[0]["t0"]]
        if op:
            ms.append({"t": op[0]["t0"], "label": "松开夹爪"})
    if res.get("success"):
        ms.append({"t": step_t.get(res["step"], end_t), "label": f"环境判定成功（第 {res['step']} 步）"})
    elif res.get("step", 0) >= res.get("step_limit", 1):
        ms.append({"t": step_t.get(res["step"], end_t), "label": "步数用完"})

    if res.get("success"):
        end_text = f"LIBERO 判定成功：第 {res['step']} 步时任务谓词成立，回合自动结束"
    elif res.get("step", 0) >= res.get("step_limit", 1):
        end_text = f"步数用完（{res['step']} / {res['step_limit']}），任务没有完成"
    else:
        end_text = f"回合结束：{res.get('end')}"
    note = ("时间轴是“回放时钟”：模型写代码时按真实耗时走（仿真暂停，画面静止，灰色）；代码执行时，机器人每段运动按仿真时间走"
            "（20 Hz，每步 0.05 秒，也就是机器人真实的运动速度），measure / find / look 等调用按实测耗时走（彩色）。"
            "红色是被挡住或没到位的运动。点击时间轴或右侧任意一轮即可跳转。")
    if coarse:
        note += "这一回合没有逐步录像，画面只在每轮执行完后更新一次（harness 自带的单帧）。"
    secs = [t["sec"] for t in turns]
    outs = [t["out_tok"] or 0 for t in turns]
    data = {
        "task": res["task"], "instruction": res["instruction"], "seed": res["seed"], "init_state": res.get("init_state"),
        "model": model_name(rec) + "（FP8 + DFlash2，单张 4090）", "success": res.get("success"),
        "step": res.get("step"), "limit": res.get("step_limit"), "wall_s": res.get("seconds"), "open_s": res.get("open_s"),
        "turn_s_median": round(statistics.median(secs), 2) if secs else None,
        "tokens_out": sum(outs), "tokens_out_mean": round(sum(outs) / len(outs)) if outs else 0,
        "end_text": end_text, "final": end_text, "diag": a.diag, "clock_note": note, "card": card,
        "files": {"系统提示词": system, "任务卡片": card}, "videos": videos, "imgs": imgs,
        "duration": duration, "end_t": end_t, "turns": turns, "milestones": sorted(ms, key=lambda x: x["t"]),
    }
    page = (Path(__file__).with_name("replay_template_fastrua.html")).read_text()
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("__DATA__", blob).replace("__TITLE__", html.escape(res["instruction"]))
    (out / "index.html").write_text(page)
    print(f"replay: {out/'index.html'}  {len(turns)} turns, {len(cmds_all)} robot calls, {len(imgs)} pictures, "
          f"{duration:.1f} s on the replay clock, {'per-step video' if not coarse else 'one frame per turn'}")


if __name__ == "__main__":
    main()
