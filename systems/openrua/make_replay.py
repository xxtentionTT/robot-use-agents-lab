#!/usr/bin/env python3
"""make_replay.py: turn one OpenRUA trial into an interactive replay page.

Usage:
    python3 make_replay.py <trial_dir> <out_dir> [--title TEXT] [--reencode]

<trial_dir> is a trial recorded with `openrua bench ... --record`, e.g.
runs/libero_pro/codex-milk-01/trials/libero_object_swap-7/seed0

<out_dir> receives index.html, videos/ and img/. Open index.html in a
browser (or serve the folder; GitHub Pages works).

Supported agents: codex (rollout.jsonl). The page is driven by one JSON
blob, so another agent only needs its own parse_*() function.
"""
import argparse, datetime, html, json, re, shutil, subprocess, sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\[[0-9;]*m")
NOISE = ("IP_LOCATOR",)  # Fast DDS warnings inside the sandbox; not the agent's doing
MAX_OUT = 6000


def ts(s):
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def clean(text):
    lines = [ANSI.sub("", l) for l in (text or "").splitlines()]
    lines = [l for l in lines if not any(n in l for n in NOISE)]
    out = "\n".join(lines).strip()
    if len(out) > MAX_OUT:
        out = out[:MAX_OUT] + f"\n… (另有 {len(out) - MAX_OUT} 个字符未显示)"
    return out


def kind_of(cmd):
    """Kind of a command, by what it runs (a compound command takes its strongest part)."""
    c = re.sub(r"^/bin/bash -lc ", "", cmd).strip("\"' ")
    motion = re.search(r"python3 \S*tools/action/(ik_move|fjt_send|base_goto)\.py|ros2 topic pub[^\n]*(delta_twist|Twist)|FollowJointTrajectory", c)
    grip = re.search(r"python3 \S*tools/action/gripper_cmd\.py|GripperCommand", c)
    if re.match(r"(sed -n|cat|head|tail|less|rg|grep|find|ls|nl|wc)\b", c) and not (motion or grip) and not re.search(r"cat\s*>|<<", c):
        return "read"
    if motion:
        return "move"
    if grip:
        return "grip"
    if re.search(r"cat\s*>|<<|python3 -c|python3 - ", c):
        return "code"
    if re.search(r"cam_snap|px2world|joint_states|tf2_echo|wrench|robot_description|view_image", c):
        return "sense"
    if re.search(r"ros2 (topic|action|service|node|interface|param)", c):
        return "read"
    return "other"


def parse_codex(trial):
    R = [json.loads(l) for l in open(trial / "rollout.jsonl")]
    turns, cur = [], None
    prompt = ""
    last_out_t = None

    def new_turn(t0):
        return {"t_think0": t0, "reasoning": 0, "messages": [], "calls": [],
                "cmds": [], "images": [], "t_call": None, "t_out": None}

    for d in R:
        t = ts(d["timestamp"])
        p = d.get("payload") or {}
        typ = d["type"]
        if typ == "response_item" and p.get("type") == "message" and p.get("role") == "user":
            txt = p["content"][0].get("text", "")
            if "Your task" in txt:
                prompt = txt
                last_out_t = t
            continue
        if not prompt:
            continue
        if cur is None:
            cur = new_turn(last_out_t)
        if typ == "response_item" and p.get("type") == "reasoning":
            cur["reasoning"] += 1
        elif typ == "response_item" and p.get("type") == "message" and p.get("role") == "assistant":
            cur["messages"].append({"t": t, "text": p["content"][0].get("text", "")})
        elif typ == "response_item" and p.get("type") == "custom_tool_call":
            cur["t_call"] = t
            src = p.get("input", "")
            cur["calls"].append(src)
            for m in re.finditer(r'view_image\(\{path:"([^"]+)"', src):
                cur["images"].append(Path(m.group(1)).name)
            for m in re.finditer(r'"(/workspace/[^"]+\.png)"', src):
                if "view_image" in src:
                    cur["images"].append(Path(m.group(1)).name)
        elif typ == "event_msg" and p.get("type") == "item_completed" and p["item"].get("type") == "CommandExecution":
            it = p["item"]
            cmd = it["command"]
            if isinstance(cmd, list):
                cmd = cmd[-1]
            du = it.get("duration") or {}
            dur = du.get("secs", 0) + du.get("nanos", 0) / 1e9
            cur["cmds"].append({"t1": t, "t0": t - dur, "cmd": cmd,
                                "out": clean(it.get("aggregated_output", "")),
                                "exit": int(it.get("exit_code", 0) or 0),
                                "kind": kind_of(cmd)})
        elif typ == "response_item" and p.get("type") == "custom_tool_call_output":
            cur["t_out"] = t
            last_out_t = t
            seen = []
            cur["images"] = [x for x in cur["images"] if not (x in seen or seen.append(x))]
            turns.append(cur)
            cur = None
    if cur and (cur["messages"] or cur["reasoning"]):
        cur["t_out"] = cur["messages"][-1]["t"] if cur["messages"] else cur["t_think0"]
        turns.append(cur)
    return prompt, turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial")
    ap.add_argument("out")
    ap.add_argument("--title", default="")
    ap.add_argument("--reencode", action="store_true",
                    help="shrink the videos with ffmpeg (H.264, CRF 28)")
    a = ap.parse_args()
    trial, out = Path(a.trial), Path(a.out)
    res = json.load(open(trial / "result.json"))
    meta = res.get("operator_meta", {})
    if meta.get("agent") != "codex":
        sys.exit(f"agent {meta.get('agent')!r} is not supported yet (codex only)")
    cams = res["video_export"]["cameras"]
    first_t = min(c["first_t"] for c in cams.values())
    duration = max(c["duration_s"] for c in cams.values())
    prompt, turns = parse_codex(trial)

    # times relative to the video clock (recording wall time)
    def rel(x):
        return None if x is None else round(x - first_t, 3)

    js_turns = []
    for i, tn in enumerate(turns):
        kinds = sorted({c["kind"] for c in tn["cmds"]})
        js_turns.append({
            "i": i + 1,
            "think0": rel(tn["t_think0"]), "call": rel(tn["t_call"]), "end": rel(tn["t_out"]),
            "reasoning": tn["reasoning"],
            "messages": [{"t": rel(m["t"]), "text": m["text"]} for m in tn["messages"]],
            "code": "\n\n".join(tn["calls"]),
            "cmds": [{"t0": rel(c["t0"]), "t1": rel(c["t1"]), "cmd": c["cmd"], "out": c["out"],
                      "exit": c["exit"], "kind": c["kind"]} for c in tn["cmds"]],
            "images": tn["images"],
            "kinds": kinds,
        })

    # milestones
    allc = [c for t in js_turns for c in t["cmds"]]
    ms = []
    mv = [c for c in allc if c["kind"] == "move"]
    if mv:
        ms.append({"t": mv[0]["t0"], "label": "第一次移动手臂"})
    grips = [c for c in allc if c["kind"] == "grip"]
    closed = [c for c in grips if "closed" in c["cmd"]]
    if closed:
        ms.append({"t": closed[0]["t0"], "label": "闭合夹爪"})
        opens = [c for c in grips if " open" in c["cmd"] and c["t0"] > closed[0]["t0"]]
        if opens:
            ms.append({"t": opens[0]["t0"], "label": "松开夹爪"})
    sa = res.get("success_at") or {}
    if sa.get("wall_unix"):
        ms.append({"t": rel(sa["wall_unix"]), "label": "裁判判定成功"})
    if js_turns:
        ms.append({"t": js_turns[-1]["end"], "label": "agent 宣布完成"})

    # assets
    (out / "videos").mkdir(parents=True, exist_ok=True)
    (out / "img").mkdir(exist_ok=True)
    videos = {}
    for name, c in cams.items():
        src = Path(c["file"])
        if not src.exists():
            src = trial / "videos" / src.name
        if not src.exists():
            print(f"warning: no video for camera {name} ({src.name}); the page will have no video for it")
            continue
        dst = out / "videos" / src.name
        if a.reencode and shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(dst)], check=True)
        else:
            shutil.copy2(src, dst)
        videos[name] = "videos/" + src.name
    used = {im for t in js_turns for im in t["images"]}
    ws = trial / "workspace"
    try:
        from PIL import Image
    except ImportError:
        Image = None
    imgs = {}
    for name in sorted(used):
        src = ws / name
        if not src.exists():
            continue
        if Image:
            dst = out / "img" / (src.stem + ".jpg")
            Image.open(src).convert("RGB").save(dst, quality=85)
        else:
            dst = out / "img" / src.name
            shutil.copy2(src, dst)
        imgs[name] = "img/" + dst.name

    # what the workspace held at the end
    tools = sorted(str(p.relative_to(ws)) for p in ws.rglob("*")
                   if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".sh") and "__pycache__" not in p.parts)
    files = {}
    for f in tools:
        txt = (ws / f).read_text(errors="replace")
        files[f] = txt[:20000]

    usage = meta.get("usage", {})
    data = {
        "title": a.title or f"{res.get('task_language', '')}",
        "task": res.get("task_language", ""),
        "suite": res.get("task_suite"), "task_id": res.get("task_id"), "seed": res.get("init_state_id"),
        "agent": meta.get("agent"), "model": meta.get("model"), "effort": (meta.get("options") or {}).get("effort"),
        "agent_version": res.get("agent_version"),
        "success": res.get("success"), "termination": res.get("termination"),
        "turns_reported": meta.get("num_turns"), "active_s": meta.get("active_seconds"),
        "wall_s": res.get("wall_seconds"), "steps": res.get("steps_total"),
        "sim_s": round((sa.get("sim_time_s") or 0) / max(sa.get("step") or 1, 1) * (res.get("steps_total") or 0), 1),
        "tokens_in": usage.get("input_tokens"), "tokens_cached": usage.get("cached_input_tokens"),
        "tokens_out": usage.get("output_tokens"), "tokens_reason": usage.get("reasoning_output_tokens"),
        "final": res.get("agent_final_message", ""),
        "prompt": prompt, "duration": duration, "videos": videos, "imgs": imgs,
        "timeline": max([duration] + [t["end"] or 0 for t in js_turns]),
        "turns": js_turns, "milestones": sorted(ms, key=lambda m: m["t"]), "files": files,
    }
    page = (Path(__file__).with_name("replay_template.html")).read_text()
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("__DATA__", blob).replace("__TITLE__", html.escape(data["title"]))
    (out / "index.html").write_text(page)
    n_cmd = sum(len(t["cmds"]) for t in js_turns)
    print(f"wrote {out/'index.html'}: {len(js_turns)} turns, {n_cmd} commands, "
          f"{len(imgs)} images, videos: {', '.join(videos)}")


if __name__ == "__main__":
    main()
