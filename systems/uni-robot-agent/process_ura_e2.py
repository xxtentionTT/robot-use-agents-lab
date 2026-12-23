"""在 Ubuntu 主机上整理 uni-robot-agent 的 E2 批量结果，只把分析需要的小文件打包。

用法（在 ~/agent_ws/stage5/ura 下）:
    <python> tools/process_ura_e2.py deepseek        # 或 codex
<python> 需要 numpy + Pillow + imageio-ffmpeg（或系统 ffmpeg），例如 ORA 的 .venv/bin/python。

输出 ura_e2_<tag>_out/：
  summary.csv            每格一行：成功、用时、第一次 move、步数、move/抓取/三角测量统计、结束原因
  calls/<格子>.csv       每次工具调用一行（时间、目标位姿、步数、停止原因、夹爪开度……）
  steps/<格子>.csv       每个仿真步一行（末端位置、夹爪开度），来自仿真服务的环境快照
  videos/<格子>.mp4      只放机械臂运动的回放（场景相机 + 手腕相机，思考空档跳过并标注秒数）
  frames/<格子>_start.png / _end.png
  runs_slim/<run_id>/    运行目录里的 json / jsonl / md 文本（长 base64 图像串替换成占位，疑似 API key 打码）
  logs/                  批量脚本的日志
  key_scan.txt           每个文件里疑似 key 的命中数（打码前）
"""
import csv, json, os, re, shutil, subprocess, sys, pathlib, tempfile

TAG = sys.argv[1] if len(sys.argv) > 1 else "deepseek"
BASE = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path.cwd()
OUT = BASE / f"ura_e2_{TAG}_out"
RUNS, ENVR, LOGS = BASE / f"runs/e2_{TAG}", BASE / f"env_runs/e2_{TAG}", BASE / f"logs/e2_{TAG}"
KEY = re.compile(r"sk-[A-Za-z0-9_\-]{16,}")
B64 = re.compile(r"^(data:[^;]+;base64,)?[A-Za-z0-9+/=\s]{2000,}$")

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("需要 ffmpeg：sudo apt install ffmpeg，或用装了 imageio-ffmpeg 的 Python 运行")


def font(size):
    try:
        f = subprocess.run(["fc-match", "-f", "%{file}", "Noto Sans CJK SC:style=Regular"],
                           capture_output=True, text=True).stdout.strip()
        if f and "CJK" in f:
            return ImageFont.truetype(f, size), True
    except Exception:
        pass
    return ImageFont.load_default(), False


F, CJK = font(22)
FS, _ = font(18)
T = (lambda zh, en: zh) if CJK else (lambda zh, en: en)


def slim(obj):
    """去掉长 base64 串（图像），给疑似 key 打码。"""
    if isinstance(obj, dict):
        return {k: slim(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [slim(v) for v in obj]
    if isinstance(obj, str):
        if len(obj) >= 2000 and B64.match(obj[:5000]):
            return f"<omitted {len(obj)} chars of base64>"
        return KEY.sub("sk-REDACTED", obj)
    return obj


def slim_copy(src_dir, dst_dir, scan):
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.suffix not in (".json", ".jsonl", ".md", ".txt", ".toml", ".yaml"):
            continue
        rel = p.relative_to(src_dir)
        if rel.parts[0] in ("images", "monitor_media", "artifacts"):
            continue
        text = p.read_text(errors="replace")
        hits = len(KEY.findall(text))
        if hits:
            scan.append(f"{p}: {hits}")
        q = dst_dir / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".jsonl":
            lines = []
            for line in text.splitlines():
                try:
                    lines.append(json.dumps(slim(json.loads(line)), ensure_ascii=False))
                except Exception:
                    lines.append(KEY.sub("sk-REDACTED", line[:20000]))
            q.write_text("\n".join(lines) + "\n")
        elif p.suffix == ".json":
            try:
                q.write_text(json.dumps(slim(json.loads(text)), ensure_ascii=False, indent=1))
            except Exception:
                q.write_text(KEY.sub("sk-REDACTED", text))
        else:
            q.write_text(KEY.sub("sk-REDACTED", text))


def parse(rdir):
    rows = [json.loads(l) for l in open(rdir / "trajectory.jsonl")]
    t0 = rows[0]["timestamp"]
    calls = {r["call_id"]: r for r in rows if r["type"] == "ToolCall"}
    res = {r["call_id"]: r for r in rows if r["type"] == "ToolResult"}
    recs = []
    for k, c in calls.items():
        r = res.get(k)
        o = (r or {}).get("output") or {}
        a = c.get("arguments") or {}
        d = dict(t_call=round(c["timestamp"] - t0, 2), t_res=round(r["timestamp"] - t0, 2) if r else "",
                 tool=c["tool_name"], stop="", steps="", reached="", remaining="", max_steps="", target="",
                 grip_after="", pos_err="", locate_valid="", reproj_px="", point_xyz="", detail="")
        if c["tool_name"] in ("move", "grasp", "release", "hold"):
            fb = o.get("feedback", {})
            arm = fb.get("arms", {}).get("arm", {})
            tg = (a.get("targets") or [{}])[0].get("pose")
            d.update(stop=fb.get("stop_reason") or "", steps=fb.get("executed_native_steps") or "",
                     reached=fb.get("pose_reached") if fb.get("pose_reached") is not None else "",
                     remaining=o.get("remaining_steps") if o.get("remaining_steps") is not None else "",
                     max_steps=a.get("max_steps") or a.get("steps") or "",
                     target=" ".join(f"{x:.3f}" for x in tg[:3]) if tg else "",
                     grip_after=arm.get("actual_gripper") if arm.get("actual_gripper") is not None else "",
                     pos_err=arm.get("position_error_m") if arm.get("position_error_m") is not None else "")
        elif c["tool_name"] == "locate":
            g = o.get("geometry", {})
            d.update(locate_valid=g.get("valid"), reproj_px=" / ".join(f"{x:.2f}" for x in g.get("reprojection_errors_px") or []),
                     point_xyz=" ".join(f"{x:.3f}" for x in g.get("point_xyz") or []),
                     detail=" | ".join(f"{ob.get('camera')}:{ob.get('pixel')}" for ob in a.get("observations", [])))
        elif c["tool_name"] == "read_skill":
            d.update(detail=a.get("path", ""))
        recs.append(d)
    recs.sort(key=lambda d: d["t_call"])
    shell = [round(r["timestamp"] - t0, 2) for r in rows if r["type"] == "AgentActivity"
             and r.get("tool_names") == ["command_execution"] and r.get("kind") != "tool_started"]
    return recs, shell, t0


def snapshots(env_dir):
    out = []
    for f in (env_dir / "artifacts/artifacts").glob("*"):
        if f.suffix == ".json":
            continue
        try:
            j = json.loads(f.read_text())
        except Exception:
            continue
        if j.get("artifact_type") == "environment_snapshot":
            out.append(j)
    out.sort(key=lambda j: (j["state"]["native_steps"], j["captured_at"]))
    return out


def video(snaps, recs, t0, img_dir, path, title, budget):
    arm = [r for r in recs if r["tool"] in ("move", "grasp", "release", "hold") and r["t_res"] != ""]

    def label(tw):
        cur = [r for r in arm if r["t_call"] <= tw + 0.05 and r["t_res"] + 0.6 >= tw]
        if not cur:
            return ""
        r = cur[-1]
        if r["tool"] == "move":
            return f"move -> ({r['target']})  max_steps {r['max_steps']}"
        return f"{r['tool']}()"

    def img(sha):
        return Image.open(img_dir / f"{sha}.png").convert("RGB").resize((512, 512), Image.NEAREST)

    frames, prev = [], None
    last_img = {"agentview": None, "robot0_eye_in_hand": None}  # 某些快照只含一个相机：沿用该相机上一张图
    for j in snaps:
        tw = j["captured_at"] - t0
        n = j["state"]["native_steps"]
        for cam in last_img:
            sha = (((j.get("cameras") or {}).get(cam) or {}).get("rgb") or {}).get("sha256")
            if sha and (img_dir / f"{sha}.png").exists():
                last_img[cam] = img(sha)
        if last_img["agentview"] is None and last_img["robot0_eye_in_hand"] is None:
            continue
        c = Image.new("RGB", (1024, 600), (16, 18, 28))
        for k, cam in enumerate(last_img):
            if last_img[cam] is not None:
                c.paste(last_img[cam], (512 * k, 88))
        d = ImageDraw.Draw(c)
        tl = T(f"墙钟 {tw:6.1f} s", f"wall {tw:6.1f} s") if tw >= 0 else T("初始画面", "initial frame")
        d.text((14, 8), f"{title}   {tl}   {T('仿真步', 'step')} {n}/{budget}   {T('夹爪', 'grip')} {j['state']['arms']['arm']['gripper']:.2f}",
               font=F, fill=(235, 235, 245))
        d.text((14, 50), label(tw), font=FS, fill=(141, 149, 255))
        if prev is not None and prev >= 0 and tw - prev > 2.0:
            h = c.copy()
            hd = ImageDraw.Draw(h)
            hd.rectangle([270, 280, 754, 350], fill=(29, 43, 216))
            hd.text((300, 295), T(f"模型思考 / 看图 {tw - prev:.0f} s（已跳过）", f"model thinking {tw - prev:.0f} s (skipped)"),
                    font=F, fill=(255, 255, 255))
            frames += [h] * 14
        if prev is None:
            frames += [c] * 20
        frames.append(c)
        prev = tw
    frames += [frames[-1]] * 30
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1024x600", "-r", "20",
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    return frames[20], frames[-1]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("calls", "steps", "videos", "frames", "runs_slim", "logs"):
        (OUT / sub).mkdir(parents=True)
    tsv = list(csv.DictReader(open(BASE / f"ura_e2_{TAG}.tsv"), delimiter="\t"))
    shutil.copy(BASE / f"ura_e2_{TAG}.tsv", OUT)
    if LOGS.exists():
        for f in LOGS.glob("*"):
            shutil.copy(f, OUT / "logs")
    scan, summary = [], []
    for row in tsv:
        if row["status"] != "ok" or not row["run_dir"]:
            continue
        cell, rid = row["cell"], row["run_id"]
        rdir = RUNS / pathlib.Path(row["run_dir"]).name
        edir = ENVR / rid
        name = cell.replace(":", "_t")
        print("==", cell, rdir.name, flush=True)
        res = json.loads((rdir / "result.json").read_text())
        nat = json.loads((rdir / "native_outcome.json").read_text())
        recs, shell, t0 = parse(rdir)
        with open(OUT / f"calls/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
            w.writeheader()
            w.writerows(recs)
        snaps = snapshots(edir)
        with open(OUT / f"steps/{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["native_step", "wall_s", "x", "y", "z", "gripper", "gripper_command"])
            for j in snaps:
                a = j["state"]["arms"]["arm"]
                w.writerow([j["state"]["native_steps"], round(j["captured_at"] - t0, 2),
                            *[round(v, 4) for v in a["control_pose"]["position"]], round(a["gripper"], 4), a.get("gripper_command")])
        budget = res["episode_identity"]["metadata"]["max_steps"]
        if snaps:
            try:
                first, last = video(snaps, recs, t0, edir / "artifacts/images", OUT / f"videos/{name}.mp4", cell, budget)
                first.save(OUT / f"frames/{name}_start.png")
                last.save(OUT / f"frames/{name}_end.png")
            except Exception as e:  # 视频出错不影响其他整理
                print("  !! 视频失败:", repr(e), flush=True)
        slim_copy(rdir, OUT / "runs_slim" / rid, scan)
        moves = [r for r in recs if r["tool"] == "move"]
        grasps = [i for i, r in enumerate(recs) if r["tool"] == "grasp"]
        empty = 0
        for i in grasps:
            nxt = [r for r in recs[i + 1:] if r["tool"] == "move" and r["grip_after"] != ""]
            if nxt and float(nxt[0]["grip_after"]) < 0.05:
                empty += 1
        loc = [r for r in recs if r["tool"] == "locate"]
        summary.append(dict(
            cell=cell, instruction=res.get("instruction"), task_success=res.get("task_success"), agent_finished=res.get("agent_finished"),
            elapsed_s=res.get("elapsed_s"), first_move_s=min((r["t_call"] for r in moves), default=""),
            steps_used=nat.get("native_steps"), step_budget=budget, end_reason=nat.get("reason"),
            failure_category=res.get("failure_category"), n_robot_tool_calls=len(recs), n_shell=len(shell),
            n_move=len(moves), move_reached=sum(r["reached"] is True for r in moves),
            move_step_cap=sum(r["stop"] == "max_steps" for r in moves), move_stalled=sum(r["stop"] == "stalled" for r in moves),
            n_grasp=len(grasps), grasp_empty=empty, n_release=sum(r["tool"] == "release" for r in recs),
            n_locate=len(loc), locate_rejected=sum(r["locate_valid"] is False for r in loc),
            train_jsonl_MB=round((rdir / "train.jsonl").stat().st_size / 1e6, 2) if (rdir / "train.jsonl").exists() else "",
            agent_message=(res.get("agent_message") or "")[:400]))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    (OUT / "key_scan.txt").write_text("\n".join(scan) + ("\n" if scan else "没有发现疑似 key\n"))
    print("\n== 完成:", OUT)
    for sub in ("videos", "runs_slim", "steps", "calls", "frames", "logs"):
        mb = sum(f.stat().st_size for f in (OUT / sub).rglob("*") if f.is_file()) / 1e6
        print(f"  {sub:10s} {mb:7.1f} MB")
    print("疑似 key 命中（已在 runs_slim 里打码）:", len(scan), "个文件")
    for s in summary:
        print(f"  {s['cell']:22s} ok={s['task_success']!s:5s} t={s['elapsed_s']} steps={s['steps_used']}/{s['step_budget']} "
              f"move={s['n_move']} grasp={s['n_grasp']}(空 {s['grasp_empty']}) locate={s['n_locate']}(拒 {s['locate_rejected']})")


if __name__ == "__main__":
    main()
