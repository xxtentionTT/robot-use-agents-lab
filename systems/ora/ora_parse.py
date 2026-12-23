"""Parse one ORA run directory into a compact, ordered transcript.

Usage: python3 -I ora_parse.py RUN_DIR [--json OUT.json] [--text]
The run directory is outputs/ora-interactive/runs/<run_id>/ from an ORA checkout.
Reads agent-events.jsonl and the artifacts it references; writes nothing into RUN_DIR.
"""
import json
import sys
from pathlib import Path


def load(run, ref):
    if not ref or not ref.get("path"):
        return None
    p = run / ref["path"]
    if not p.is_file():
        return None
    if ref.get("media_type", "").startswith("application/json"):
        return json.loads(p.read_text())
    return str(p)


def short(v, n=160):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 1] + "…"


def summarize_result(name, d):
    """One line a human reads; the full JSON stays in the run."""
    if not isinstance(d, dict):
        return ""
    if name == "vision_ground":
        out = []
        for c in d.get("candidates", [])[:3]:
            loc = c.get("localization") or {}
            centre = loc.get("center_xyz_m")
            sc = c.get("backend_score")
            out.append(f"{c.get('candidate_id', '?')} score={sc:.2f}" if sc is not None else f"{c.get('candidate_id','?')}")
            if centre:
                out[-1] += " centre=[" + ", ".join(f"{x:.3f}" for x in centre) + "]"
        return f"{d.get('status')} · " + "; ".join(out)
    if name == "grasp_plan":
        cs = d.get("candidates", [])
        return f"{d.get('status')} · {len(cs)} candidates" + (
            f" · best score {cs[0].get('backend_score'):.3f}" if cs and cs[0].get("backend_score") is not None else "")
    if name == "compute":
        return short(d.get("outputs"), 200)
    if name == "geometry_query":
        return "; ".join(str(p.get("world_xyz_m")) for p in d.get("world_points", [])[:4])
    if name in ("check_task", "finish_episode"):
        return short({k: v for k, v in d.items() if not k.startswith("_")})
    if name in ("move_pose", "set_gripper"):
        return d.get("status", "")
    return short({k: v for k, v in d.items() if not k.startswith("_")}, 120)


def summarize_receipt(d):
    if not isinstance(d, dict):
        return {}
    after = (d.get("after") or {}).get("right") or {}
    arm = (d.get("arms") or {}).get("right") or {}
    ep = arm.get("endpoint_contract") or {}
    return {
        "action": d.get("action"),
        "status": d.get("execution_status"),
        "failure": d.get("failure_code"),
        "summary": ep.get("summary"),
        "pose": [round(x, 4) for x in (after.get("pose_xyz_xyzw") or [])[:3]],
        "gripper": after.get("gripper"),
        "native_actions": d.get("steps_used"),
        "terminal_after_action": d.get("terminal_after_action"),
    }


def parse(run):
    run = Path(run)
    events = [json.loads(l) for l in (run / "agent-events.jsonl").open()]
    t0 = events[0]["unix_s"]
    calls, by_tool = [], {}
    for e in events:
        t, p, rel = e["type"], e.get("payload") or {}, round(e["unix_s"] - t0, 3)
        if t == "provider_request":
            calls.append({"call": e["model_call_id"], "t_request": rel, "obs_step": e.get("observation_step"),
                          "tools": []})
        elif t == "provider_response" and calls:
            c = calls[-1]
            c["t_response"] = rel
            msg = p.get("message") or {}
            native = ((msg.get("_provider_continuation_state") or {}).get("native_payload") or {})
            c["reasoning"] = native.get("reasoning_content") or ""
            content = msg.get("content")
            if isinstance(content, list):
                content = " ".join(x.get("text", "") for x in content if isinstance(x, dict))
            c["content"] = content or ""
            c["finish_reason"] = p.get("finish_reason")
        elif t == "tool_call_proposed" and calls:
            tc = {"id": e["tool_call_id"], "name": p.get("name"), "effect": p.get("effect"),
                  "args": p.get("arguments"), "t_call": rel, "images": []}
            calls[-1]["tools"].append(tc)
            by_tool[e["tool_call_id"]] = tc
        elif t == "tool_result" and e["tool_call_id"] in by_tool:
            tc = by_tool[e["tool_call_id"]]
            d = load(run, e.get("artifact_ref"))
            tc.update(t_result=rel, ok=p.get("ok"), result=summarize_result(tc["name"], d))
        elif t == "tool_image" and e["tool_call_id"] in by_tool:
            ref = e.get("artifact_ref") or {}
            by_tool[e["tool_call_id"]]["images"].append(ref.get("path"))
        elif t == "action_proposed":
            tc = by_tool.get(e["tool_call_id"])
            if tc is not None:
                tc["action_id"] = p.get("action_id")
                tc["t_action"] = rel
        elif t == "environment_receipt":
            d = load(run, e.get("artifact_ref"))
            for tc in by_tool.values():
                if tc.get("action_id") == p.get("action_id"):
                    tc["t_receipt"] = rel
                    tc["receipt"] = summarize_receipt(d)
        elif t == "official_verdict":
            verdict = {"t": rel, **p}
    out = {"run": run.name, "t0_unix": t0, "calls": calls,
           "verdict": locals().get("verdict"),
           "result": json.loads((run / "result.json").read_text())}
    return out


def text(tr):
    lines = [f"run {tr['run']}"]
    for c in tr["calls"]:
        dt = c.get("t_response", 0) - c["t_request"]
        lines.append(f"\n[{c['t_request']:7.1f}s] {c['call']} obs={c['obs_step']} think {dt:.1f}s "
                     f"reasoning {len(c.get('reasoning', ''))} chars")
        if c.get("content"):
            lines.append("   say: " + short(c["content"], 300))
        for tc in c["tools"]:
            lines.append(f"   • {tc['name']}({short(tc['args'], 220)})")
            if tc.get("result"):
                lines.append(f"       → {short(tc['result'], 260)}")
            if tc.get("receipt"):
                r = tc["receipt"]
                lines.append(f"       ⇒ {r['status']} {r.get('failure') or ''} pose={r['pose']} "
                             f"grip={r['gripper'] if r['gripper'] is None else round(r['gripper'], 3)} "
                             f"actions={r['native_actions']} [{tc.get('t_action')}→{tc.get('t_receipt')}s]")
    lines.append(f"\nverdict {tr['verdict']}")
    return "\n".join(lines)


if __name__ == "__main__":
    run = sys.argv[1]
    tr = parse(run)
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(tr, ensure_ascii=False, indent=1))
    if "--text" in sys.argv or "--json" not in sys.argv:
        print(text(tr))
