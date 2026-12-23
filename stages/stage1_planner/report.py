#!/usr/bin/env python3
"""
把一个实验目录生成一份本地网页报告，用浏览器打开就能看：
  - 总表：每个条件（方法_模型）的成功率、置信区间、按类别的成功率（颜色越绿越好）
  - 任务 × 条件矩阵：每格是各个 seed 的 ✓/✗，点击跳到该回合
  - 每个回合的详情（按任务分组，方便比较不同方法）：故事板、视频（如果录了）、LLM 的每次输出、执行的每个动作

用法：
  python report.py runs/stage1            # 生成 runs/stage1/report.html
  xdg-open runs/stage1/report.html
"""
import glob
import html
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evalkit import load_jsonl, wilson  # noqa: E402

CSS = """
body{font-family:-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;color:#222}
header{background:#2b2f3a;color:#fff;padding:18px 28px}header h1{margin:0;font-size:22px}
header p{margin:6px 0 0;color:#c8ccd6;font-size:14px}
main{padding:18px 28px;max-width:1500px}
h2{margin:28px 0 10px;font-size:18px;border-left:4px solid #4a6cf7;padding-left:8px}
table{border-collapse:collapse;background:#fff;font-size:13px;box-shadow:0 1px 2px #0001}
th,td{border:1px solid #e1e4ea;padding:5px 9px;text-align:center}th{background:#eef0f5}
td.l{text-align:left}.inst{color:#666;font-size:12px}
a.b{display:inline-block;min-width:22px;padding:1px 4px;margin:1px;border-radius:4px;text-decoration:none;font-weight:600}
a.ok{background:#d7f5dd;color:#18752f}a.no{background:#fde0e0;color:#b42323}
.task{background:#fff;margin:14px 0;padding:12px 16px;border-radius:6px;box-shadow:0 1px 2px #0001}
.task h3{margin:0 0 6px;font-size:16px}
details{margin:6px 0;border:1px solid #e1e4ea;border-radius:5px;background:#fafbfc}
summary{cursor:pointer;padding:6px 10px;font-size:14px}
.okt{color:#18752f;font-weight:600}.not{color:#b42323;font-weight:600}
.body{padding:8px 12px}.body img{max-width:100%;border:1px solid #ccd}
video{max-width:560px;border:1px solid #ccd;margin:6px 0}
.ev{font-family:ui-monospace,Menlo,monospace;font-size:12.5px;margin:3px 0;white-space:pre-wrap}
.ev.llm{color:#1f4fb4}.ev.act{color:#222}.ev.okk{color:#18752f}.ev.fail{color:#b42323}.ev.ref{color:#b56a00}.ev.note{color:#7a6a20}
pre{background:#272b33;color:#e6e6e6;padding:8px;border-radius:4px;overflow:auto;font-size:12px;max-height:340px}
.meta{color:#666;font-size:12px}
"""


def _heat(rate):
    """成功率 → 背景色（红 → 黄 → 绿）"""
    if rate != rate:   # NaN
        return "#fff"
    r = int(255 * min(1, 2 * (1 - rate)))
    g = int(200 * min(1, 2 * rate))
    return f"rgba({r},{g},70,0.28)"


def _anchor(cond, tid, seed):
    return f"ep-{cond}-{tid}-{seed}".replace(".", "_")


def _events_html(trace):
    out = []
    for e in trace:
        k = e.get("kind")
        t = f"[{e.get('t')}s] " if e.get("t") is not None else ""
        if k == "action":
            res = str(e.get("result", ""))
            cls = "okk" if res.startswith("success") else ("ref" if res.startswith("refused") else "fail")
            out.append(f'<div class="ev act">{t}🦾 put({html.escape(str(e.get("obj")))}, '
                       f'{html.escape(str(e.get("target")))})</div>'
                       f'<div class="ev {cls}">      → {html.escape(res)}</div>')
        elif k == "llm":
            meta = f"{e.get('who', '')}  输入 {e.get('in_tok', '?')} / 输出 {e.get('out_tok', '?')} tok"
            if e.get("think_chars"):
                meta += f"  思考 {e['think_chars']} 字"
            meta += f"  {e.get('seconds', '?')}s"
            output = str(e.get("output", ""))
            if "\n" in output.strip() or len(output) > 160:
                out.append(f'<div class="ev llm">{t}🧠 LLM（{html.escape(meta)}）</div><pre>{html.escape(output)}</pre>')
            else:
                out.append(f'<div class="ev llm">{t}🧠 LLM（{html.escape(meta)}）：{html.escape(output)}</div>')
        elif k == "note":
            body = {a: b for a, b in e.items() if a not in ("t", "kind")}
            if "code" in body:
                out.append(f'<div class="ev note">{t}📝 生成的代码：</div><pre>{html.escape(str(body["code"]))}</pre>')
            elif "generated" in body:
                out.append(f'<div class="ev note">{t}📝 官方 CaP 生成记录：</div><pre>{html.escape(str(body["generated"]))}</pre>')
            elif "scene" in body:
                out.append(f'<div class="ev note">{t}📝 开局场景（所有方法看到的同一份观测）：</div>'
                           f'<pre>{html.escape(str(body["scene"]))}</pre>')
            else:
                out.append(f'<div class="ev note">{t}📝 {html.escape(json.dumps(body, ensure_ascii=False))}</div>')
        elif k == "error":
            out.append(f'<div class="ev fail">{t}❌ {html.escape(str(e.get("message", "")))}</div>')
    return "\n".join(out)


def build(run_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, "*.jsonl"))):
        if not p.endswith(".trace.jsonl"):
            rows += load_jsonl(p)
    if not rows:
        sys.exit(f"{run_dir} 里没有结果文件")
    traces = {}
    for p in glob.glob(os.path.join(run_dir, "*.trace.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    traces[(r["condition"], r["task_id"], r["seed"])] = r["trace"]

    conds = sorted({r["condition"] for r in rows})
    tasks = sorted({r["task_id"] for r in rows}, key=lambda t: (t[0], int(t[1:]) if t[1:].isdigit() else t))
    cats = sorted({t[0] for t in tasks})
    seeds = sorted({r["seed"] for r in rows})
    by = {(r["condition"], r["task_id"], r["seed"]): r for r in rows}
    instr = {r["task_id"]: r["instruction"] for r in rows}

    h = [f"<!doctype html><html><head><meta charset='utf-8'><title>实验报告 {html.escape(run_dir)}</title>"
         f"<style>{CSS}</style></head><body>",
         f"<header><h1>阶段 1 实验报告</h1><p>{html.escape(os.path.abspath(run_dir))} · "
         f"{len(conds)} 个条件 · {len(tasks)} 个任务 · seed {seeds}</p></header><main>"]

    # ---------- 总表
    h.append("<h2>总览</h2><table><tr><th>条件</th><th>成功</th><th>成功率</th><th>95% 置信区间</th>"
             + "".join(f"<th>{c} 类</th>" for c in cats)
             + "<th>平均 LLM 调用</th><th>平均动作</th><th>平均耗时 s</th><th>美元/回合</th></tr>")
    for cond in conds:
        rs = [r for r in rows if r["condition"] == cond]
        k, n = sum(r["success"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        cells = []
        for c in cats:
            sub = [r for r in rs if r["task_id"][0] == c]
            if sub:
                kk = sum(r["success"] for r in sub)
                cells.append(f"<td style='background:{_heat(kk / len(sub))}'>{kk}/{len(sub)}</td>")
            else:
                cells.append("<td>—</td>")
        mean = lambda key: sum(r.get(key, 0) or 0 for r in rs) / n  # noqa: E731
        h.append(f"<tr><td class='l'><b>{html.escape(cond)}</b></td><td>{k}/{n}</td>"
                 f"<td style='background:{_heat(k / n)}'>{k / n * 100:.1f}%</td>"
                 f"<td>{lo * 100:.1f}–{hi * 100:.1f}%</td>{''.join(cells)}"
                 f"<td>{mean('llm_calls'):.1f}</td><td>{mean('steps'):.1f}</td><td>{mean('wall_time_s'):.1f}</td>"
                 f"<td>{mean('usd'):.5f}</td></tr>")
    h.append("</table>")

    # ---------- 矩阵
    h.append("<h2>任务 × 条件（点击 ✓/✗ 查看该回合）</h2><table><tr><th>任务</th>"
             + "".join(f"<th>{html.escape(c)}</th>" for c in conds) + "</tr>")
    for t in tasks:
        tds = []
        for cond in conds:
            badges = []
            for s in seeds:
                r = by.get((cond, t, s))
                if r:
                    cls, sym = ("ok", "✓") if r["success"] else ("no", "✗")
                    tip = "" if r["success"] else html.escape(r.get("failure_type") or "")
                    badges.append(f"<a class='b {cls}' href='#{_anchor(cond, t, s)}' title='seed {s} {tip}'>{sym}</a>")
            tds.append(f"<td>{''.join(badges) or '—'}</td>")
        h.append(f"<tr><td class='l'><b>{t}</b><br><span class='inst'>{html.escape(instr[t])}</span></td>"
                 + "".join(tds) + "</tr>")
    h.append("</table>")

    # ---------- 回合详情（按任务分组）
    h.append("<h2>回合详情</h2>")
    for t in tasks:
        h.append(f"<div class='task'><h3>{t}：{html.escape(instr[t])}</h3>")
        for s in seeds:
            for cond in conds:
                r = by.get((cond, t, s))
                if not r:
                    continue
                res = ("<span class='okt'>✓ 成功</span>" if r["success"]
                       else f"<span class='not'>✗ 失败（{html.escape(r.get('failure_type') or '')}）</span>")
                ex = r.get("extra", {})
                meta = (f"动作 {r['steps']}，被拒绝 {ex.get('refused', 0)}，掉落 {ex.get('drops', 0)}，"
                        f"LLM {r['llm_calls']} 次，{r['wall_time_s']:.1f}s")
                h.append(f"<details id='{_anchor(cond, t, s)}'><summary><b>{html.escape(cond)}</b> · seed {s} · "
                         f"{res} <span class='meta'>{meta}</span></summary><div class='body'>")
                sb = f"storyboards/{cond}/{t}_s{s}.png"
                if os.path.exists(os.path.join(run_dir, sb)):
                    h.append(f"<img loading='lazy' src='{sb}'>")
                vid = f"videos/{cond}/{t}_s{s}.mp4"
                if os.path.exists(os.path.join(run_dir, vid)):
                    h.append(f"<br><video controls preload='none' src='{vid}'></video>")
                h.append(_events_html(traces.get((cond, t, s), [])))
                h.append("</div></details>")
        h.append("</div>")
    h.append("</main></body></html>")
    out = os.path.join(run_dir, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(h))
    return out


if __name__ == "__main__":
    print("已生成", build(sys.argv[1] if len(sys.argv) > 1 else "runs/stage1"))
