#!/usr/bin/env python3
"""
MOKA 回合的细分统计：失败出在哪一层？

  python ~/agent_ws/stage2/moka_stats.py ~/agent_ws/stage2/runs/stage2/moka_qwen.jsonl

按"高层 → 名字匹配 → 选点 → 执行"四层统计：
  高层    子任务数是否等于最少需要的抓放次数；JSON 能不能解析
  匹配    模型写的物体名能不能对应到桌上唯一一个物体
  选点    抓取点选了哪个（P1 = 中心）；目标点选了哪个（Q1 = 中心），还是用了格子
  执行    每个子任务的执行结果
"""
import json
import os
import sys
from collections import Counter

_S1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage1")
sys.path.insert(0, _S1)
sys.path.insert(0, os.path.join(_S1, "cap"))      # bench 要从 cap 目录导入官方的 consts.py；这样在哪个目录运行都可以
from bench import TASKS  # noqa: E402


def main(path):
    rows = [json.loads(line) for line in open(path)]
    print(f"{path}：{len(rows)} 个回合，成功 {sum(r['success'] for r in rows)}\n")
    print(f"{'任务':<5}{'seed':<6}{'结果':<6}{'子任务':>6}{'最少':>5}   每个子任务：抓取点 → 目标点   执行结果 / 问题")
    grasp, target, errs, n_sub, exec_ok = Counter(), Counter(), Counter(), 0, 0
    tgt_err = []
    for r in sorted(rows, key=lambda r: (r["task_id"], r["seed"])):
        plan = r["extra"].get("plan", [])
        subs = r["extra"].get("subtasks", [])
        need = TASKS[r["task_id"]].optimal
        parts = []
        for s in subs:
            n_sub += 1
            if "error" in s:
                errs[s["error"].split(" '")[0].split(" (")[0]] += 1
                parts.append(f"[{s['error'][:40]}]")
                continue
            g, t = s.get("grasp_label", "?"), s.get("target_label", "?")
            grasp[g] += 1
            target["tile" if t.startswith(("target_tile", "pre_contact")) else t] += 1
            if "target_err_mm" in s:
                tgt_err.append(s["target_err_mm"])
            ok = str(s.get("exec", "")).startswith("success")
            exec_ok += ok
            parts.append(f"{s.get('pick_obj')}:{g}→{t}{'✓' if ok else '✗'}")
        print(f"{r['task_id']:<5}{r['seed']:<6}{'✓' if r['success'] else '✗':<6}{len(plan):>6}{need:>5}   "
              + "  ".join(parts) + (f"   ({r['failure_type']})" if r["failure_type"] else ""))
    print(f"\n子任务一共 {n_sub} 个，执行成功 {exec_ok} 个")
    print("抓取点：", dict(grasp.most_common()), f"  选中心 P1 的比例 {grasp['P1'] / max(1, sum(grasp.values())):.0%}")
    print("目标点：", dict(target.most_common()), f"  选中心 Q1 的比例 {target['Q1'] / max(1, sum(target.values())):.0%}")
    if tgt_err:
        tgt_err.sort()
        print(f"目标点离目标物体中心：中位 {tgt_err[len(tgt_err) // 2]:.0f} mm，最大 {tgt_err[-1]:.0f} mm")
    if errs:
        print("问题：", dict(errs.most_common()))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
