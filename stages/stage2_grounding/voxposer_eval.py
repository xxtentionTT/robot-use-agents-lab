#!/usr/bin/env python3
"""
VoxPoser 批量评测：官方演示的 9 个 RLBench 任务 × 若干回合，比较三种"调用模型的方式"

  --mode completion     补全接口：把官方提示词当成写到一半的代码文件让模型续写（Code as Policies / VoxPoser 原本用 Codex 的方式）
  --mode chat           聊天接口：官方 LMP.py 的聊天包装（系统提示 + "只写代码、不要 import"），需要先给 LMP.py 打补丁
  --mode chat-lenient   聊天接口 + 执行前删掉"无害的 import 行"（和阶段 1 的 cap_lenient 一样）

官方代码执行模型写的代码前会检查：代码里出现 "import" 或 "__" 就直接拒绝（exec_safe 里的 assert）。

每个回合：重新建 LMP（不共用上一回合的缓存）→ 固定随机种子 → 加载任务、reset → 执行任务自带的第一条描述 → 记录 reward
结果写进 jsonl，中途崩溃后重新运行同一条命令会跳过已完成的回合。

  cd ~/agent_ws/stage2
  python voxposer_eval.py --mode completion --episodes 3
  python voxposer_eval.py --mode chat --episodes 3
  python voxposer_eval.py --mode chat-lenient --episodes 3
  python voxposer_eval.py --summary
"""
import argparse
import json
import os
import random
import re
import sys
import time
import traceback

VOX = os.path.expanduser("~/agent_ws/ext/VoxPoser/src")
OUT = os.path.expanduser("~/agent_ws/stage2/runs/voxposer")
TASKS = ["PutRubbishInBin", "LampOff", "OpenWineBottle", "PushButton", "TakeOffWeighingScales",
         "MeatOffGrill", "SlideBlockToTarget", "TakeLidOffSaucepan", "TakeUmbrellaOutOfUmbrellaStand"]
SAFE_IMPORT = re.compile(r"^\s*(import\s+numpy(\s+as\s+np)?|from\s+(perception_utils|plan_utils|env_utils|action_utils|utils|numpy)\s+import\s+.*)\s*$")


def summary():
    rows = {}
    for mode in ["completion", "chat", "chat-lenient"]:
        p = f"{OUT}/eval_{mode}.jsonl"
        if os.path.exists(p):
            rows[mode] = [json.loads(line) for line in open(p)]
    if not rows:
        sys.exit("还没有结果")
    print(f"{'任务':<32}" + "".join(f"{m:>16}" for m in rows))
    for t in TASKS:
        cells = []
        for m, rs in rows.items():
            rr = [r for r in rs if r["task"] == t]
            cells.append(f"{sum(r['success'] for r in rr)}/{len(rr)}" if rr else "-")
        print(f"{t:<32}" + "".join(f"{c:>16}" for c in cells))
    print("-" * (32 + 16 * len(rows)))
    totals = [f"{sum(r['success'] for r in rs)}/{len(rs)}" for rs in rows.values()]
    print(f"{'合计':<32}" + "".join(f"{c:>16}" for c in totals))
    for m, rs in rows.items():
        errs = {}
        for r in rs:
            if r.get("error"):
                k = r["error"].split(":")[0]
                errs[k] = errs.get(k, 0) + 1
        calls = sum(r["llm_calls"] for r in rs) / max(1, len(rs))
        secs = sum(r["seconds"] for r in rs) / max(1, len(rs))
        stripped = sum(r.get("imports_stripped", 0) for r in rs)
        aborted = sum(r.get("path_aborted", 0) for r in rs)
        print(f"\n{m}: 平均每回合 LLM {calls:.1f} 次，{secs:.0f} s；删掉的 import 行 {stripped}；看门狗中止路径 {aborted}；"
              f"错误 {errs or '无'}")
    # 配对比较（同一任务、同一回合号）
    modes = list(rows)
    for i in range(len(modes)):
        for j in range(i + 1, len(modes)):
            a = {(r["task"], r["episode"]): r["success"] for r in rows[modes[i]]}
            b = {(r["task"], r["episode"]): r["success"] for r in rows[modes[j]]}
            keys = a.keys() & b.keys()
            only_a = sum(a[k] and not b[k] for k in keys)
            only_b = sum(b[k] and not a[k] for k in keys)
            n = only_a + only_b
            from math import comb
            p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
            print(f"\n{modes[i]} vs {modes[j]}：配对 {len(keys)} 个，只有前者成功 {only_a}，只有后者成功 {only_b}，"
                  f"McNemar 精确检验 p = {p:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["completion", "chat", "chat-lenient"])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--summary", action="store_true", help="只汇总已有结果")
    args = ap.parse_args()
    if args.summary:
        return summary()
    if not args.mode:
        sys.exit("请指定 --mode completion / chat / chat-lenient，或用 --summary 汇总")

    os.makedirs(OUT, exist_ok=True)
    os.chdir(VOX)
    sys.path.insert(0, VOX)
    lmp_src = open(os.path.join(VOX, "LMP.py")).read()
    if args.mode.startswith("chat") and "'qwen'" not in lmp_src:
        sys.exit("聊天模式需要先给 LMP.py 打补丁（列表里加上 'qwen'），见说明")

    out_path = f"{OUT}/eval_{args.mode}.jsonl"
    done = set()
    if os.path.exists(out_path):
        done = {(r["task"], r["episode"]) for r in map(json.loads, open(out_path))}
        print(f"已有 {len(done)} 个回合，会跳过")

    import numpy as np
    import openai
    openai.api_base = args.base_url
    openai.api_key = "EMPTY"
    counter = {"calls": 0, "stripped": 0}
    calls_log = open(f"{OUT}/eval_{args.mode}_calls.jsonl", "a")
    current = {}

    def wrap(endpoint, original):
        def create(**kw):
            if endpoint == "chat" and "qwen" in kw.get("model", "").lower():
                kw.setdefault("chat_template_kwargs", {"enable_thinking": False})
            t0 = time.time()
            resp = original(**kw)
            counter["calls"] += 1
            ch = resp["choices"][0]
            out = ch["message"]["content"] if endpoint == "chat" else ch["text"]
            q = kw["messages"][-1]["content"] if endpoint == "chat" else kw["prompt"][-600:]
            calls_log.write(json.dumps({**current, "endpoint": endpoint, "seconds": round(time.time() - t0, 2),
                                        "usage": dict(resp.get("usage", {})), "query": q, "output": out},
                                       ensure_ascii=False) + "\n")
            calls_log.flush()
            return resp
        return create

    openai.ChatCompletion.create = wrap("chat", openai.ChatCompletion.create)
    openai.Completion.create = wrap("completion", openai.Completion.create)

    import LMP as lmp_mod
    if args.mode == "completion":
        # 补全模式：不管模型名是什么，都走官方 LMP.py 里补全接口那一支（和原文用 Codex 时一样）
        def completion_call(self, **kwargs):
            if kwargs in self._cache:
                print("(using cache)", end=" ")
                return self._cache[kwargs]
            ret = openai.Completion.create(**kwargs)["choices"][0]["text"].strip()
            self._cache[kwargs] = ret
            return ret
        lmp_mod.LMP._cached_api_call = completion_call
    if args.mode == "chat-lenient":
        # 宽容模式：执行前删掉无害的 import 行（这些名字本来就已经提供给代码了），其他检查不变
        _exec_safe = lmp_mod.exec_safe

        def lenient_exec_safe(code_str, gvars=None, lvars=None):
            lines = code_str.split("\n")
            kept = [ln for ln in lines if not SAFE_IMPORT.match(ln)]
            counter["stripped"] += len(lines) - len(kept)
            return _exec_safe("\n".join(kept), gvars, lvars)
        lmp_mod.exec_safe = lenient_exec_safe

    import vox_patches                                # 关节力、原地不动、路径看门狗三个补丁，见 vox_patches.py
    vox_patches.apply()

    from arguments import get_config
    from envs.rlbench_env import VoxPoserRLBench
    from interfaces import setup_LMP
    from rlbench import tasks
    from utils import set_lmp_objects
    from visualizers import ValueMapVisualizer

    config = get_config("rlbench")
    for cfg in config["lmp_config"]["lmps"].values():
        cfg["model"] = args.model
        cfg["load_cache"] = False
    config["visualizer"]["save_dir"] = None          # 批量评测不画、不存可视化网页
    config["lmp_config"]["env"]["visualize"] = False
    env = VoxPoserRLBench(visualizer=ValueMapVisualizer(config["visualizer"]))
    out = open(out_path, "a")
    try:
        for ep in range(args.episodes):
            for t in args.tasks:
                if (t, ep) in done:
                    continue
                seed = 1000 * ep + TASKS.index(t)
                np.random.seed(seed)
                random.seed(seed)
                lmps, _ = setup_LMP(env, config, debug=False)        # 每回合重新建，缓存不跨回合
                env.load_task(getattr(tasks, t))
                descriptions, _ = env.reset()
                set_lmp_objects(lmps, env.get_object_names())
                instruction = descriptions[0]
                current.update(mode=args.mode, task=t, episode=ep)
                counter.update(calls=0, stripped=0)
                vox_patches.counter.update(arm_skipped=0, path_aborted=0)
                t0, err = time.time(), None
                try:
                    lmps["plan_ui"](instruction)
                except Exception as e:
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    traceback.print_exc(limit=2)
                reward = env.latest_reward
                rec = dict(mode=args.mode, task=t, episode=ep, seed=seed, instruction=instruction,
                           reward=reward, success=bool(reward is not None and reward >= 1.0), error=err,
                           seconds=round(time.time() - t0, 1), llm_calls=counter["calls"],
                           imports_stripped=counter["stripped"], arm_skipped=vox_patches.counter["arm_skipped"],
                           path_aborted=vox_patches.counter["path_aborted"])
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"\n>>> {args.mode}  {t:<32} 回合 {ep}  {'✓' if rec['success'] else '✗'}  reward={reward}  "
                      f"{rec['seconds']:.0f}s  LLM {rec['llm_calls']} 次  跳过原地动作 {rec['arm_skipped']}  中止路径 {rec['path_aborted']}"
                      + (f"  错误 {err[:60]}" if err else "") + "\n")
    finally:
        out.close()
        calls_log.close()
        env.rlbench_env.shutdown()


if __name__ == "__main__":
    main()
