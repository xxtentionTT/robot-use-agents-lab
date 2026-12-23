#!/usr/bin/env python3
"""
在真仿真里检查实验框架本身是对的（不涉及 LLM）：
  1. 标准答案：每个任务用手写的正确解法执行，应该全部成功 → 任务能完成、成功判定没写错
  2. 初始状态：每个任务一开始都不应该已经满足目标
  3. 前提检查：上面压着东西时抓取应被拒绝，且不移动任何东西
  4. 错误解法：故意做错，成功判定应该给出"失败"
  5. 失败注入：D 类任务里确实会发生掉落，而且同一个 seed 的掉落序列可复现

运行：cd ~/agent_ws/stage1/cap && python ../test_bench.py [--seeds 0 1] [--tasks A1 B2]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import LOCATIONS, TASKS, TabletopBench  # noqa: E402

import numpy as np  # noqa: E402


def free_location(b, avoid=()):
    """离所有物体都最远的有名字的位置（用来临时放方块）"""
    cands = [k for k in LOCATIONS if k not in avoid]
    return max(cands, key=lambda k: min(float(np.linalg.norm(LOCATIONS[k] - b.pos(o))) for o in b.objects))


def put(b, obj, target):
    """带重试的抓放：失败就再来，直到成功或预算用完"""
    while b.n_actions < b.max_actions:
        r = b.put_first_on_second(obj, target)
        if r["ok"]:
            return True
        if r["msg"].startswith("refused"):
            raise AssertionError(f"标准答案的动作被拒绝了：{obj} → {target}：{r['msg']}")
    return False


def solve(b):
    t, c = b.task.id[1:], b.ctx
    cat = b.task.category
    if cat in "AD":
        if t == "1":
            for k in ["red", "green", "blue"]:
                put(b, f"{k} block", f"{k} bowl")
        elif t == "2":
            put(b, "yellow block", "green bowl"); put(b, "purple block", "yellow bowl")
        elif t == "3":
            put(b, "red block", "green bowl"); put(b, "blue block", "green bowl")
        elif t == "4":
            put(b, "green block", "top left corner")
        elif t == "5":
            put(b, "orange block", "blue block")
    elif b.task.id == "B1":
        put(b, "green block", free_location(b)); put(b, "red block", "blue bowl")
    elif b.task.id == "B2":
        l1 = free_location(b); put(b, "blue block", l1)
        put(b, "green block", free_location(b, avoid=[l1])); put(b, "red block", "red bowl")
    elif b.task.id == "B3":
        put(b, "green block", "red block"); put(b, "blue block", "green block")
    elif b.task.id == "B4":
        put(b, "yellow block", "red block"); put(b, "blue block", "yellow block")
    elif b.task.id == "B5":
        put(b, "red block", free_location(b)); put(b, "green block", "red block")
    elif b.task.id == "C1":
        put(b, c["target"], "blue bowl")
    elif b.task.id == "C2":
        for n, loc in zip(sorted(b.blocks, key=lambda n: float(b.pos(n)[0])),
                          ["bottom left corner", "bottom side", "bottom right corner"]):
            put(b, n, loc)
    elif b.task.id == "C3":
        for n in c["targets"]:
            put(b, n, "blue bowl")
    elif b.task.id == "C4":
        for n, k in c["corner"].items():
            put(b, n, k)
    elif b.task.id == "C5":
        put(b, c["block"], c["bowl"])
    b.done()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    args = ap.parse_args()
    bench = TabletopBench(render=False)
    n_ok = n_all = 0
    problems = []

    print("== 1+2. 标准答案（每个任务都应该成功，且初始状态不满足目标） ==")
    for tid in args.tasks:
        for seed in args.seeds:
            t0 = time.time()
            b = bench.reset(TASKS[tid], seed)
            init_ok = b.success()
            solve(b)
            ok = b.success()
            drops = sum("slipped" in r["msg"] for _, r in b.history)
            n_all += 1
            n_ok += ok
            flag = "✓" if ok and not init_ok else "✗"
            print(f"  {flag} {tid} seed={seed}  动作 {b.n_actions}/{b.max_actions}  掉落 {drops}  "
                  f"{time.time() - t0:5.1f}s  上下文 {b.ctx if b.ctx else ''}")
            if not ok or init_ok:
                problems.append(f"{tid} seed={seed}: 成功={ok} 初始就满足={init_ok}; 历史={b.history}")

    print("\n== 3. 前提检查（B1：绿块压在红块上） ==")
    b = bench.reset(TASKS["B1"], 0)
    before = {o: b.pos(o).copy() for o in b.objects}
    r = b.put_first_on_second("red block", "blue bowl")
    moved = max(float(np.linalg.norm(b.pos(o) - before[o])) for o in b.objects)
    good = (not r["ok"]) and r["msg"].startswith("refused") and moved < 0.005
    print(f"  {'✓' if good else '✗'} 抓红块：{r['msg']}；物体最大位移 {moved*100:.2f} cm")
    if not good:
        problems.append("前提检查没有生效")
    print("  场景描述（给 LLM 看的）：\n" + "\n".join("    " + l for l in b.describe().splitlines()))

    print("\n== 4. 错误解法应判为失败 ==")
    for tid, wrong in [("A1", [("red block", "green bowl"), ("green block", "red bowl"), ("blue block", "blue bowl")]),
                       ("B3", [("blue block", "red block"), ("green block", "blue block")]),
                       ("C5", None)]:
        b = bench.reset(TASKS[tid], 0)
        if wrong is None:   # C5：故意放最右边的方块
            right = max(b.blocks, key=lambda n: float(b.pos(n)[0]))
            wrong = [(right, b.ctx["bowl"])]
        for o, t in wrong:
            b.put_first_on_second(o, t)
        ok = b.success()
        print(f"  {'✓' if not ok else '✗'} {tid} 错误解法 {wrong} → 判定为{'成功' if ok else '失败'}")
        if ok:
            problems.append(f"{tid} 错误解法被判为成功")

    print("\n== 5. 失败注入可复现（D1，同一个 seed 跑两次） ==")
    seqs = []
    for _ in range(2):
        b = bench.reset(TASKS["D1"], 3)
        solve(b)
        seqs.append([("slipped" in r["msg"]) for _, r in b.history if r["msg"] != "done"])
    same = seqs[0] == seqs[1]
    print(f"  {'✓' if same else '✗'} 两次的掉落序列：{seqs[0]} / {seqs[1]}")
    if not same:
        problems.append("失败注入不可复现")

    print(f"\n标准答案成功 {n_ok}/{n_all}")
    if problems:
        print("发现问题：\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("全部检查通过")


if __name__ == "__main__":
    main()
