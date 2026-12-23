#!/usr/bin/env python3
"""
阶段 2 实验的入口：MOKA（官方提示词 + 官方标记画法）× Qwen3.5-9B，在阶段 1 的 20 个任务上跑。
结果格式和阶段 1 完全一样（evalkit），可以直接和阶段 1 的结果比较。

  cd ~/agent_ws/stage1/cap
  python ~/agent_ws/stage2/run_stage2.py --tasks A1 --seeds 0            # 先跑一个回合看看
  python ~/agent_ws/stage2/run_stage2.py --cats A --seeds 0              # 预实验：A 类 5 个任务
  python ~/agent_ws/stage2/run_stage2.py --seeds 0 1 2 --out ~/agent_ws/stage1/runs/stage1_main   # 正式：和阶段 1 放在一起

变体（会写进条件名，不同变体的结果分开存）：
  --lift object   放置位置用整个物体的 3D 点（默认 pixel：官方的做法，用目标点那个像素的深度）
  --force-finish  回答被截断时追加一次收尾调用（只要求输出 JSON，提示词不变）
  --show-robot    画面里保留收起的机械臂和底座（默认移出画面）
  --kps 1         每个物体只标中心一个点（官方是 6 个）
  --think         打开 Qwen 的思考模式
每个子任务发给模型的带标记图像存在 <out>/moka_marks/<条件名>/
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE1 = os.path.join(HERE, "..", "stage1")
sys.path.insert(0, HERE)
sys.path.insert(0, STAGE1)

from bench import TASKS, TabletopBench  # noqa: E402
from evalkit import EpisodeLogger  # noqa: E402
from llm import LLM  # noqa: E402
from moka_sim import load_prompts, run_moka  # noqa: E402
from viz import storyboard  # noqa: E402

import openai  # noqa: E402

INFRA_ERRORS = (openai.APIConnectionError, openai.APITimeoutError, openai.AuthenticationError,
                openai.InternalServerError)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen", choices=["qwen"], help="需要能看图的模型；目前只接了本地 Qwen3.5-9B")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--lift", default="pixel", choices=["pixel", "object"])
    ap.add_argument("--max-tokens", type=int, default=2048, help="官方是 800；Qwen 回答长，800 时经常被截断")
    ap.add_argument("--force-finish", action="store_true",
                    help="回答被截断时，把截断的回答还给模型、要求只输出 JSON（提示词不变）")
    ap.add_argument("--show-robot", action="store_true",
                    help="俯视画面往机器人那边扩一点，机械臂收起后留在画面上沿（默认把机器人移出画面，模型看不到底座在哪）")
    ap.add_argument("--kps", type=int, default=6, help="每个物体的候选点数（官方 6 = 中心 + 5 个轮廓点；1 = 只有中心）")
    ap.add_argument("--size", type=int, default=800, help="图像边长。480 时方块只有约 29 像素宽，6 个标签挤在一起看不清")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--cats", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "stage2"))
    args = ap.parse_args()

    load_prompts()                                   # 先确认官方提示词在，不在就直接提示怎么下载
    tids = args.tasks or [t for t in TASKS if not args.cats or TASKS[t].category in args.cats]
    llm = LLM(args.model, think=args.think)
    try:
        llm.ping()
    except INFRA_ERRORS as e:
        sys.exit(f"\n❌ 连不上模型服务：{type(e).__name__}: {e}\n   检查：curl -s localhost:8000/v1/models ；"
                 "没有返回就去 tmux 会话 llm 里重新启动 vllm serve")
    method = ("moka" + ("-ff" if args.force_finish else "") + ("-robot" if args.show_robot else "") + ("" if args.lift == "pixel" else "-objlift") + ("" if args.kps == 6 else f"-kps{args.kps}")
              + ("" if args.size == 800 else f"-px{args.size}") + ("" if args.max_tokens == 2048 else f"-tok{args.max_tokens}"))
    cond = f"{method}_{llm.tag}"
    log = EpisodeLogger(f"{args.out}/{cond}.jsonl", condition=cond, model=llm.model, method=method,
                        think=args.think, lift=args.lift, max_tokens=args.max_tokens, kps=args.kps, size=args.size,
                        force_finish=args.force_finish, show_robot=args.show_robot)
    log.fatal = INFRA_ERRORS
    bench = TabletopBench()
    marks_dir = f"{args.out}/moka_marks/{cond}"
    print(f"条件 {cond}：{len(tids)} 个任务 × {len(args.seeds)} 个 seed\n")
    try:
        for seed in args.seeds:
            for tid in tids:
                if log.done(tid, seed):
                    continue
                task = TASKS[tid]
                bench.reset(task, seed)
                with log.episode(task_id=tid, seed=seed, instruction=task.instruction,
                                 category=task.category, ctx=bench.ctx) as ep:
                    ep.log("note", scene=bench.describe())
                    try:
                        run_moka(bench, llm, ep, out_dir=marks_dir, max_tokens=args.max_tokens, lift=args.lift,
                                 num_kps=args.kps, size=args.size, force_finish=args.force_finish,
                                 view="topwide" if args.show_robot else "top", robot="tuck" if args.show_robot else "hide")
                    finally:
                        ep.success = bench.success()
                        ep.steps = bench.n_actions
                        if ep.success:
                            ep.failure_type = None
                        elif not ep.failure_type:
                            ep.failure_type = "finished_but_goal_not_met"
                        ep.extra.update(
                            refused=sum(r["msg"].startswith("refused") for _, r in bench.history),
                            drops=sum("slipped" in r["msg"] for _, r in bench.history),
                            history=[[list(a), r["msg"]] for a, r in bench.history])
                storyboard(f"{args.out}/storyboards/{cond}/{tid}_s{seed}.png", bench.rec.keyframes,
                           method, tid, task.instruction, ep.success, ep.failure_type or "")
                subs = ep.extra.get("subtasks", [])
                picks = " ".join(f"{s.get('grasp_label', '?')}→{s.get('target_label', '?')}" for s in subs)
                print(f"{tid} seed={seed}  {'✓ 成功' if ep.success else '✗ 失败'}  {ep.failure_type or '':<26}"
                      f"子任务 {len(ep.extra.get('plan', []))}  动作 {ep.steps:2d}  LLM {ep.llm_calls:2d} 次  "
                      f"{ep.wall_time_s:5.1f}s   {picks}")
    except INFRA_ERRORS as e:
        sys.exit(f"\n❌ 模型服务中断：{type(e).__name__}: {e}\n（中断的回合没有被记录，修好后重新运行同一条命令会继续）")

    ev = os.path.relpath(os.path.join(STAGE1, "evalkit.py"))
    print(f"\n带标记的图像：{marks_dir}/")
    print(f"故事板：{args.out}/storyboards/{cond}/")
    print(f"回放：python {ev} show {args.out}/{cond}.jsonl --task {tids[0]} --seed {args.seeds[0]}")


if __name__ == "__main__":
    main()
