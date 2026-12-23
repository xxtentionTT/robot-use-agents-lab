#!/usr/bin/env python3
"""
阶段 1 实验的入口：某个方法 × 某个模型，在一组任务和 seed 上跑，结果用 evalkit 记录。

  cd ~/agent_ws/stage1/cap
  python ../run_stage1.py --method im --model qwen                    # 预实验：全部 20 个任务，seed 0
  python ../run_stage1.py --method cap --model deepseek --seeds 0 1 2  # 正式实验：3 个 seed
  python ../run_stage1.py --method plan --model qwen --tasks A1 B1 --video   # 只跑几个任务并录像

方法：plan / saycan / im / cap / cap_official
模型：qwen（本地 vLLM）/ deepseek（需要 export DEEPSEEK_API_KEY=...），加 --think 打开思考模式
结果：runs/stage1/<方法>_<模型>.jsonl（结果）和 .trace.jsonl（过程），视频在 runs/stage1/videos/
中途 Ctrl+C 没关系，再运行同一条命令会跳过已完成的回合。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import TASKS, TabletopBench  # noqa: E402
from evalkit import EpisodeLogger  # noqa: E402
from llm import LLM  # noqa: E402
from methods import METHODS  # noqa: E402
from viz import storyboard, write_video  # noqa: E402

import openai  # noqa: E402

# 基础设施故障：服务没开、网络断开、超时、key 不对、服务端 5xx
INFRA_ERRORS = (openai.APIConnectionError, openai.APITimeoutError, openai.AuthenticationError,
                openai.InternalServerError)

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--model", default="qwen", choices=["qwen", "deepseek"])
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=None, help="任务 id，比如 A1 B2；默认全部")
    ap.add_argument("--cats", nargs="+", default=None, help="任务类别，比如 A B；默认全部")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--video", action="store_true", help="录像（会慢很多）")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "stage1"))
    args = ap.parse_args()

    tids = args.tasks or [t for t in TASKS if not args.cats or TASKS[t].category in args.cats]
    llm = LLM(args.model, think=args.think)
    try:   # 开跑前先连一次，避免把"服务没开"记成几十次任务失败
        llm.ping()
    except INFRA_ERRORS as e:
        sys.exit(_infra_hint(args.model, e))
    if args.method == "saycan" and not llm.can_score:
        sys.exit(f"SayCan 需要提示词里每个 token 的概率，{args.model} 的 API 不提供，只能用本地模型")
    cond = f"{args.method}_{llm.tag}"
    log = EpisodeLogger(f"{args.out}/{cond}.jsonl", condition=cond, model=llm.model, method=args.method,
                        think=args.think)
    log.fatal = INFRA_ERRORS
    bench = TabletopBench(render=args.video)
    method = METHODS[args.method]
    print(f"条件 {cond}：{len(tids)} 个任务 × {len(args.seeds)} 个 seed\n")

    try:
        _run_all(args, tids, llm, log, bench, method, cond)
    except INFRA_ERRORS as e:
        sys.exit(_infra_hint(args.model, e) + "\n（中断的那个回合没有被记录。修好后重新运行同一条命令，会从这里继续。）")


def _infra_hint(model, e):
    where = ("本地 vLLM（localhost:8000）。检查：curl -s localhost:8000/v1/models ；"
             "没有返回就去 tmux 会话 llm 里重新启动 vllm serve") if model == "qwen" else \
            "DeepSeek API。检查：网络是否正常，DEEPSEEK_API_KEY 是否设置正确"
    return f"\n❌ 连不上模型服务：{type(e).__name__}: {e}\n   {where}"


def _run_all(args, tids, llm, log, bench, method, cond):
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
                    method(bench, llm, ep)
                finally:
                    ep.success = bench.success()
                    ep.steps = bench.n_actions
                    if ep.success:
                        ep.failure_type = None
                    elif not ep.failure_type:
                        said_done = ep.extra.get("end_reason") in ("done", "code_finished", "plan_finished")
                        ep.failure_type = "finished_but_goal_not_met" if said_done else "goal_not_met"
                    ep.extra.update(
                        refused=sum(r["msg"].startswith("refused") for _, r in bench.history),
                        drops=sum("slipped" in r["msg"] for _, r in bench.history),
                        history=[[list(a), r["msg"]] for a, r in bench.history])
            # 可视化：故事板每次都存（开销很小）；视频只在 --video 时存
            reason = ep.failure_type or ""
            storyboard(f"{args.out}/storyboards/{cond}/{tid}_s{seed}.png", bench.rec.keyframes,
                       args.method, tid, task.instruction, ep.success, reason)
            if args.video:
                write_video(f"{args.out}/videos/{cond}/{tid}_s{seed}.mp4", bench.env.cache_video,
                            bench.rec.events, args.method, tid, task.instruction, ep.success, reason)
            print(f"{tid} seed={seed}  {'✓ 成功' if ep.success else '✗ 失败'}  {ep.failure_type or '':<28}"
                  f"动作 {ep.steps:2d}  拒绝 {ep.extra['refused']}  掉落 {ep.extra['drops']}  "
                  f"LLM {ep.llm_calls:2d} 次  {ep.wall_time_s:5.1f}s")

    print(f"\n故事板：{args.out}/storyboards/{cond}/" + (f"   视频：{args.out}/videos/{cond}/" if args.video else ""))
    print(f"网页报告：python {os.path.relpath(os.path.join(HERE, 'report.py'))} {args.out}   然后用浏览器打开 {args.out}/report.html")
    print(f"汇总：python {os.path.relpath(os.path.join(HERE, 'evalkit.py'))} summary {args.out}/*.jsonl --by-cat")
    print(f"回放：python {os.path.relpath(os.path.join(HERE, 'evalkit.py'))} show {args.out}/{cond}.jsonl --task A1 --seed 0")


if __name__ == "__main__":
    main()
