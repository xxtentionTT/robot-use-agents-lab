#!/usr/bin/env python3
"""
VoxPoser 官方代码 + 本地 Qwen3.5-9B（vLLM），不用 Jupyter，把 playground.ipynb 的几个格子写成一个脚本。

做的事和官方 playground.ipynb 完全一样：
  读配置 → 建可视化器和 RLBench 环境 → 建各层 LMP → 加载任务 → reset → 告诉 LMP 场景里有哪些物体 → 执行一条指令
只改了三处（都不动官方文件，只在这个脚本里）：
  1. openai 的地址指向本地 vLLM（openai.api_base），模型名改成 qwen3.5-9b
  2. 每次调用都关掉 Qwen 的思考模式（chat_template_kwargs），并把输入输出记到 jsonl 里，方便回看模型写的代码
     （聊天接口和补全接口都记录，endpoint 字段写明实际走了哪个）
  3. 默认不读官方的磁盘缓存（--cache 才读），保证每次都是真的调用了模型
  4. 三个运行时补丁（vox_patches.py）：关掉关节力观测、原地不动时跳过手臂动作、路径看门狗
另外需要对官方 LMP.py 打一行补丁（见安装说明）：它只在模型名含 "gpt-3.5"/"gpt-4" 时走聊天接口

用法（voxposer 环境，vLLM 已在 8000 端口运行）：
  python ~/agent_ws/stage2/voxposer_run.py --task PutRubbishInBin
  python ~/agent_ws/stage2/voxposer_run.py --task PutRubbishInBin --instruction "put rubbish in bin"
"""
import argparse
import json
import os
import sys
import time

VOX = os.path.expanduser("~/agent_ws/ext/VoxPoser/src")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="PutRubbishInBin", help="RLBench 任务类名，官方演示列出的 9 个见 envs/task_object_names.json")
    ap.add_argument("--instruction", default=None, help="不给就用任务自带的第一条描述")
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--cache", action="store_true", help="读官方的磁盘缓存（同样的提示词直接返回上次的答案）")
    ap.add_argument("--log", default=os.path.expanduser("~/agent_ws/stage2/runs/voxposer/llm_calls.jsonl"))
    args = ap.parse_args()

    os.chdir(VOX)                                   # 官方代码用相对路径读 configs/、prompts/，写 visualizations/、cache/
    sys.path.insert(0, VOX)
    os.makedirs(os.path.dirname(args.log), exist_ok=True)

    import openai
    openai.api_base = args.base_url                 # 旧版 openai（0.28）的写法：所有请求发到本地 vLLM
    openai.api_key = "EMPTY"                        # vLLM 不检查 key，但 openai 库要求非空

    run_id = time.strftime("%Y%m%d-%H%M%S")
    logf = open(args.log, "a")

    def wrap(endpoint, original):
        """包一层：记录每次调用（走的是哪个接口、问了什么、答了什么）；聊天接口还要关掉 Qwen 的思考模式。
        官方 LMP.py 只有模型名含 gpt-3.5/gpt-4 时走聊天接口（ChatCompletion），否则走补全接口（Completion），
        两个都包上，日志里的 endpoint 字段就能看出实际走了哪个"""
        def create(**kw):
            if endpoint == "chat" and "qwen" in kw.get("model", "").lower():
                kw.setdefault("chat_template_kwargs", {"enable_thinking": False})
            t0 = time.time()
            resp = original(**kw)
            choice = resp["choices"][0]
            out = choice["message"]["content"] if endpoint == "chat" else choice["text"]
            query = kw["messages"][-1]["content"] if endpoint == "chat" else kw["prompt"][-600:]
            logf.write(json.dumps({"run": run_id, "task": args.task, "endpoint": endpoint, "model": kw.get("model"),
                                   "seconds": round(time.time() - t0, 2), "usage": dict(resp.get("usage", {})),
                                   "finish": choice.get("finish_reason"), "query": query, "output": out},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            return resp
        return create

    openai.ChatCompletion.create = wrap("chat", openai.ChatCompletion.create)
    openai.Completion.create = wrap("completion", openai.Completion.create)

    import vox_patches                                # 关节力、原地不动、路径看门狗三个补丁，见 vox_patches.py
    vox_patches.apply()

    from arguments import get_config
    from envs.rlbench_env import VoxPoserRLBench
    from interfaces import setup_LMP
    from rlbench import tasks
    from utils import set_lmp_objects
    from visualizers import ValueMapVisualizer

    config = get_config("rlbench")
    for name, cfg in config["lmp_config"]["lmps"].items():
        cfg["model"] = args.model
        cfg["load_cache"] = args.cache

    visualizer = ValueMapVisualizer(config["visualizer"])
    env = VoxPoserRLBench(visualizer=visualizer)
    lmps, lmp_env = setup_LMP(env, config, debug=False)
    voxposer_ui = lmps["plan_ui"]

    env.load_task(getattr(tasks, args.task))
    descriptions, obs = env.reset()
    set_lmp_objects(lmps, env.get_object_names())
    instruction = args.instruction or descriptions[0]
    print(f"\n任务 {args.task}\n指令：{instruction}\n物体：{env.get_object_names()}\n")

    t0 = time.time()
    try:
        voxposer_ui(instruction)
    finally:
        print(f"\n用时 {time.time() - t0:.0f} s，RLBench reward = {env.latest_reward}")
        print(f"模型调用记录：{args.log}（run={run_id}）")
        print(f"价值地图可视化：{os.path.join(VOX, 'visualizations')}/latest.html")
        logf.close()
        env.rlbench_env.shutdown()                  # 出错时也正常关闭 CoppeliaSim，避免它在退出时段错误


if __name__ == "__main__":
    main()
