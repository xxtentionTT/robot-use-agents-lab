#!/usr/bin/env python3
"""
正式实验前的连接检查：确认本地 vLLM 和 DeepSeek 的每种调用方式都能用。
  cd ~/agent_ws/stage1 && python check_llm.py
  （想同时检查 DeepSeek，先 export DEEPSEEK_API_KEY=sk-...）

检查项：
  qwen    对话 / 续写 / 打分（SayCan 需要，最关键：vLLM 要能返回提示词里每个 token 的概率）
  deepseek 对话（思考关 / 开）/ 续写（官方 CaP 需要，走 /beta 接口）
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm import LLM  # noqa: E402

results = []


def check(name, fn):
    t0 = time.time()
    try:
        msg = fn()
        results.append((name, True))
        print(f"  ✓ {name:<34} {time.time() - t0:5.1f}s  {msg}")
    except Exception as e:
        results.append((name, False))
        print(f"  ✗ {name:<34} {type(e).__name__}: {str(e)[:300]}")


def chat_fn(m):
    return lambda: repr(m.chat([{"role": "user", "content": "Reply with exactly: put(red block, blue bowl)"}],
                               max_tokens=1024)[:80])


def complete_fn(m):
    return lambda: repr(m.complete("# python\ndef add(a, b):\n", stop=["\n\n"], max_tokens=40)[:80])


def score_fn(m):
    def f():
        cands = [" Paris.", " London.", " Tokyo."]
        s = m.score("Q: What is the capital of France?\nA: The capital of France is", cands)
        order = [c.strip() for _, c in sorted(zip(s, cands), reverse=True)]
        assert order[0] == "Paris.", f"打分排序不对：{list(zip(cands, s))}"
        return "  ".join(f"{c.strip()}={v:.2f}" for c, v in zip(cands, s))
    return f


print("== 本地 vLLM（qwen） ==")
q = LLM("qwen")
check("对话 chat", chat_fn(q))
check("续写 completions（官方 CaP 用）", complete_fn(q))
check("打分 echo+logprobs（SayCan 用）", score_fn(q))

if os.environ.get("DEEPSEEK_API_KEY"):
    print("\n== DeepSeek（deepseek-flash） ==")
    d = LLM("deepseek")
    check("对话 chat（思考关）", chat_fn(d))
    check("对话 chat（思考开）", chat_fn(LLM("deepseek", think=True)))
    check("续写 /beta completions（官方 CaP 用）", complete_fn(d))
else:
    print("\n（没有设置 DEEPSEEK_API_KEY，跳过 DeepSeek 检查）")

bad = [n for n, ok in results if not ok]
print("\n全部通过" if not bad else f"\n有 {len(bad)} 项失败：{bad}")
