#!/usr/bin/env python3
"""
统一的 LLM 接口：本地 vLLM（Qwen3.5-9B）和 DeepSeek API 用同一套调用方式。

三种调用：
  chat(messages)              对话接口（规划、Inner Monologue、CaP 写代码）
  complete(prompt, stop)      续写接口（官方 CaP 的原始提示词）
  score(prefix, candidates)   给一组候选文本打分：每个候选在模型看来的 log 概率之和（SayCan）
                              只有本地 vLLM 支持（需要提示词里每个 token 的概率）；云端 API 一般不提供

每次调用都会把 token、思考长度、费用和输入输出写进 evalkit 的 Episode（ep），方便回放。

DeepSeek 的 API key 从环境变量 DEEPSEEK_API_KEY 读取：
  export DEEPSEEK_API_KEY=sk-...
"""
import os
import time

from openai import OpenAI

CONFIGS = {
    "qwen": dict(
        base_url="http://localhost:8000/v1", completion_url="http://localhost:8000/v1",
        model="qwen3.5-9b", key_env=None, can_score=True,
        price=None,   # 本地模型不计费
    ),
    "deepseek": dict(
        base_url="https://api.deepseek.com", completion_url="https://api.deepseek.com/beta",
        model="deepseek-flash", key_env="DEEPSEEK_API_KEY", can_score=False,
        price=dict(hit=0.003, miss=0.15, out=0.6),   # 美元 / 百万 token（官网错峰价；高峰时段翻倍）
    ),
}


class LLM:
    def __init__(self, name, think=False, temperature=0.0):
        if name not in CONFIGS:
            raise ValueError(f"未知模型 {name}，可选：{list(CONFIGS)}")
        c = CONFIGS[name]
        self.name, self.cfg, self.think, self.temperature = name, c, think, temperature
        key = os.environ.get(c["key_env"], "") if c["key_env"] else "EMPTY"
        if c["key_env"] and not key:
            raise RuntimeError(f"请先设置环境变量 {c['key_env']}")
        self.client = OpenAI(base_url=c["base_url"], api_key=key, timeout=300, max_retries=3)
        self.comp_client = OpenAI(base_url=c["completion_url"], api_key=key, timeout=300, max_retries=3)
        self.model = c["model"]
        self.can_score = c["can_score"]

    def ping(self):
        """开跑前检查模型服务能不能连上；连不上会抛出 openai 的连接 / 认证异常"""
        self.client.models.list()

    @property
    def tag(self):
        return self.name + ("_think" if self.think else "")

    # ------------------------------------------------------------ 内部：记账
    def _cost(self, usage):
        p = self.cfg["price"]
        if not p or usage is None:
            return 0.0
        hit = getattr(usage, "prompt_cache_hit_tokens", None)
        miss = getattr(usage, "prompt_cache_miss_tokens", None)
        if hit is None or miss is None:
            hit, miss = 0, usage.prompt_tokens
        return (hit * p["hit"] + miss * p["miss"] + usage.completion_tokens * p["out"]) / 1e6

    def _thinking_args(self):
        if self.name == "qwen":
            return {"chat_template_kwargs": {"enable_thinking": self.think}}
        return {"thinking": {"type": "enabled" if self.think else "disabled"}}

    # ------------------------------------------------------------ 对话
    def chat(self, messages, ep=None, who="llm", max_tokens=2048):
        t0 = time.time()
        kw = dict(model=self.model, messages=messages, max_tokens=max_tokens, extra_body=self._thinking_args())
        if not (self.name == "deepseek" and self.think):   # DeepSeek 思考模式下 temperature 无效
            kw["temperature"] = self.temperature
        resp = self.client.chat.completions.create(**kw)
        msg = resp.choices[0].message
        text = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        if ep is not None:
            ep.add_usage(resp, reasoning_chars=len(reasoning), usd=self._cost(resp.usage))
            last = messages[-1]["content"] if messages else ""
            ep.log("llm", who=who, seconds=round(time.time() - t0, 2), in_tok=resp.usage.prompt_tokens,
                   out_tok=resp.usage.completion_tokens, think_chars=len(reasoning),
                   input=last if isinstance(last, str) else str(last), output=text)
        return text

    # ------------------------------------------------------------ 续写
    def complete(self, prompt, stop=None, max_tokens=512, ep=None, who="llm"):
        t0 = time.time()
        resp = self.comp_client.completions.create(model=self.model, prompt=prompt, stop=stop,
                                                   max_tokens=max_tokens, temperature=self.temperature)
        text = resp.choices[0].text
        if ep is not None:
            ep.add_usage(resp, usd=self._cost(resp.usage))
            ep.log("llm", who=who, seconds=round(time.time() - t0, 2), in_tok=resp.usage.prompt_tokens,
                   out_tok=resp.usage.completion_tokens, input=prompt[-1500:], output=text)
        return text

    # ------------------------------------------------------------ 打分（SayCan）
    def score(self, prefix, candidates, ep=None, who="saycan"):
        """返回每个候选在 prefix 之后出现的 log 概率之和。
        做法：把 prefix + 候选 一起发给续写接口，echo=True 会把提示词里每个 token 的 log 概率也返回；
        用 text_offset 找出属于候选的那些 token，把它们的 log 概率加起来。"""
        if not self.can_score:
            raise RuntimeError(f"{self.name} 不提供提示词的 token 概率，无法做 SayCan 打分")
        t0 = time.time()
        prompts = [prefix + c for c in candidates]
        resp = self.comp_client.completions.create(model=self.model, prompt=prompts, max_tokens=1,
                                                   temperature=0, echo=True, logprobs=1)
        scores = [None] * len(candidates)
        for ch in resp.choices:
            i = ch.index
            lp = ch.logprobs
            start, end = len(prefix), len(prompts[i])
            total = 0.0
            for tok_lp, off in zip(lp.token_logprobs, lp.text_offset):
                if tok_lp is not None and start <= off < end:
                    total += tok_lp
            scores[i] = total
        if ep is not None:
            ep.add_usage(resp)
            ep.log("llm", who=who, seconds=round(time.time() - t0, 2), in_tok=resp.usage.prompt_tokens,
                   out_tok=resp.usage.completion_tokens, n_candidates=len(candidates),
                   output="; ".join(f"{c.strip()}={s:.2f}" for c, s in
                                    sorted(zip(candidates, scores), key=lambda x: -x[1])[:5]))
        return scores
