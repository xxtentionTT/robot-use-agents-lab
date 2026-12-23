#!/usr/bin/env python3
"""
evalkit v2 —— 所有阶段共用的评测记录与统计工具（只依赖 Python 标准库）

v2 新增（阶段 0 的 seed 18 告诉我们：只记录结果，看不到失败原因）：
  - 过程记录（trace）：每个回合里每一次 LLM 调用、每一个动作及其结果，按时间顺序记下来，
    存在 xxx.trace.jsonl 里（和结果文件分开，结果文件保持小巧）
  - show 命令：像看回放一样逐步查看任意一个回合
  - 记录每次调用的思考长度、API 费用
  - summary 可以按任务类别（task_id 的第一个字母）汇总

记录（在代码里）：
    log = EpisodeLogger("runs/x.jsonl", condition="cap_qwen", model="qwen3.5-9b")
    with log.episode(task_id="A1", seed=0, instruction="...") as ep:
        ep.add_usage(resp, reasoning_chars=..., usd=...)   # 每次 LLM 调用后
        ep.log("llm", who="planner", output="...")         # 往过程记录里加一条
        ep.log("action", obj="red block", target="red bowl", result="success: ...")
        ep.success = True / False;  ep.failure_type = "..."

命令行：
    python evalkit.py summary runs/stage1/*.jsonl [--by-cat] [--by-task] [--price IN OUT]
    python evalkit.py compare A.jsonl B.jsonl
    python evalkit.py show runs/stage1/im_qwen.jsonl --task B1 --seed 0     # 回放一个回合
    python evalkit.py show runs/stage1/im_qwen.jsonl --failed                # 列出所有失败的回合
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime


# ============================================================ 记录
@dataclass
class Episode:
    condition: str
    model: str
    task_id: str
    seed: int
    instruction: str = ""
    success: bool = False
    failure_type: str | None = None
    steps: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_chars: int = 0
    usd: float = 0.0
    wall_time_s: float = 0.0
    started_at: str = ""
    extra: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)

    def add_usage(self, resp, reasoning_chars=0, usd=0.0):
        """传入 OpenAI 风格的返回对象，累计调用次数、token、思考长度和费用。"""
        self.llm_calls += 1
        u = getattr(resp, "usage", None)
        if u is not None:
            self.prompt_tokens += getattr(u, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(u, "completion_tokens", 0) or 0
        self.reasoning_chars += reasoning_chars or 0
        self.usd += usd or 0.0

    def log(self, kind, **kw):
        """往过程记录里加一条（kind：llm / action / note / error）"""
        self.trace.append({"t": round(time.time() - self._t0, 2) if hasattr(self, "_t0") else None,
                           "kind": kind, **kw})


class EpisodeLogger:
    # 这些异常属于基础设施故障（服务没开、网络断了、key 不对），不是"模型做错了"：
    # 不记录这一回合，直接抛出，让整个实验停下来。修好后重跑同一条命令即可从这里继续。
    fatal = ()

    def __init__(self, path, condition, model="", **meta):
        self.path = path
        self.trace_path = path[:-6] + ".trace.jsonl" if path.endswith(".jsonl") else path + ".trace"
        self.condition = condition
        self.model = model
        self.meta = meta
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._done = set()
        if os.path.exists(path):
            for r in load_jsonl(path):
                self._done.add((r["task_id"], r["seed"]))
            if self._done:
                print(f"[evalkit] {path} 里已有 {len(self._done)} 个回合，运行时会跳过它们")

    def done(self, task_id, seed):
        return (str(task_id), int(seed)) in self._done

    @contextmanager
    def episode(self, task_id, seed, instruction="", **extra):
        ep = Episode(condition=self.condition, model=self.model, task_id=str(task_id), seed=int(seed),
                     instruction=instruction, extra={**self.meta, **extra},
                     started_at=datetime.now().isoformat(timespec="seconds"))
        ep._t0 = time.time()
        interrupted = False
        try:
            yield ep
        except KeyboardInterrupt:
            interrupted = True  # Ctrl+C：这一回合不记录，下次会重跑它
            raise
        except self.fatal:
            interrupted = True  # 基础设施故障：同样不记录，直接停下
            raise
        except Exception as e:  # 代码出错：记为失败并继续下一个回合
            ep.success = False
            ep.failure_type = ep.failure_type or f"exception:{type(e).__name__}"
            tb = traceback.format_exc(limit=5)
            ep.log("error", message=f"{type(e).__name__}: {e}", traceback=tb)
            print(f"[evalkit] {task_id} seed={seed} 出错：{e!r}（已记为失败，继续）", file=sys.stderr)
        finally:
            if not interrupted:
                ep.wall_time_s = round(time.time() - ep._t0, 3)
                ep.usd = round(ep.usd, 6)
                rec = asdict(ep)
                trace = rec.pop("trace")
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                with open(self.trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"condition": ep.condition, "task_id": ep.task_id, "seed": ep.seed,
                                        "instruction": ep.instruction, "success": ep.success,
                                        "failure_type": ep.failure_type, "trace": trace},
                                       ensure_ascii=False, default=str) + "\n")
                self._done.add((ep.task_id, ep.seed))


def load_jsonl(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows[(r.get("condition"), r["task_id"], r["seed"])] = r  # 重复的回合只保留最后一次
    return list(rows.values())


# ============================================================ 统计（全部是精确公式，不依赖 scipy）
def wilson(k, n, z=1.959963984540054):
    """成功率的 Wilson 95% 置信区间。"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def fisher_exact(a, b, c, d):
    """2×2 表 [[a, b], [c, d]] 的双侧 Fisher 精确检验 p 值（不配对）。"""
    r1, n, c1 = a + b, a + b + c + d, a + c
    if n == 0:
        return 1.0
    denom = math.comb(n, r1)

    def prob(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / denom

    p_obs = prob(a)
    lo, hi = max(0, r1 - (n - c1)), min(r1, c1)
    return min(1.0, sum(p for x in range(lo, hi + 1) if (p := prob(x)) <= p_obs * (1 + 1e-7)))


def mcnemar_exact(b, c):
    """配对数据的 McNemar 精确检验。b = 只有 A 成功的配对数，c = 只有 B 成功的配对数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ============================================================ 命令行
def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _summarize(rows, price=None):
    n = len(rows)
    k = sum(bool(r["success"]) for r in rows)
    lo, hi = wilson(k, n)
    pt = [r["prompt_tokens"] for r in rows]
    ct = [r["completion_tokens"] for r in rows]
    if price:
        usd = _mean([(a * price[0] + b * price[1]) / 1e6 for a, b in zip(pt, ct)])
    else:
        usd = _mean([r.get("usd", 0.0) for r in rows])
    return {
        "n": n, "k": k, "rate": k / n if n else float("nan"), "lo": lo, "hi": hi,
        "calls": _mean([r["llm_calls"] for r in rows]),
        "steps": _mean([r["steps"] for r in rows]),
        "in_tok": _mean(pt), "out_tok": _mean(ct),
        "think": _mean([r.get("reasoning_chars", 0) for r in rows]),
        "time": _mean([r["wall_time_s"] for r in rows]),
        "usd": usd,
        "fails": Counter(r["failure_type"] or "?" for r in rows if not r["success"]).most_common(3),
    }


def _print_table(groups, price=None, show_fails=True):
    head = (f"{'条件':<24}{'成功/总数':>9}{'成功率':>8}{'95% 置信区间':>17}{'LLM调用':>8}{'动作':>6}"
            f"{'输入tok':>9}{'输出tok':>8}{'思考字':>7}{'耗时s':>7}{'美元/回合':>10}")
    print(head)
    print("-" * (len(head) + 14))
    for name, rows in groups:
        s = _summarize(rows, price)
        print(f"{name:<24}{s['k']:>4}/{s['n']:<4}{s['rate']*100:>7.1f}%"
              f"   [{s['lo']*100:5.1f}%, {s['hi']*100:5.1f}%]"
              f"{s['calls']:>8.1f}{s['steps']:>6.1f}{s['in_tok']:>9.0f}{s['out_tok']:>8.0f}"
              f"{s['think']:>7.0f}{s['time']:>7.1f}{s['usd']:>10.5f}")
        if show_fails and s["fails"]:
            print(f"{'':<24}  主要失败类型：" + "，".join(f"{t} ×{c}" for t, c in s["fails"]))


def cmd_summary(args):
    rows = []
    for p in args.files:
        if not p.endswith(".trace.jsonl"):
            rows += load_jsonl(p)
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    _print_table(sorted(by_cond.items()), args.price)
    if args.by_cat:
        cats = sorted({r["task_id"][0] for r in rows})
        print("\n== 按类别的成功率 ==")
        print(f"{'条件':<24}" + "".join(f"{c:>18}" for c in cats))
        for cond, rs in sorted(by_cond.items()):
            cells = []
            for c in cats:
                sub = [r for r in rs if r["task_id"][0] == c]
                k = sum(r["success"] for r in sub)
                cells.append(f"{k:>3}/{len(sub):<3}({k/len(sub)*100:5.1f}%)" if sub else f"{'—':>18}")
            print(f"{cond:<24}" + "".join(f"{x:>18}" for x in cells))
    if args.by_task:
        for cond, rs in sorted(by_cond.items()):
            print(f"\n== {cond}：按任务 ==")
            by_task = defaultdict(list)
            for r in rs:
                by_task[r["task_id"]].append(r)
            _print_table(sorted(by_task.items()), args.price)


def cmd_compare(args):
    A, B = load_jsonl(args.a), load_jsonl(args.b)
    if args.cats:   # 只比较某几类任务（task_id 的第一个字母）
        A = [r for r in A if r["task_id"][0] in args.cats]
        B = [r for r in B if r["task_id"][0] in args.cats]
        print(f"只比较 {''.join(args.cats)} 类任务")
    for name, rows in (("A", A), ("B", B)):
        conds = {r["condition"] for r in rows}
        if len(conds) != 1:
            sys.exit(f"文件 {name} 里有多个条件 {conds}，compare 要求每个文件只有一个条件")
    na, nb = A[0]["condition"], B[0]["condition"]
    print(f"A = {na}   ({args.a})\nB = {nb}   ({args.b})\n")
    _print_table([(na, A), (nb, B)], args.price)

    ka, kb = sum(r["success"] for r in A), sum(r["success"] for r in B)
    p_f = fisher_exact(ka, len(A) - ka, kb, len(B) - kb)
    ia = {(r["task_id"], r["seed"]): bool(r["success"]) for r in A}
    ib = {(r["task_id"], r["seed"]): bool(r["success"]) for r in B}
    keys = sorted(ia.keys() & ib.keys())
    both = sum(ia[k] and ib[k] for k in keys)
    neither = sum(not ia[k] and not ib[k] for k in keys)
    b = sum(ia[k] and not ib[k] for k in keys)
    c = sum(not ia[k] and ib[k] for k in keys)
    print(f"\n配对：两边都有的 (task, seed) 共 {len(keys)} 个")
    print(f"  都成功 {both}   都失败 {neither}   只有 A 成功 {b}   只有 B 成功 {c}")
    if keys:
        print(f"  McNemar 精确检验（配对）p = {mcnemar_exact(b, c):.4g}   ← 首选")
    print(f"  Fisher 精确检验（不配对）p = {p_f:.4g}")
    if b + c < 6:
        print("  注意：结果不一致的配对少于 6 个，McNemar 检验几乎不可能显著，需要更多回合才能下结论")
    if keys:
        only_a = [f"{t}/s{s}" for (t, s) in keys if ia[(t, s)] and not ib[(t, s)]]
        only_b = [f"{t}/s{s}" for (t, s) in keys if ib[(t, s)] and not ia[(t, s)]]
        if only_a:
            print(f"  只有 A 成功的：{', '.join(only_a)}")
        if only_b:
            print(f"  只有 B 成功的：{', '.join(only_b)}")


def cmd_show(args):
    path = args.file[:-6] + ".trace.jsonl" if args.file.endswith(".jsonl") and not args.file.endswith(
        ".trace.jsonl") else args.file
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    if args.failed:
        for r in recs:
            if not r["success"]:
                print(f"{r['task_id']:<5} seed={r['seed']:<3} {r['failure_type'] or '':<24} {r['instruction']}")
        return
    sel = [r for r in recs if (args.task is None or r["task_id"] == args.task)
           and (args.seed is None or r["seed"] == args.seed)]
    if not sel:
        sys.exit("没有找到对应的回合")
    r = sel[-1]
    print(f"{r['condition']}  {r['task_id']} seed={r['seed']}  → {'成功' if r['success'] else '失败'}"
          f"{'（' + r['failure_type'] + '）' if r['failure_type'] else ''}\n指令：{r['instruction']}\n")
    w = args.width
    for e in r["trace"]:
        t = f"[{e.get('t', ''):>6}s]" if e.get("t") is not None else ""
        k = e["kind"]
        body = {kk: vv for kk, vv in e.items() if kk not in ("t", "kind")}
        if k == "action":
            print(f"{t} 🦾 动作 {body.get('obj')} → {body.get('target')}：{body.get('result')}")
        elif k == "llm":
            out = str(body.pop("output", ""))
            meta = "  ".join(f"{a}={b}" for a, b in body.items() if a != "input")
            print(f"{t} 🧠 LLM {meta}")
            if args.input and body.get("input"):
                print("      输入（末尾）：" + str(body["input"])[-w:].replace("\n", "\n      "))
            print("      输出：" + (out[:w] + (" …" if len(out) > w else "")).replace("\n", "\n      "))
        else:
            print(f"{t} 📝 {k}：" + json.dumps(body, ensure_ascii=False)[:w])


def main():
    ap = argparse.ArgumentParser(description="evalkit：评测记录汇总、比较与回放")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary", help="汇总一个或多个 JSONL 文件")
    s.add_argument("files", nargs="+")
    s.add_argument("--by-task", action="store_true")
    s.add_argument("--by-cat", action="store_true", help="按任务类别（task_id 第一个字母）汇总成功率")
    s.add_argument("--price", nargs=2, type=float, metavar=("IN", "OUT"), help="美元 / 百万 token（不填则用记录的费用）")
    s.set_defaults(func=cmd_summary)
    c = sub.add_parser("compare", help="比较两个条件（每个文件一个条件）")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--price", nargs=2, type=float, metavar=("IN", "OUT"))
    c.add_argument("--cats", nargs="+", help="只比较这几类任务，比如 --cats C 或 --cats B D")
    c.set_defaults(func=cmd_compare)
    sh = sub.add_parser("show", help="回放一个回合的过程")
    sh.add_argument("file")
    sh.add_argument("--task")
    sh.add_argument("--seed", type=int)
    sh.add_argument("--failed", action="store_true", help="列出所有失败的回合")
    sh.add_argument("--input", action="store_true", help="同时显示每次 LLM 调用的输入末尾")
    sh.add_argument("--width", type=int, default=600)
    sh.set_defaults(func=cmd_show)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
