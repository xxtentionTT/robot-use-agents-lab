#!/usr/bin/env python3
"""
阶段 1 的五种方法。它们用同一个技能（bench.put_first_on_second）、看到同样的初始场景，
唯一的区别是"LLM 怎么和机器人对接"：

  plan          Zero-Shot Planner（Huang 2022）：一次写出完整计划，开环执行，不看结果
  saycan        SayCan（Ahn 2022）：每一步给所有候选技能打分（LLM 概率 × 可行性），选最高的；只看到动作历史
  im            Inner Monologue（Huang 2022）：每一步生成下一个动作，执行后把结果和最新场景用文字反馈回去
  cap           Code as Policies（Liang 2022）：一次写出 Python 代码，代码里可以查询位置、做计算、检查返回值
  cap_official  官方 CaP 原样（原始提示词 + LMP 层级 + fgen 现场生成函数），只是技能换成了我们的

每个方法的签名都是 run(bench, llm, ep)，执行完由外面统一判定成功与否。
"""
import json
import re
import signal
import sys
import types

import numpy as np

from bench import COORD_NOTE, LOCATIONS, SkillError

SKILLS_DOC = (
    "You control a robot arm with a gripper above a tabletop with blocks and bowls.\n"
    "The only action is put(obj, target): pick up the block `obj` and place it on/in `target`.\n"
    "- obj must be a block. Bowls are fixed to the table and cannot be moved.\n"
    "- target can be a block, a bowl, or a named location.\n"
    "- You cannot pick up a block that has another block on top of it, "
    "and you cannot place anything onto a block that has something on top of it.\n"
    "- Placing a block where another block already is will stack it on top.\n" + COORD_NOTE
)


def do_put(bench, ep, obj, target):
    """所有方法执行动作都经过这里：调用技能并写进过程记录"""
    res = bench.put_first_on_second(obj, target)
    tgt = target if isinstance(target, str) else [round(float(v), 3) for v in np.asarray(target).reshape(-1)[:2]]
    ep.log("action", obj=obj, target=tgt, result=res["msg"])
    return res


def _finish(ep, bench, reason=None):
    """方法自己结束时调用：记下它为什么结束"""
    ep.extra["end_reason"] = reason


# ================================================================ 1. Zero-Shot Planner（开环计划）
def run_plan(bench, llm, ep):
    system = SKILLS_DOC + (
        "\n\nWrite the COMPLETE plan up front. It will be executed open-loop: you will not see any results. "
        'Reply with ONLY a JSON list, e.g. [{"obj": "red block", "target": "blue bowl"}, ...]')
    user = f"Scene:\n{bench.describe()}\n\nInstruction: {bench.task.instruction}"
    text = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], ep, who="planner")
    m = re.search(r"\[.*\]", text, re.S)
    try:
        plan = json.loads(m.group(0)) if m else None
        assert isinstance(plan, list)
    except Exception:
        ep.failure_type = "parse_error"
        return _finish(ep, bench, "parse_error")
    ep.log("note", plan=plan)
    bench.note("LLM plan: " + "; ".join(f"{st.get('obj')} -> {st.get('target')}" if isinstance(st, dict) else str(st)
                                      for st in plan))
    for step in plan:
        try:
            do_put(bench, ep, step.get("obj", ""), step.get("target", ""))
        except SkillError:
            ep.failure_type = "budget"
            return _finish(ep, bench, "budget")
        except Exception as e:   # 计划格式不对
            ep.log("error", message=str(e))
    _finish(ep, bench, "plan_finished")


# ================================================================ 2. SayCan（打分 × 可行性）
SAYCAN_FEWSHOT = """# A robot arm puts blocks on blocks, in bowls, or at named locations.
# It cannot pick up a block that has another block on top of it.
# {coord}

objects = ['blue block', 'red block', 'red bowl', 'blue bowl']
# scene: blue block at (x=0.10, y=-0.35); red block at (x=-0.12, y=-0.60); red bowl at (x=0.15, y=-0.65); blue bowl at (x=-0.20, y=-0.30)
# put the blocks in their matching bowls.
robot.put('blue block', 'blue bowl')
robot.put('red block', 'red bowl')
done()

objects = ['yellow block', 'green block', 'pink bowl']
# scene: yellow block at (x=0.05, y=-0.45); green block at (x=0.05, y=-0.45), the green block is on top of the yellow block; pink bowl at (x=-0.18, y=-0.70)
# put the yellow block in the pink bowl.
robot.put('green block', 'top right corner')
robot.put('yellow block', 'pink bowl')
done()

objects = ['red block', 'blue block', 'green block']
# scene: red block at (x=-0.10, y=-0.40); blue block at (x=0.18, y=-0.62); green block at (x=0.02, y=-0.55)
# put the block that is farthest to the right in the top left corner.
robot.put('blue block', 'top left corner')
done()
"""


def _scene_comment(bench):
    parts = []
    for o in bench.objects:
        x, y = bench.pos(o)
        s = f"{o} at (x={x:.2f}, y={y:.2f})"
        under = [t for t in bench.blocks + bench.bowls if t != o and o.endswith("block") and bench.on(o, t)]
        if under:
            s += f", the {o} is {'in' if under[0].endswith('bowl') else 'on top of'} the {under[0]}"
        parts.append(s)
    return "; ".join(parts)


def run_saycan(bench, llm, ep):
    prefix = SAYCAN_FEWSHOT.format(coord=COORD_NOTE) + (
        f"\nobjects = {bench.objects}\n# scene: {_scene_comment(bench)}\n# {bench.task.instruction}.\n")
    targets = bench.blocks + bench.bowls + list(LOCATIONS)
    while True:
        # 所有候选里，只给"可行"的打分（不可行的可行分为 0，乘起来也是 0）
        cands = ["done()"] + [f"robot.put('{o}', '{t}')" for o in bench.blocks for t in targets
                              if t != o and bench.feasible(o, t)]
        scores = llm.score(prefix, cands, ep)
        best = int(np.argmax(scores))
        choice = cands[best]
        ep.log("note", saycan_choice=choice, n_feasible=len(cands) - 1)
        bench.note(f"SayCan picks {choice}   (best of {len(cands)} feasible options)")
        if choice == "done()":
            return _finish(ep, bench, "done")
        o, t = re.match(r"robot\.put\('(.+)', '(.+)'\)", choice).groups()
        try:
            do_put(bench, ep, o, t)
        except SkillError:
            ep.failure_type = "budget"
            return _finish(ep, bench, "budget")
        prefix += choice + "\n"   # SayCan 只知道自己做过什么，不知道结果


# ================================================================ 3. Inner Monologue（语言反馈闭环）
_PUT_RE = re.compile(r"put\(\s*['\"]?([^,'\"\)]+?)['\"]?\s*,\s*['\"]?([^'\"\)]+?)['\"]?\s*\)")


def run_im(bench, llm, ep):
    system = SKILLS_DOC + (
        "\n\nAct one step at a time. Each time, reply with exactly one line: put(<obj>, <target>) or done(). "
        "After each action you will be told whether it succeeded and what the scene looks like now. "
        "If something went wrong, recover. Say done() only when the instruction is fully completed.")
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"Scene:\n{bench.describe()}\n\nInstruction: {bench.task.instruction}"}]
    bad = 0
    for _ in range(bench.max_actions + 6):
        text = llm.chat(msgs, ep, who="im")
        msgs.append({"role": "assistant", "content": text})
        bench.note("LLM: " + ((text.strip().splitlines() or [""])[-1])[:150])
        puts = _PUT_RE.findall(text)
        if not puts and "done()" in text:
            return _finish(ep, bench, "done")
        if not puts:
            bad += 1
            if bad >= 3:
                ep.failure_type = "parse_error"
                return _finish(ep, bench, "parse_error")
            msgs.append({"role": "user", "content": "I could not parse that. Reply with exactly one line: "
                                                    "put(<obj>, <target>) or done()."})
            continue
        o, t = puts[-1]
        try:
            res = do_put(bench, ep, o, t)
        except SkillError:
            ep.failure_type = "budget"
            return _finish(ep, bench, "budget")
        msgs.append({"role": "user", "content": f"Result: {res['msg']}\nScene now:\n{bench.describe()}"})
    ep.failure_type = "max_turns"
    _finish(ep, bench, "max_turns")


# ================================================================ 4. Code as Policies（写代码）
CAP_API = (
    "You write Python code that controls the robot. These are already available (do NOT import anything):\n"
    "  np                                   # numpy\n"
    "  get_obj_names() -> list[str]         # names of all objects in the scene\n"
    "  get_obj_pos(name) -> np.array([x, y])  # CURRENT position of an object or a named location\n"
    "  put_first_on_second(obj, target) -> bool  # target: object name, location name, or [x, y]; "
    "returns True if it succeeded\n"
    "  say(msg)                             # tell the user something\n"
)
CAP_EXAMPLES = [
    ("Scene:\n- red block at (x=0.12, y=-0.40)\n- blue block at (x=-0.15, y=-0.62)\n- red bowl at (x=-0.20, y=-0.30)\n"
     "- blue bowl at (x=0.20, y=-0.70)\nRelations: none\n\nInstruction: put the blocks in their matching bowls",
     "```python\nfor name in get_obj_names():\n    if name.endswith('block'):\n        bowl = name.replace('block', 'bowl')\n"
     "        if bowl in get_obj_names():\n            put_first_on_second(name, bowl)\n```"),
    ("Scene:\n- pink block at (x=0.05, y=-0.30)\n- gray block at (x=-0.18, y=-0.55)\n- cyan block at (x=0.20, y=-0.70)\n"
     "Relations: none\n\nInstruction: move the block closest to the robot base to the bottom right corner",
     "```python\nblocks = [n for n in get_obj_names() if n.endswith('block')]\n"
     "closest = min(blocks, key=lambda n: np.linalg.norm(get_obj_pos(n)))  # robot base is at (0, 0)\n"
     "say(f'moving the {closest}')\nput_first_on_second(closest, 'bottom right corner')\n```"),
]


CAP_CHECK_EXAMPLE = (
    "Scene:\n- orange block at (x=-0.10, y=-0.45)\n- gray block at (x=0.15, y=-0.60)\n- orange bowl at (x=0.20, y=-0.30)\n"
    "Relations: none\n\nInstruction: put the orange block in the orange bowl",
    "```python\n# actions can fail, so check the result and retry\nfor attempt in range(3):\n"
    "    if put_first_on_second('orange block', 'orange bowl'):\n        break\n"
    "    say('that did not work, trying again')\n```")


# 和 CAP_EXAMPLES 完全一样，只是第一个示例（"放进同色碗"）的代码里加上了检查返回值、失败就重试
CAP_EXAMPLES_RETRY = [
    (CAP_EXAMPLES[0][0],
     "```python\nfor name in get_obj_names():\n    if name.endswith('block'):\n        bowl = name.replace('block', 'bowl')\n"
     "        if bowl in get_obj_names():\n            for attempt in range(3):   # actions can fail: check and retry\n"
     "                if put_first_on_second(name, bowl):\n                    break\n```"),
    CAP_EXAMPLES[1],
]

# cap_lenient 去掉的无害 import（np 本来就已经提供）
_SAFE_IMPORT_RE = re.compile(r"^\s*(import\s+(numpy|math)(\s+as\s+\w+)?|from\s+(numpy|math)\s+import\s+[\w ,*]+)\s*$",
                             re.M)


class _Timeout(Exception):
    pass


def _exec_code(code, gvars, seconds=120, lenient=False):
    """模仿官方 exec_safe：不允许 import 和双下划线；再加一个超时，防止死循环。
    lenient=True：先去掉 import numpy / import math 这类无害的行（np 已经提供），其他规则不变"""
    if lenient:
        code = _SAFE_IMPORT_RE.sub("", code)
        if "math" in code and "math" not in gvars:
            import math
            gvars["math"] = math
    if "import" in code or "__" in code:
        raise PermissionError("code contains 'import' or '__'")

    def _alarm(*_):
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        exec(code, gvars)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _cap_api(bench, ep):
    return {
        "np": np,
        "get_obj_names": lambda: list(bench.objects),
        "get_obj_pos": lambda n: bench.pos(n.strip().lower().replace("the ", "", 1) if isinstance(n, str) else n),
        "put_first_on_second": lambda a, b: do_put(bench, ep, a, b)["ok"],
        "say": lambda m: (ep.log("note", say=str(m)), bench.note(f"robot says: {m}", "note")),
    }


def run_cap(bench, llm, ep, examples=None, lenient=False):
    system = SKILLS_DOC + "\n\n" + CAP_API + "\nReply with only the code, in one ```python block."
    msgs = [{"role": "system", "content": system}]
    for u, a in (examples or CAP_EXAMPLES):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": f"Scene:\n{bench.describe()}\n\nInstruction: {bench.task.instruction}"})
    text = llm.chat(msgs, ep, who="cap")
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    ep.log("note", code=code)
    bench.note("LLM code: " + " | ".join(l.strip() for l in code.strip().splitlines() if l.strip())[:400])
    if lenient and _SAFE_IMPORT_RE.search(code):
        ep.log("note", lenient="removed harmless import lines before executing")
        bench.note("harness removed harmless import lines", "note")
    try:
        _exec_code(code, _cap_api(bench, ep), lenient=lenient)
    except SkillError:
        ep.failure_type = "budget"
        return _finish(ep, bench, "budget")
    except PermissionError:
        ep.failure_type = "code_rejected"
        return _finish(ep, bench, "code_rejected")
    except _Timeout:
        ep.failure_type = "code_timeout"
        return _finish(ep, bench, "code_timeout")
    except Exception as e:
        ep.failure_type = f"code_error:{type(e).__name__}"
        ep.log("error", message=f"{type(e).__name__}: {e}")
        return _finish(ep, bench, "code_error")
    _finish(ep, bench, "code_finished")


# ================================================================ 5. 官方 CaP 原样（原始提示词 + LMP 层级 + fgen）
_OFFICIAL = {}          # 只导入一次官方 lmp
_CUR = {"llm": None, "ep": None}
_LMP_STACK = []


def _import_official():
    """和 cap_official_local.py 一样的转接头：只在 import lmp 的那一瞬间把 openai 换成假的"""
    if _OFFICIAL:
        return _OFFICIAL

    class _AttrDict(dict):
        def __getattr__(self, k):
            return self[k]

    def _create(prompt=None, stop=None, temperature=0, engine=None, max_tokens=256, **_):
        who = _LMP_STACK[-1] if _LMP_STACK else "?"
        text = _CUR["llm"].complete(prompt, stop=stop, max_tokens=max_tokens, ep=_CUR["ep"], who=who)
        return _AttrDict(choices=[_AttrDict(text=text)])

    import openai as _real
    fake = types.ModuleType("openai")
    fake.api_key = None
    fake.Completion = types.SimpleNamespace(create=_create)
    fake.Edit = types.SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(NotImplementedError("fix_bugs")))
    err = types.ModuleType("openai.error")
    err.RateLimitError, err.APIConnectionError = _real.RateLimitError, _real.APIConnectionError
    fake.error = err
    sys.modules["openai"], sys.modules["openai.error"] = fake, err
    try:
        import lmp as official_lmp
        from md_logger import MarkdownLogger
        from omegaconf import OmegaConf
        from sim import LMP_wrapper
    finally:
        sys.modules["openai"] = _real
        sys.modules.pop("openai.error", None)

    orig_call, orig_fgen = official_lmp.LMP.__call__, official_lmp.LMPFGen.create_f_from_sig

    def traced_call(self, query, context="", **kw):
        _LMP_STACK.append(getattr(self, "_name", "lmp"))
        try:
            return orig_call(self, query, context, **kw)
        finally:
            _LMP_STACK.pop()

    def traced_fgen(self, f_name, f_sig, *a, **kw):
        _LMP_STACK.append(f"fgen:{f_name}")
        try:
            return orig_fgen(self, f_name, f_sig, *a, **kw)
        finally:
            _LMP_STACK.pop()
    official_lmp.LMP.__call__ = traced_call
    official_lmp.LMPFGen.create_f_from_sig = traced_fgen
    _OFFICIAL.update(lmp=official_lmp, MarkdownLogger=MarkdownLogger, LMP_wrapper=LMP_wrapper,
                     cfg=OmegaConf.to_container(OmegaConf.load("cfg.yaml"), resolve=True))
    return _OFFICIAL


def run_cap_official(bench, llm, ep):
    import copy

    import shapely.affinity
    import shapely.geometry
    O = _import_official()
    _CUR.update(llm=llm, ep=ep)
    cfg = copy.deepcopy(O["cfg"])
    cfg["env"] = {"init_objs": list(bench.objects), "coords": cfg["tabletop_coords"]}
    wrapper = O["LMP_wrapper"](bench.env, cfg)
    md = O["MarkdownLogger"]()
    fixed = {"np": np}
    for mod in (shapely.geometry, shapely.affinity):
        fixed.update({n: getattr(mod, n) for n in getattr(mod, "__all__", [])})
    api = _cap_api(bench, ep)
    variable = {k: getattr(wrapper, k) for k in ["get_bbox", "get_color", "is_obj_visible", "denormalize_xy",
                                                  "get_corner_name", "get_side_name"]}
    variable.update(get_obj_pos=api["get_obj_pos"], get_obj_names=api["get_obj_names"],
                    put_first_on_second=api["put_first_on_second"], say=api["say"])
    L = O["lmp"]
    fgen = L.LMPFGen(cfg["lmps"]["fgen"], fixed, variable, md)
    variable.update({k: L.LMP(k, cfg["lmps"][k], fgen, fixed, variable, md)
                     for k in ["parse_obj_name", "parse_position", "parse_question", "transform_shape_pts"]})
    ui = L.LMP("tabletop_ui", cfg["lmps"]["tabletop_ui"], fgen, fixed, variable, md)
    try:
        ui(bench.task.instruction, f"objects = {bench.objects}")
    except SkillError:
        ep.failure_type = "budget"
        return _finish(ep, bench, "budget")
    except Exception as e:
        ep.failure_type = f"code_error:{type(e).__name__}"
        ep.log("error", message=f"{type(e).__name__}: {e}")
        return _finish(ep, bench, "code_error")
    finally:
        ep.log("note", generated=md.get_log()[-3000:])
    _finish(ep, bench, "code_finished")


def run_cap_check(bench, llm, ep):
    """和 CaP 完全一样，只是示例里多了一个"检查返回值、失败就重试"的写法"""
    return run_cap(bench, llm, ep, examples=CAP_EXAMPLES + [CAP_CHECK_EXAMPLE])


def run_cap_check2(bench, llm, ep):
    """重试写进和指令最像的那个示例（验证"示例像检索"的假设）"""
    return run_cap(bench, llm, ep, examples=CAP_EXAMPLES_RETRY)


def run_cap_lenient(bench, llm, ep):
    """提示词和 CaP 完全一样，只是执行框架去掉无害的 import 行（验证"安全检查误伤"的假设）"""
    return run_cap(bench, llm, ep, lenient=True)


METHODS = {"plan": run_plan, "saycan": run_saycan, "im": run_im, "cap": run_cap, "cap_check": run_cap_check,
           "cap_check2": run_cap_check2, "cap_lenient": run_cap_lenient, "cap_official": run_cap_official}
