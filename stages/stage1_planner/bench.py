#!/usr/bin/env python3
"""
阶段 1 的实验框架：在官方 Code as Policies 桌面仿真上，给所有方法提供
  同一组技能、同一套任务、同一个成功判定、同一种失败注入。
所有方法之间唯一的区别是"LLM 怎么和机器人对接"。

设计要点（来自步骤 1.2 的观察）：
  1. 技能自带前提检查：上面压着东西的方块不能抓、上面有东西的方块不能当目标、碗是固定的不能动。
     违反时技能直接拒绝并返回原因（不移动任何东西）。这相当于"机器人自己知道的可行性"，
     SayCan 的可行分、Inner Monologue 的反馈、CaP 代码里的返回值，都来自这里。
  2. 每个抓放阶段都有步数上限：官方 step() 里是 while 循环，目标够不到时会永远卡住。
  3. 成功判定只看仿真里的真实状态，不看 LLM 说了什么、代码有没有报错。
  4. 失败注入（D 类任务）：抓放之后以一定概率把方块"掉"到桌上随机位置。

必须在 cap 目录里 import（官方代码用相对路径加载模型）：
  cd ~/agent_ws/stage1/cap && python ../xxx.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from consts import BOUNDS, CORNER_POS  # noqa: E402
from sim import PickPlaceEnv  # noqa: E402
from viz import Recorder  # noqa: E402

LOCATIONS = {k: np.array(v[:2], dtype=np.float32) for k, v in CORNER_POS.items()}  # 9 个有名字的位置
BLOCK_ON_BLOCK = 0.04   # 官方 on_top_of 的阈值
IN_BOWL = 0.06
AT_LOCATION = 0.06
MAX_LOOP = 3000         # 每个运动阶段最多仿真这么多步（正常一个阶段几百步）

COORD_NOTE = (
    "Coordinates are in meters. x goes from -0.3 (left) to 0.3 (right). "
    "y goes from -0.8 (bottom, near the camera) to -0.2 (top, near the robot base). "
    "Named locations: " + ", ".join(f"{k} ({v[0]:.2f}, {v[1]:.2f})" for k, v in LOCATIONS.items()) + "."
)


class SkillError(Exception):
    pass


class TabletopBench:
    def __init__(self, render=False):
        self.env = PickPlaceEnv(render=render, high_res=True)
        self.render = render
        self.task = None
        self.ctx = {}
        self.n_actions = 0
        self.max_actions = 10
        self.fail_rng = None
        self.fail_prob = 0.0
        self.history = []   # 每次技能调用的记录 (动作, 结果)
        self.rec = Recorder()   # 字幕事件 + 关键帧（可视化用）

    # ------------------------------------------------------------ 场景
    def reset(self, task, seed):
        """摆场景并做任务自己的预设（比如先叠好几个方块）。如果随机布局一开始就满足目标，换一个布局。"""
        self.task = task
        for attempt in range(20):
            np.random.seed(seed * 1000 + attempt)
            self.env.reset(task.objects)
            for top, bottom in task.prestack:      # 预设：把 top 叠到 bottom 上
                self._teleport(top, np.r_[self.pos(bottom), self.z(bottom) + 0.04])
            self._settle(200)
            self.ctx = task.setup(self) if task.setup else {}
            if not task.goal(self, self.ctx):
                break
        self.n_actions = 0
        self.max_actions = task.max_actions
        self.history = []
        self.fail_prob = task.fail_prob
        self.drop_first = task.drop_first
        self.n_placements = 0
        self.fail_rng = np.random.RandomState(seed + 12345)   # 同一个 seed 下，第 k 次动作遇到的失败对所有方法都一样
        if self.render:
            self.env.cache_video = []
        self.rec.reset(self.env)
        self.rec.snapshot("start", "note")
        return self

    def _teleport(self, name, xyz):
        oid = self.env.obj_name_to_id[name]
        self.env._p.resetBasePositionAndOrientation(oid, [float(v) for v in xyz], [0, 0, 0, 1])
        self.env._p.resetBaseVelocity(oid, [0, 0, 0], [0, 0, 0])

    def _settle(self, n):
        for _ in range(n):
            self.env.step_sim_and_render()

    # ------------------------------------------------------------ 状态查询
    @property
    def objects(self):
        return list(self.task.objects)

    @property
    def blocks(self):
        return [o for o in self.task.objects if o.endswith("block")]

    @property
    def bowls(self):
        return [o for o in self.task.objects if o.endswith("bowl")]

    def pos(self, name):
        """物体或有名字的位置的 xy 坐标"""
        if name in LOCATIONS:
            return LOCATIONS[name].copy()
        return np.asarray(self.env.get_obj_pos(name), dtype=np.float32)[:2]

    def z(self, name):
        return float(self.env.get_obj_pos(name)[2])

    def on(self, a, b):
        """a 在 b 上（b 可以是方块、碗或位置名）"""
        d = float(np.linalg.norm(self.pos(a) - self.pos(b)))
        if b in LOCATIONS:
            return d < AT_LOCATION
        if b.endswith("bowl"):
            return d < IN_BOWL and self.z(a) > self.z(b)
        return d < BLOCK_ON_BLOCK and self.z(a) > self.z(b) + 0.02

    def on_top_of_it(self, name):
        """压在 name 上面的方块"""
        return [b for b in self.blocks if b != name and self.on(b, name)]

    def describe(self):
        """给 LLM 看的场景描述：坐标 + 关系"""
        lines = []
        for o in self.objects:
            x, y = self.pos(o)
            lines.append(f"- {o} at (x={x:.2f}, y={y:.2f})")
        rel = []
        for b in self.blocks:
            for t in self.blocks + self.bowls:
                if t != b and self.on(b, t):
                    rel.append(f"- the {b} is {'in' if t.endswith('bowl') else 'on top of'} the {t}")
        return "\n".join(lines) + ("\nRelations:\n" + "\n".join(rel) if rel else "\nRelations: none (all blocks are directly on the table)")

    # ------------------------------------------------------------ 可行性（SayCan 的"可行分"就是它）
    def check(self, obj, target):
        """返回 None 表示可以做，否则返回不能做的原因。target=None 表示目标是一个坐标（不检查目标）"""
        if obj not in self.task.objects:
            return f"there is no object called '{obj}'"
        if obj.endswith("bowl"):
            return "bowls are fixed to the table and cannot be moved"
        if target is not None and target not in self.task.objects and target not in LOCATIONS:
            return f"unknown target '{target}'"
        if target == obj:
            return "cannot put an object on itself"
        above = self.on_top_of_it(obj)
        if above:
            return f"cannot pick up the {obj} because the {above[0]} is on top of it"
        if target is not None and target.endswith("block"):
            above_t = self.on_top_of_it(target)
            if above_t:
                return f"cannot put anything on the {target} because the {above_t[0]} is on top of it"
        return None

    def feasible(self, obj, target):
        return self.check(obj, target) is None

    # ------------------------------------------------------------ 技能
    def put_first_on_second(self, obj, target):
        """所有方法共用的唯一技能。target 可以是物体名、位置名，或 [x, y] 坐标。返回 dict：ok、msg。"""
        obj = _norm(obj)
        xy_target = not isinstance(target, str)
        if xy_target:
            target_xy = np.asarray(target, dtype=np.float32).reshape(-1)[:2]
            target = f"({target_xy[0]:.2f}, {target_xy[1]:.2f})"
        else:
            target = _norm(target)
        if self.n_actions >= self.max_actions:
            raise SkillError(f"action budget of {self.max_actions} exhausted")
        self.n_actions += 1
        self.rec.caption(f"put({obj}, {target})", "action")
        why = self.check(obj, None if xy_target else target)
        if why:
            res = {"ok": False, "msg": f"refused: {why}"}
            self.history.append(((obj, target), res))
            self.rec.caption(res["msg"], "refused")
            self.rec.snapshot(f"put({obj}, {target}) -> {res['msg']}", "refused")
            return res
        pick = self.pos(obj)
        place = np.clip(target_xy if xy_target else self.pos(target), [BOUNDS[0, 0] + 0.02, BOUNDS[1, 0] + 0.02],
                        [BOUNDS[0, 1] - 0.02, BOUNDS[1, 1] - 0.02])
        reached = self._pick_place(pick, place, pick_z=max(0.025, self.z(obj) + 0.005))
        # 失败注入：以一定概率把方块掉到桌上随机位置
        dropped = False
        u = self.fail_rng.rand()   # 每次都抽一个数，保证同一 seed 下第 k 次放置面对的运气对所有方法都一样
        forced = self.drop_first and self.n_placements == 0
        self.n_placements += 1
        if self.fail_prob > 0 and (forced or u < self.fail_prob):
            self._teleport(obj, np.r_[self._free_spot(), 0.03])
            self._settle(150)
            dropped = True
        x, y = self.pos(obj)
        # 放到坐标上时，用"离这个点 6cm 以内"判定成功；否则用 on()
        arrived = (float(np.linalg.norm(self.pos(obj) - place)) < AT_LOCATION) if xy_target else self.on(obj, target)
        if arrived:
            res = {"ok": True, "msg": f"success: the {obj} is now on the {target}"}
        elif dropped:
            res = {"ok": False, "msg": f"failed: the {obj} slipped and fell onto the table at (x={x:.2f}, y={y:.2f})"}
        else:
            res = {"ok": False, "msg": f"failed: the {obj} ended up at (x={x:.2f}, y={y:.2f}), not on the {target}"
                   + ("" if reached else " (the arm could not reach the target)")}
        self.history.append(((obj, target), res))
        kind = "ok" if res["ok"] else "fail"
        self.rec.caption(res["msg"], kind)
        self.rec.snapshot(f"put({obj}, {target}) -> {res['msg']}", kind)
        return res

    def _free_spot(self):
        for _ in range(200):
            xy = np.array([self.fail_rng.uniform(BOUNDS[0, 0] + 0.08, BOUNDS[0, 1] - 0.08),
                           self.fail_rng.uniform(BOUNDS[1, 0] + 0.08, BOUNDS[1, 1] - 0.08)], dtype=np.float32)
            if all(np.linalg.norm(xy - self.pos(o)) > 0.1 for o in self.objects):
                return xy
        return xy

    def _move(self, xyz, tol=0.01):
        """移动到目标位置，最多 MAX_LOOP 步（官方代码这里没有上限）"""
        ee = self.env.get_ee_pos()
        for _ in range(MAX_LOOP):
            if np.linalg.norm(xyz - ee) <= tol:
                return True
            self.env.movep(xyz)
            self.env.step_sim_and_render()
            ee = self.env.get_ee_pos()
        return False

    def _pick_place(self, pick_xy, place_xy, pick_z=0.025):
        """照抄官方 PickPlaceEnv.step 的动作序列，改了两处：
        1. 每个阶段加了步数上限（官方是无上限的 while 循环，目标够不到时会卡死）
        2. 抓取高度跟着物体走（官方固定 0.025 m，即桌面上方块的中心高度；
           去抓叠在上层的方块时，夹爪会降到下层，夹住的是下面那块，连同上面的一起搬走）"""
        env = self.env
        hover = np.float32([pick_xy[0], pick_xy[1], 0.2])
        pick = np.float32([pick_xy[0], pick_xy[1], pick_z])
        place = np.float32([place_xy[0], place_xy[1], 0.15])
        ok = self._move(hover) and self._move(pick)
        env.gripper.activate()
        for _ in range(240):
            env.step_sim_and_render()
        ok = self._move(hover) and ok
        for _ in range(50):
            env.step_sim_and_render()
        ok = self._move(place) and ok
        for _ in range(200):                              # 慢慢往下放，直到接触或高度到 3cm
            if env.gripper.detect_contact() or place[2] <= 0.03:
                break
            place[2] -= 0.001
            env.movep(place)
            for _ in range(3):
                env.step_sim_and_render()
        env.gripper.release()
        for _ in range(240):
            env.step_sim_and_render()
        place[2] = 0.2
        self._move(place)
        self._move(np.float32([0, -0.5, 0.2]))
        return ok

    def done(self):
        self.history.append((("done",), {"ok": True, "msg": "done"}))
        self.rec.caption("done()", "llm")

    def note(self, text, kind="llm"):
        """方法往视频字幕里加一条（比如 LLM 的输出）"""
        self.rec.caption(text, kind)

    def success(self):
        return bool(self.task.goal(self, self.ctx))


def _norm(name):
    """容错：'the red block' / 'red_block' / 'Red Block' → 'red block'"""
    if not isinstance(name, str):
        return name
    n = name.strip().lower().replace("_", " ")
    if n.startswith("the "):
        n = n[4:]
    return n.rstrip(".")


# ================================================================ 任务集
class Task:
    def __init__(self, tid, category, instruction, objects, goal, setup=None, prestack=(), optimal=1,
                 fail_prob=0.0, drop_first=False):
        self.id, self.category, self.instruction = tid, category, instruction
        self.objects, self.goal, self.setup, self.prestack = objects, goal, setup, list(prestack)
        self.optimal = optimal                     # 最少需要几次抓放
        self.max_actions = 2 * optimal + 3         # 动作预算
        self.fail_prob = fail_prob
        self.drop_first = drop_first               # True：第一次真正执行的放置一定掉落（保证每回合都考察恢复）


def _nearest(bench, names, point):
    return min(names, key=lambda n: float(np.linalg.norm(bench.pos(n) - point)))


def _nearest_corner(bench, name):
    corners = [k for k in LOCATIONS if "corner" in k]
    return min(corners, key=lambda c: float(np.linalg.norm(bench.pos(name) - LOCATIONS[c])))


RGB3 = ["red block", "green block", "blue block"]

A_TASKS = [
    Task("A1", "A", "put the blocks in their matching bowls",
         RGB3 + ["red bowl", "green bowl", "blue bowl"],
         lambda b, c: all(b.on(f"{k} block", f"{k} bowl") for k in ["red", "green", "blue"]), optimal=3),
    Task("A2", "A", "put the yellow block in the green bowl and the purple block in the yellow bowl",
         ["yellow block", "purple block", "yellow bowl", "purple bowl", "green bowl"],
         lambda b, c: b.on("yellow block", "green bowl") and b.on("purple block", "yellow bowl"), optimal=2),
    Task("A3", "A", "put the red and blue blocks in the green bowl",
         RGB3 + ["green bowl", "yellow bowl"],
         lambda b, c: b.on("red block", "green bowl") and b.on("blue block", "green bowl")
         and not b.on("green block", "green bowl"), optimal=2),
    Task("A4", "A", "move the green block to the top left corner",
         RGB3 + ["red bowl"],
         lambda b, c: b.on("green block", "top left corner"), optimal=1),
    Task("A5", "A", "put the orange block on the blue block",
         ["orange block", "blue block", "pink block", "blue bowl"],
         lambda b, c: b.on("orange block", "blue block"), optimal=1),
]

B_TASKS = [
    Task("B1", "B", "put the red block in the blue bowl",
         RGB3 + ["blue bowl", "red bowl"],
         lambda b, c: b.on("red block", "blue bowl"), prestack=[("green block", "red block")], optimal=2),
    Task("B2", "B", "put the red block in the red bowl",
         RGB3 + ["red bowl", "blue bowl"],
         lambda b, c: b.on("red block", "red bowl"),
         prestack=[("green block", "red block"), ("blue block", "green block")], optimal=3),
    Task("B3", "B", "stack the blocks with the red block at the bottom, then the green block, then the blue block on top",
         RGB3 + ["yellow bowl"],
         lambda b, c: b.on("green block", "red block") and b.on("blue block", "green block"), optimal=2),
    Task("B4", "B", "put the yellow block on the red block and then the blue block on the yellow block",
         ["yellow block", "blue block", "red block", "green bowl"],
         lambda b, c: b.on("yellow block", "red block") and b.on("blue block", "yellow block"),
         prestack=[("yellow block", "blue block")], optimal=2),
    Task("B5", "B", "put the green block on top of the red block",
         RGB3 + ["blue bowl"],
         lambda b, c: b.on("green block", "red block"), prestack=[("red block", "green block")], optimal=2),
]


def _c1_setup(b):
    return {"target": _nearest(b, b.blocks, LOCATIONS["top left corner"])}


def _c3_setup(b):
    far = sorted(b.blocks, key=lambda n: -float(np.linalg.norm(b.pos(n) - b.pos("blue bowl"))))
    return {"targets": far[:2]}


def _c4_setup(b):
    return {"corner": {n: _nearest_corner(b, n) for n in b.blocks}}


def _c5_setup(b):
    left = min(b.blocks, key=lambda n: float(b.pos(n)[0]))
    bowl = min(b.bowls, key=lambda n: float(np.linalg.norm(b.pos(n))))  # 机器人底座在 (0, 0)
    return {"block": left, "bowl": bowl}


def _c2_goal(b, c):
    ys_ok = all(abs(float(b.pos(n)[1]) - LOCATIONS["bottom side"][1]) < AT_LOCATION for n in b.blocks)
    xs = sorted(float(b.pos(n)[0]) for n in b.blocks)
    spread = all(x2 - x1 > 0.08 for x1, x2 in zip(xs, xs[1:]))
    on_table = all(not b.on_top_of_it(n) for n in b.blocks)
    return ys_ok and spread and on_table


C_TASKS = [
    Task("C1", "C", "put the block that is closest to the top left corner into the blue bowl",
         ["red block", "green block", "yellow block", "purple block", "blue bowl"],
         lambda b, c: b.on(c["target"], "blue bowl") and not any(
             b.on(n, "blue bowl") for n in b.blocks if n != c["target"]),
         setup=_c1_setup, optimal=1),
    Task("C2", "C", "line up all the blocks along the bottom side of the table",
         RGB3 + ["yellow bowl"], _c2_goal, optimal=3),
    Task("C3", "C", "put the two blocks that are farthest from the blue bowl into the blue bowl",
         ["red block", "green block", "yellow block", "purple block", "blue bowl"],
         lambda b, c: all(b.on(n, "blue bowl") for n in c["targets"]) and not any(
             b.on(n, "blue bowl") for n in b.blocks if n not in c["targets"]),
         setup=_c3_setup, optimal=2),
    Task("C4", "C", "move each block to the corner of the table that is closest to it",
         RGB3 + ["yellow bowl"],
         lambda b, c: all(b.on(n, k) for n, k in c["corner"].items()),
         setup=_c4_setup, optimal=3),
    Task("C5", "C", "put the leftmost block into the bowl that is closest to the robot base",
         RGB3 + ["yellow bowl", "purple bowl"],
         lambda b, c: b.on(c["block"], c["bowl"]) and not any(
             b.on(n, bb) for n in b.blocks for bb in b.bowls if n != c["block"]),
         setup=_c5_setup, optimal=1),
]

# D 类 = A 类任务 + 失败注入：第一次放置一定掉落，之后每次 25% 的概率掉落
D_TASKS = [Task("D" + t.id[1:], "D", t.instruction, t.objects, t.goal, t.setup, t.prestack, t.optimal,
                fail_prob=0.25, drop_first=True) for t in A_TASKS]

TASKS = {t.id: t for t in A_TASKS + B_TASKS + C_TASKS + D_TASKS}
