import os, sys, time, json, argparse
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from PIL import Image, ImageDraw
from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import make_env, make_env_pre_post_processors
from lerobot.envs.factory import descriptor_features
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.processor import bind_relative_anchor, policy_output_to_transition, transition_to_policy_action
from lerobot.utils.constants import ACTION
from lerobot.utils.io_utils import write_video
import re, base64, io, urllib.request

URL = "http://localhost:8000/v1/chat/completions"
VOCAB = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
         "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"]
# scene: (indirect instruction, the two objects it means, objects on the table)
FORM = re.compile(r"^pick up the (.+) and place it in the basket$")

VOCAB_LINE = ("The policy only knows these object names: " + ", ".join(VOCAB) + ". "
              "Use exactly one of these names in every command. ")
SYSTEM = ("You are the high-level planner of a robot arm. A low-level policy executes one command at a time and "
          "only understands commands of exactly this form: 'pick up the <object> and place it in the basket'. "
          "Break the user's request into such commands, in order. "
          'Answer with JSON only: {"subgoals": ["pick up the ... and place it in the basket", ...]}')


def image_url(frame):
    img = Image.fromarray(frame).convert("RGB").resize((512, 512))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def score(reply, want):
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        subs = json.loads(m.group(0))["subgoals"]
    except Exception:
        return False, "no JSON", []
    objs = []
    for s in subs:
        f = FORM.match(s.strip().lower().rstrip("."))
        if not f:
            return False, "wrong form", subs
        objs.append(f.group(1))
    if any(o not in VOCAB for o in objs):
        return False, "unknown object name", subs
    if sorted(objs) != sorted(w.replace("_", " ") for w in want):
        return False, "wrong objects", subs
    return True, "ok", subs


def ask_msgs(messages, think=False, temperature=0.0):
    body = {"model": "qwen3.5-9b", "temperature": temperature, "max_tokens": 4096 if think else 512,
            "chat_template_kwargs": {"enable_thinking": think}, "messages": messages}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return out["choices"][0]["message"]["content"] or ""


def ask_planner(image, task, vocab, give_objects, check, temperature):
    system = SYSTEM + (" " + VOCAB_LINE if vocab else "")
    text = f"Request: {task['instruction']}"
    if give_objects:
        text += "\nObjects on the table: " + ", ".join(o.replace("_", " ") for o in task["on_table"])
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url(image)}},
                                         {"type": "text", "text": text}]}]
    t0 = time.time()
    reply = ask_msgs(msgs, temperature=temperature)
    ok, why, subs = score(reply, task["objects"])
    retried = False
    if check and why in ("no JSON", "wrong form", "unknown object name"):  # the harness can see these without knowing the answer
        retried = True
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": "That plan cannot be executed: every command must be exactly "
                  "'pick up the <object> and place it in the basket' with <object> one of: " + ", ".join(VOCAB) +
                  ". Answer again with JSON only."}]
        reply = ask_msgs(msgs, temperature=temperature)
        ok, why, subs = score(reply, task["objects"])
    return ok, why, subs, retried, time.time() - t0



# each scene: (its original object, the one other object that sits at its own training spot)
PAIRS = {0: ("alphabet_soup", "salad_dressing"), 1: ("cream_cheese", "alphabet_soup"),
         2: ("salad_dressing", "ketchup"), 3: ("bbq_sauce", "chocolate_pudding"),
         4: ("ketchup", "bbq_sauce"), 5: ("tomato_sauce", "milk"), 6: ("butter", "tomato_sauce"),
         7: ("milk", "cream_cheese"), 8: ("chocolate_pudding", "orange_juice"), 9: ("orange_juice", "butter")}
HOME_STEPS = 80  # at most this many scripted steps to return to the start pose
RELEASE_STEPS = 10  # gripper open, arm still
LIFT_STEPS = 10  # then straight up
STEP_LIMIT = 280  # one sub-goal's budget, the same as a single LIBERO-Object episode

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--modes", default="flat_indirect,plan_vocab,plan_table")
ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--inits", type=int, default=5)
ap.add_argument("--nas", type=int, default=10)
ap.add_argument("--release", action="store_true",
                help="count a sub-goal as done only after the gripper has opened, then let go, lift and re-check")
args = ap.parse_args()
task_ids = [int(t) for t in args.tasks.split(",")]
modes = args.modes.split(",")


@parser.wrap()
def get_cfg(cfg: EvalPipelineConfig):
    return cfg


sys.argv = ["chain", f"--policy.path={args.policy}", "--env.type=libero", "--env.task=libero_object",
            f"--env.task_ids=[{','.join(map(str, task_ids))}]", "--eval.batch_size=1",
            "--eval.n_episodes=1", f"--policy.n_action_steps={args.nas}"]
cfg = get_cfg()
envs = make_env(cfg.env, n_envs=1, use_async_envs=False)["libero_object"]
first = envs[task_ids[0]]
if getattr(first, "descriptor", None) is not None:
    cfg.env.features = descriptor_features(first.descriptor)
env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
policy.eval()
pre, post = make_pre_post_processors(
    policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
    pretrained_revision=cfg.policy.pretrained_revision,
    preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                            "rename_observations_processor": {"rename_map": cfg.rename_map}})
bind_relative_anchor(policy, pre)

os.makedirs("runs/chain/videos", exist_ok=True)
out_path = f"runs/chain/{args.name}.jsonl"
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        r = json.loads(line)
        done.add((r["task_id"], r["init_id"], r["mode"]))
out = open(out_path, "a")
TASKS = json.load(open("tasks_indirect.json"))
say = lambda o: f"pick up the {o.replace('_', ' ')} and place it in the basket"


def label(frame, text, color):
    img = Image.fromarray(frame).resize((384, 384))
    canvas = Image.new("RGB", (384, 384 + 30), color)
    canvas.paste(img, (0, 0))
    ImageDraw.Draw(canvas).text((6, 390), text, fill=(255, 255, 255))
    return np.asarray(canvas)


def run(vec, lib, domain, goal, objects, init_id, a, b, mode, task=None):
    planner = None
    if mode == "flat_indirect":  # the indirect request goes straight to the VLA
        plan = [(task["instruction"], None, 2 * STEP_LIMIT)]
    elif mode.startswith("plan_"):
        plan = []  # filled in after reset, from the first camera image
    elif mode == "flat":
        plan = [(f"pick up the {a.replace('_', ' ')} and the {b.replace('_', ' ')} and place them in the basket",
                 None, 2 * STEP_LIMIT)]
    elif mode in ("pre_B", "gone_B"):  # A is moved by hand (into the basket / off the table), then only B is asked for
        plan = [(say(b), b, STEP_LIMIT)]
    elif mode in ("pre_A", "gone_A"):
        plan = [(say(a), a, STEP_LIMIT)]
    elif mode.endswith("AB"):
        plan = [(say(a), a, STEP_LIMIT), (say(b), b, STEP_LIMIT)]
    else:
        plan = [(say(b), b, STEP_LIMIT), (say(a), a, STEP_LIMIT)]
    go_home = mode.startswith(("home", "pose", "plan_"))
    fix_rot = mode.startswith(("pose", "plan_"))  # pose_*: also turn the gripper back; home_*: position only
    bid = domain.obj_body_id
    strict_in = lambda: [x for x in objects if domain._eval_predicate([goal[0][0], f"{x}_1", goal[0][2]])]

    def in_basket(open_steps=99):
        # LIBERO's own test needs the object to touch the basket, so one object resting on another
        # in the basket counts as "not in". Also accept: above the basket (within 10 cm sideways,
        # below 20 cm) after the gripper has been commanded open for 5 steps in a row.
        bpos = domain.sim.data.body_xpos[bid["basket_1"]]
        strict = strict_in()
        res = []
        for x in objects:
            p = domain.sim.data.body_xpos[bid[f"{x}_1"]]
            loose = np.hypot(p[0] - bpos[0], p[1] - bpos[1]) < 0.10 and p[2] < 0.20 and open_steps >= 5
            if (x in strict or loose) and (open_steps >= 5 or not args.release):
                res.append(x)  # with --release, touching the basket while still gripped does not count
        return res
    lib.init_state_id = init_id
    obs, _ = vec.reset(seed=[1000 + init_id])
    if mode.startswith(("pre_", "gone_")):
        moved = a if mode.endswith("_B") else b
        sim = domain.sim
        joint = next(sim.model.joint_id2name(i) for i in range(sim.model.njnt)
                     if (sim.model.joint_id2name(i) or "").startswith(f"{moved}_1"))
        bx, by, _ = sim.data.body_xpos[domain.obj_body_id["basket_1"]]
        q = sim.data.get_joint_qpos(joint).copy()
        q[:3] = [bx, by, 0.12] if mode.startswith("pre_") else [1.5, -1.5, 0.3]  # into the basket / far off the table
        sim.data.set_joint_qpos(joint, q)
        sim.data.set_joint_qvel(joint, np.zeros(6))
        sim.forward()
        for _ in range(30):  # let it fall and settle, robot holds still with gripper open
            raw, _, _, _, _ = lib.step(np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float32))
        obs = {key: v[None] for key, v in vec._canonical_observation(raw).items()}
    if mode.startswith("plan_"):
        vocab, table = True, mode == "plan_table"
        ok, why, subs, retried, sec = ask_planner(obs["observation.images.image"][0], task, vocab, table, True, 0.0)
        planner = {"ok": ok, "why": why, "subgoals": subs, "retried": retried, "seconds": round(sec, 1)}
        for sg in subs[:4]:  # never more than 4 sub-goals
            f = FORM.match(sg.strip().lower().rstrip("."))
            obj = f.group(1).replace(" ", "_") if f else None
            plan.append((sg, obj if obj in objects else None, STEP_LIMIT))
    frames, events, step, t0 = [], [], 0, time.time()
    home = obs["observation.state"][0][:6].copy()  # gripper position (3) and orientation as axis-angle (3) at the start
    home_err = None
    for k, (instr, sub_target, limit) in enumerate(plan):
        if k > 0 and go_home:  # scripted move back to the start pose, gripper open, no VLA
            for _ in range(HOME_STEPS):
                st = obs["observation.state"][0]
                d_pos = home[:3] - st[:3]
                d_rot = (Rotation.from_rotvec(home[3:6]) * Rotation.from_rotvec(st[3:6]).inv()).as_rotvec() if fix_rot else np.zeros(3)
                act = np.concatenate([np.clip(d_pos / 0.05, -1, 1), np.clip(d_rot / 0.5, -1, 1), [-1.0]])
                raw, _, _, _, _ = lib.step(act.astype(np.float32))
                c = vec._canonical_observation(raw)
                obs = {key: v[None] for key, v in c.items()}
                step += 1
                frames.append(label(c["observation.images.image"], "[home] scripted return to start", (90, 90, 90)))
                st = c["observation.state"]
                home_err = (float(np.linalg.norm(home[:3] - st[:3])),
                            float(np.linalg.norm((Rotation.from_rotvec(home[3:6]) * Rotation.from_rotvec(st[3:6]).inv()).as_rotvec())))
                if home_err[0] < 0.01 and (home_err[1] < 0.05 or not fix_rot):
                    break
        policy.reset(); pre.reset(); post.reset()  # new instruction: drop the old action chunk
        color = (40, 90, 160) if k == 0 else (150, 60, 120)
        frames.append(label(obs["observation.images.image"][0], f"[{k + 1}] {instr}", color))
        sub_done, s, open_steps = False, 0, 0
        while s < limit:
            o = prepare_canonical_observation(obs)
            o["task"] = [instr]
            o = pre(env_pre(o))
            with torch.inference_mode():
                act = transition_to_policy_action(policy_output_to_transition(policy.select_action(o)))
            act = env_post({ACTION: post(act)})[ACTION].to("cpu").numpy()[0]
            raw, _, _, _, _ = lib.step(act)  # step the LIBERO env itself: the vector env would stop
            c = vec._canonical_observation(raw)  # at the scene's own goal, before sub-goal 2
            obs = {key: v[None] for key, v in c.items()}
            s += 1; step += 1
            frames.append(label(c["observation.images.image"], f"[{k + 1}] {instr}", color))
            open_steps = open_steps + 1 if act[6] < 0 else 0
            placed = in_basket(open_steps)
            if sub_target is not None and sub_target in placed:
                sub_done = True
                break
            if sub_target is None and plan[0][2] == 2 * STEP_LIMIT and a in placed and b in placed:
                sub_done = True
                break
        kept = None
        if sub_done and args.release:  # let go: hold still with the gripper open, then lift straight up, then look again
            for j in range(RELEASE_STEPS + LIFT_STEPS):
                up = 0.5 if j >= RELEASE_STEPS else 0.0
                raw, _, _, _, _ = lib.step(np.array([0, 0, up, 0, 0, 0, -1.0], dtype=np.float32))
                c = vec._canonical_observation(raw)
                obs = {key: v[None] for key, v in c.items()}
                step += 1
                frames.append(label(c["observation.images.image"], "[release] open gripper, lift", (40, 140, 70)))
            kept = sub_target in in_basket()
            sub_done = kept  # still in the basket after letting go?
        events.append({"instruction": instr, "steps": s, "done": sub_done, "kept_after_release": kept, "placed_after": in_basket(), "strict_after": strict_in(),
                       "home_err_m_rad": home_err if k > 0 else None})
    placed = in_basket()
    return placed, events, step, time.time() - t0, frames, planner


for tid in task_ids:
    vec = envs[tid]
    vec._build()
    lib = vec._envs[0]
    lib._ensure_env()
    domain = lib._env.env
    goal = domain.parsed_problem["goal_state"]
    objects = [n[:-2] for n in domain.obj_body_id if n.endswith("_1") and not n.startswith("basket")]
    a, b = PAIRS[tid]
    task = TASKS.get(str(tid))
    for mode in modes:
        for k in range(args.inits):
            if (tid, k, mode) in done:
                continue
            placed, events, step, sec, frames, planner = run(vec, lib, domain, goal, objects, k, a, b, mode, task)
            success = sorted(placed) == sorted([a, b])  # pre_* modes count the teleported object too
            r = {"model": args.name, "task_id": tid, "init_id": k, "mode": mode, "a": a, "b": b,
                 "placed": placed, "success": success, "events": events, "steps": step, "seconds": round(sec, 1), "planner": planner}
            out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
            sub = " | ".join(f"{e['steps']} 步 {'完成' if e['done'] else '未完成'}" for e in events)
            herr = events[-1].get('home_err_m_rad') if events else None
            hs = f" | 回原位误差 {herr[0]*100:.1f} cm / {herr[1]:.2f} rad" if herr else ""
            if planner:
                print(f"   规划器: {'对' if planner['ok'] else '错'} ({planner['why']}) {planner['subgoals']}")
            print(f"task {tid} init {k} {mode:6s} | {sub} | 篮子里: {placed} -> {'成功' if success else '失败'}{hs}")
            if k == 0:
                write_video(f"runs/chain/videos/{args.name}_t{tid}_{mode}.mp4", frames, fps=20)
    vec.close()
out.close()
