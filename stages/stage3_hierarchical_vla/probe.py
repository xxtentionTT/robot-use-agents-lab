import os, sys, time, json, argparse
os.environ.setdefault("MUJOCO_GL", "egl")
import torch
from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.factory import descriptor_features
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.processor import bind_relative_anchor, policy_output_to_transition, transition_to_policy_action
from lerobot.utils.constants import ACTION
from lerobot.utils.io_utils import write_video

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--inits", type=int, default=5)
ap.add_argument("--nas", type=int, default=10)
args = ap.parse_args()
task_ids = [int(t) for t in args.tasks.split(",")]


@parser.wrap()
def get_cfg(cfg: EvalPipelineConfig):
    return cfg


sys.argv = ["probe", f"--policy.path={args.policy}", "--env.type=libero", "--env.task=libero_object",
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

os.makedirs("runs/probe/videos", exist_ok=True)
out_path = f"runs/probe/{args.name}.jsonl"
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        r = json.loads(line)
        done.add((r["task_id"], r["init_id"], r["target"]))
out = open(out_path, "a")


def run_episode(vec, lib, domain, goal, objects, init_id, instr):
    lib.init_state_id = init_id
    policy.reset(); pre.reset(); post.reset()
    obs, _ = vec.reset(seed=[1000 + init_id])
    prepare = prepare_canonical_observation if vec.metadata.get("canonical_observations") else preprocess_observation
    frames, placed, step, t0 = [vec.render()[0]], [], 0, time.time()
    while step < vec.call("_max_episode_steps")[0]:
        o = prepare(obs)
        o["task"] = [instr]
        o = pre(env_pre(o))
        with torch.inference_mode():
            a = transition_to_policy_action(policy_output_to_transition(policy.select_action(o)))
        a = env_post({ACTION: post(a)})[ACTION]
        obs, _, term, trunc, _ = vec.step(a.to("cpu").numpy())
        step += 1
        frames.append(vec.render()[0])
        placed = [x for x in objects
                  if domain._eval_predicate([goal[0][0], f"{x}_1", goal[0][2]])]
        if placed or term[0] or trunc[0]:
            break
    return placed, step, time.time() - t0, frames


for tid in task_ids:
    vec = envs[tid]
    vec._build()
    lib = vec._envs[0]
    lib._ensure_env()
    domain = lib._env.env
    goal = domain.parsed_problem["goal_state"]
    objects = [n[:-2] for n in domain.obj_body_id if n.endswith("_1") and not n.startswith("basket")]
    orig = goal[0][1][:-2]
    for target in objects:
        instr = f"pick up the {target.replace('_', ' ')} and place it in the basket"
        for k in range(args.inits):
            if (tid, k, target) in done:
                continue
            placed, step, sec, frames = run_episode(vec, lib, domain, goal, objects, k, instr)
            if placed == [target]:
                outcome = "correct"
            elif not placed:
                outcome = "none"
            elif orig in placed:
                outcome = "original"
            else:
                outcome = "other"
            r = {"model": args.name, "task_id": tid, "init_id": k, "original": orig, "target": target,
                 "swapped": target != orig, "placed": placed, "outcome": outcome,
                 "steps": step, "seconds": round(sec, 1)}
            out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
            print(f"task {tid} init {k} | 指令: {target:18s} | 放进篮子: {placed} -> {outcome}")
            if k == 0:
                write_video(f"runs/probe/videos/{args.name}_t{tid}_{target}.mp4", frames,
                            fps=vec.metadata["render_fps"])
    vec.close()
out.close()
