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
ap.add_argument("--task-id", type=int, default=0)
ap.add_argument("--init-id", type=int, default=0)
ap.add_argument("--instruction", default=None)
ap.add_argument("--nas", type=int, default=10)
ap.add_argument("--video", default="runs/one.mp4")
args = ap.parse_args()


@parser.wrap()
def get_cfg(cfg: EvalPipelineConfig):
    return cfg


sys.argv = ["run_one", f"--policy.path={args.policy}", "--env.type=libero", "--env.task=libero_object",
            f"--env.task_ids=[{args.task_id}]", "--eval.batch_size=1", "--eval.n_episodes=1",
            f"--policy.n_action_steps={args.nas}"]
cfg = get_cfg()

vec = make_env(cfg.env, n_envs=1, use_async_envs=False)["libero_object"][args.task_id]
if getattr(vec, "descriptor", None) is not None:
    cfg.env.features = descriptor_features(vec.descriptor)
env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
policy.eval()
pre, post = make_pre_post_processors(
    policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
    pretrained_revision=cfg.policy.pretrained_revision,
    preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                            "rename_observations_processor": {"rename_map": cfg.rename_map}})
bind_relative_anchor(policy, pre)

vec._build()
lib = vec._envs[0]
lib.init_state_id = args.init_id
policy.reset(); pre.reset(); post.reset()
obs, info = vec.reset(seed=[1000 + args.init_id])

domain = lib._env.env
goal = domain.parsed_problem["goal_state"]
objects = [n[:-2] for n in domain.obj_body_id
           if n.endswith("_1") and not n.startswith("basket")]
instr = args.instruction or lib.task_description
target = next((x for x in objects if x.replace("_", " ") in instr), None)
print("原任务:", lib.task_description)
print("目标谓词:", goal)
print("桌上物体:", objects)
print("本回合指令:", instr, "| 要抓的:", target)


def in_basket(obj):
    return bool(domain._eval_predicate([goal[0][0], f"{obj}_1", goal[0][2]]))


prepare = prepare_canonical_observation if vec.metadata.get("canonical_observations") else preprocess_observation
max_steps = vec.call("_max_episode_steps")[0]
frames = [vec.render()[0]]
placed, step, t0 = [], 0, time.time()
while step < max_steps:
    o = prepare(obs)
    o["task"] = [instr]
    o = pre(env_pre(o))
    with torch.inference_mode():
        a = transition_to_policy_action(policy_output_to_transition(policy.select_action(o)))
    a = env_post({ACTION: post(a)})[ACTION]
    obs, reward, term, trunc, info = vec.step(a.to("cpu").numpy())
    step += 1
    frames.append(vec.render()[0])
    placed = [x for x in objects if in_basket(x)]
    if placed or term[0] or trunc[0]:
        break
sec = time.time() - t0

os.makedirs(os.path.dirname(args.video) or ".", exist_ok=True)
write_video(args.video, frames, fps=vec.metadata["render_fps"])
result = {"task_id": args.task_id, "init_id": args.init_id, "instruction": instr, "target": target,
          "placed": placed, "success": placed == [target], "steps": step, "max_steps": max_steps,
          "seconds": round(sec, 1)}
print(json.dumps(result, ensure_ascii=False))
vec.close()
