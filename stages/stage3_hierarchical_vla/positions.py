import os, json
os.environ.setdefault("MUJOCO_GL", "egl")
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from lerobot.sim.integrations.libero import get_task_init_states

suite = benchmark.get_benchmark_dict()["libero_object"]()
out = []
for tid in range(suite.n_tasks):
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(tid), camera_heights=128, camera_widths=128)
    env.seed(0)
    env.reset()
    states = get_task_init_states(suite, tid)
    dom = env.env
    names = [n for n in dom.obj_body_id if n.endswith("_1")]
    for k in range(5):
        env.set_init_state(states[k])
        for _ in range(10):
            env.step([0.0] * 6 + [-1.0])
        for n in names:
            x, y, z = dom.sim.data.body_xpos[dom.obj_body_id[n]]
            out.append({"task_id": tid, "init_id": k, "object": n[:-2],
                        "x": round(float(x), 4), "y": round(float(y), 4), "z": round(float(z), 4)})
    print(f"task {tid}: {len(names)} 个物体")
    env.close()
json.dump(out, open("runs/probe/positions.json", "w"), indent=0)
print("已保存 runs/probe/positions.json，共", len(out), "行")
