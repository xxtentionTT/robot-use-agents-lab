"""
MOKA 在阶段 1 仿真桌面上的移植版

原则：模型能看到的东西（提示词、标记的画法、输入格式）都和官方保持一致；模型看不到的部分
（相机、分割、执行）换成我们的仿真。官方代码：https://github.com/moka-manipulation/moka（MIT 许可证）

流程（和官方 VisualPromptPlanner 一样）：
  1. 高层：俯视图 + "Task: <指令>" → propose_subtasks → filter_subtasks → 子任务列表
  2. 对每个子任务：重新拍一张俯视图
       → 按物体名找到物体（官方用 GroundingDINO + SAM；我们用名字匹配 + 仿真器的完美分割）
       → 每个物体取 6 个候选点（中心 + 轮廓上最远点采样 5 个，和官方 keypoint.py 一样）
       → 画标记：手里物体红色 P1–P6，目标物体蓝色 Q1–Q6，5×5 网格
       → select_motion → 选出抓取点、目标点、格子
  3. 执行：抓取点所在的物体 → 抓起；目标点（或格子）的 3D 位置 → 放下

和官方的不同（都记在这里，写实验记录时要列出来）：
  - 模型：GPT-4o → Qwen3.5-9B（本地 vLLM）
  - 分割：GroundingDINO + SAM → 名字匹配 + 仿真器分割掩码（排除分割误差）
  - 抓取：官方在 30 个候选抓取里选离抓取点最近的；我们用抓取点确定"抓哪个物体"，抓取姿态由阶段 1 的技能决定
  - 放置：抓放任务只用目标点（或格子）；接触前后的路径点、高度、角度会让模型输出并记录，但不执行
  - 标记颜色：官方的标签是黑字、网格线是黑色半透明（官方实验的桌面是浅色）；我们的桌面是深灰色，
    所以标签加了白色描边，网格线改成白色半透明。点的颜色（红 P / 蓝 Q）、大小、位置、编号规则都不变
  - 解析失败：官方无限重试；我们最多试 3 次（第一次 temperature 0，重试用 1.0，官方没设 temperature 即默认 1.0）
  - 输出长度上限：官方 max_tokens=800；Qwen 的推理写得长，800 时大量回答被截断、JSON 解析失败，默认改成 2048
    （--max-tokens 800 可以复现官方设置）
  - 子任务数：官方配置 max_subtasks=2；我们不限制（A1 需要 3 个子任务）
  - 拍照时机器人：默认移出画面（看不到底座）；--show-robot 时改用更宽的俯视（往机器人那边多拍 0.2 m），
    机械臂摆成收起姿态，停在底座上空、不挡桌面，底座和手臂出现在画面上沿
  - （可选，--force-finish）回答被截断时追加一次"收尾调用"：把截断的回答还给模型，要求它只输出 JSON。
    原因：Qwen 会在 target_angle（抓取点 → 功能点的轴方向）上反复推理直到写满上限；而抓放任务没有功能点，
    官方代码在这种情况下会直接把 target_angle 改成 'forward'（request_motion 里 if function_keypoint is None），
    也就是说模型卡住的地方，恰好是执行时根本不用的字段
"""
import base64
import io
import json
import os
import re
import traceback
from string import ascii_lowercase

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROMPT_DIR = os.path.expanduser("~/agent_ws/ext/moka/prompts/visual_prompt_planner")
GRID = (5, 5)


# ================================================================ 官方提示词（从克隆的仓库里读，不改一个字）
def load_prompts(prompt_dir=None):
    d = prompt_dir or os.environ.get("MOKA_PROMPTS", DEFAULT_PROMPT_DIR)
    out = {}
    for name in ["propose_subtasks", "filter_subtasks", "select_motion"]:
        path = os.path.join(d, name + ".txt")
        if not os.path.exists(path):
            raise SystemExit(f"找不到官方提示词 {path}\n先执行：mkdir -p ~/agent_ws/ext && cd ~/agent_ws/ext && "
                             f"git clone --depth 1 https://github.com/moka-manipulation/moka")
        out[name] = open(path).read()
    return out


# ================================================================ 官方的 JSON 解析（visual_prompt_utils.py，原样照抄）
def remove_trailing_comments(input_string):
    lines = input_string.split('\n')
    processed_lines = []
    for line in lines:
        comment_index = line.find('//')
        if comment_index != -1:
            line = line[:comment_index]
        processed_lines.append(line.strip())
    return """{}""".format('\n'.join(processed_lines))


def parse_json_string(res):
    if '```' in res:
        try:
            res_clean = res
            if '```json' in res:
                res_clean = res_clean.split('```')[1].split('json')[1]
            elif '```JSON' in res:
                res_clean = res_clean.split('```')[1].split('JSON')[1]
            elif '```' in res:
                res_clean = res_clean.split('```')[1]
        except Exception:
            return None
    else:
        res_clean = res
    try:
        return json.loads(remove_trailing_comments(res_clean))
    except Exception:
        return None


# ================================================================ 官方的候选点（keypoint.py + segmentation.py）
def fps(points, n_samples):
    """官方 keypoint.py 的最远点采样，原样照抄：从第 0 个点开始，每次选离已选点最远的点"""
    points = np.array(points)
    points_left = np.arange(len(points))
    sample_inds = np.zeros(n_samples, dtype="int")
    dists = np.ones_like(points_left) * float("inf")
    selected = 0
    sample_inds[0] = points_left[selected]
    points_left = np.delete(points_left, selected)
    for i in range(1, n_samples):
        last_added = sample_inds[i - 1]
        dist_to_last_added_point = ((points[last_added] - points[points_left]) ** 2).sum(-1)
        dists[points_left] = np.minimum(dist_to_last_added_point, dists[points_left])
        selected = np.argmax(dists[points_left])
        sample_inds[i] = points_left[selected]
        points_left = np.delete(points_left, selected)
    return points[sample_inds]


def mask_vertices(mask):
    """掩码 → 轮廓顶点。官方用 detectron2 的 GenericMask，它内部就是 cv2.findContours(RETR_CCOMP, CHAIN_APPROX_NONE)，
    丢掉少于 3 个点的轮廓，坐标加 0.5（像素中心）"""
    import cv2
    res = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contours = res[-2]
    polys = [c.reshape(-1, 2).astype(np.float64) + 0.5 for c in contours if len(c) >= 3]
    return np.concatenate(polys, 0) if polys else np.zeros((0, 2))


def official_keypoints(mask, num_samples=6):
    """官方 get_keypoints_from_segmentation：中心（轮廓顶点的平均）放第 0 位 → 最远点采样 → 中心之后的点按 y 从上到下排"""
    vertices = mask_vertices(mask)
    if len(vertices) == 0:
        return None
    center = vertices.mean(0)
    vertices = np.concatenate([center[None], vertices], 0)
    kps = fps(vertices, num_samples) if vertices.shape[0] > num_samples else vertices
    return np.concatenate([kps[[0]], kps[1:][kps[1:, 1].argsort()]], 0)


# ================================================================ 画标记（官方 annotate_candidate_keypoints + annotate_grid）
def _text(img, s, org, scale, color, outline):
    import cv2
    if outline is not None:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, outline, 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate(color, kps_grasped=None, kps_unattached=None, grid=GRID):
    """官方画法：手里物体的候选点红色、标 P1..；目标物体蓝色、标 Q1..；点半透明（0.4）带黑边；
    标签从点的位置开始写，离图像边缘至少 30 像素；网格线半透明；格名白字写在格子正中间，列 a.. 从左到右，行 1.. 从下到上"""
    import cv2
    img = color.copy()
    h, w = img.shape[:2]
    # 网格线（官方：黑色 alpha 0.3；我们的桌面是深色，改白色）
    over = img.copy()
    for i in range(1, grid[0]):
        y = int(round(h * i / grid[0]))
        cv2.line(over, (0, y), (w, y), (255, 255, 255), 1, cv2.LINE_AA)
    for j in range(1, grid[1]):
        x = int(round(w * j / grid[1]))
        cv2.line(over, (x, 0), (x, h), (255, 255, 255), 1, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    # 候选点
    for kps, rgb, prefix in [(kps_grasped, (255, 0, 0), "P"), (kps_unattached, (0, 0, 255), "Q")]:
        if kps is None:
            continue
        over = img.copy()
        for kp in kps:
            cv2.circle(over, (int(round(kp[0])), int(round(kp[1]))), 7, rgb, -1, cv2.LINE_AA)
        img = cv2.addWeighted(over, 0.4, img, 0.6, 0)
        for i, kp in enumerate(kps):
            c = (int(round(kp[0])), int(round(kp[1])))
            cv2.circle(img, c, 7, (0, 0, 0), 2, cv2.LINE_AA)
            tx = int(min(max(30, kp[0]), w - 30)); ty = int(min(max(30, kp[1]), h - 30))
            _text(img, f"{prefix}{i + 1}", (tx, ty), 0.5, (0, 0, 0), (255, 255, 255))
    # 格名
    for i in range(grid[0]):
        for j in range(grid[1]):
            s = f"{ascii_lowercase[i]}{grid[1] - j}"
            (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            x = int(w * (i + 0.5) / grid[0]); y = int(h * (j + 0.5) / grid[1])
            _text(img, s, (x, y), 0.4, (255, 255, 255), None)
    return img


def tile_to_pixel(tile, size, rng, grid=GRID):
    """官方 sample_waypoint_in_tile：在格子里均匀随机取一个像素。tile 形如 'b4'"""
    col = ascii_lowercase.index(tile[0])
    row_from_top = grid[1] - int(tile[1:])
    w = h = size
    y = rng.uniform(h * row_from_top / grid[0], h * (row_from_top + 1) / grid[0])
    x = rng.uniform(w * col / grid[1], w * (col + 1) / grid[1])
    return x, y


def tile_of_pixel(u, v, size, grid=GRID):
    col = min(grid[1] - 1, int(u / size * grid[1]))
    row_from_top = min(grid[0] - 1, int(v / size * grid[0]))
    return f"{ascii_lowercase[col]}{grid[1] - row_from_top}"


# ================================================================ 名字 → 仿真物体（代替 GroundingDINO）
COLOR_WORDS = ["blue", "red", "green", "orange", "yellow", "purple", "pink", "cyan", "brown", "gray", "grey"]
TYPE_WORDS = {"block": ["block", "cube", "box", "square"], "bowl": ["bowl", "plate", "dish", "cup", "container"]}


def ground(name, objects):
    """返回 (物体名 或 None, 说明)。规则：颜色词和类别词都要对得上，而且只能对上一个物体"""
    if not name:
        return None, "empty"
    n = name.strip().lower().replace("_", " ").replace("grey", "gray")
    if n.startswith("the "):
        n = n[4:]
    if n in objects:
        return n, "exact"
    words = re.findall(r"[a-z]+", n)
    colors = [c for c in COLOR_WORDS if c in words]
    kinds = [k for k, ws in TYPE_WORDS.items() if any(wd in words or wd + "s" in words for wd in ws)]
    cands = [o for o in objects if (not colors or o.split()[0] in colors) and (not kinds or o.split()[1] in kinds)]
    if not colors and not kinds:
        return None, "no color or type word"
    if len(cands) == 1:
        return cands[0], "matched"
    return None, f"{len(cands)} candidates"


# ================================================================ 调用多模态模型（和官方 gpt_utils.request_gpt 同样的消息格式）
def _jpeg_data_url(rgb):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG")          # 官方：PIL 默认 JPEG 质量
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


FINISH_NOW = ("Stop reasoning here. Based on your reasoning so far, output only the final response as a "
              "dictionary in JSON form inside a ```json code block, with no further explanation.")


def request_vlm(llm, meta_prompt, texts, images, ep=None, who="vlm", max_tokens=2048, image_note="", temperature=None,
                followup=None):
    """system = 官方提示词；user = 文字 + 图像。日志里只记文字（不记图像的 base64，否则 trace 文件会很大）
    followup：追加在后面的对话（收尾调用用：[模型被截断的回答, "现在只输出 JSON"]）"""
    import time
    content = [{"type": "text", "text": t} for t in texts]
    content += [{"type": "image_url", "image_url": {"url": _jpeg_data_url(im)}} for im in images]
    messages = [{"role": "system", "content": meta_prompt}, {"role": "user", "content": content}] + (followup or [])
    t0 = time.time()
    kw = dict(model=llm.model, messages=messages, max_tokens=max_tokens, extra_body=llm._thinking_args(),
              temperature=llm.temperature if temperature is None else temperature)
    resp = llm.client.chat.completions.create(**kw)
    msg = resp.choices[0].message
    text = msg.content or ""
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    if ep is not None:
        ep.add_usage(resp, reasoning_chars=len(reasoning), usd=llm._cost(resp.usage))
        ep.log("llm", who=who, seconds=round(time.time() - t0, 2), in_tok=resp.usage.prompt_tokens,
               out_tok=resp.usage.completion_tokens, think_chars=len(reasoning),
               finish=resp.choices[0].finish_reason, temperature=kw["temperature"],
               input=("\n".join(texts) + (f"\n[+{len(images)} 张图像 {image_note}]" if images else "")
                      + (f"\n[+截断的回答 {len(followup[0]['content'])} 字] {followup[-1]['content']}" if followup else "")),
               output=text)
    return text, resp.choices[0].finish_reason


def _ask_json(llm, meta, texts, images, ep, who, max_tokens, tries, image_note="", force_finish=False):
    """解析失败就重试。第一次用 temperature 0（可复现）；重试时用 1.0（官方不设 temperature，即 API 默认的 1.0）。
    如果重试也用 0，模型每次都会输出一模一样的回答，重试没有任何意义。

    force_finish：回答因为长度上限被截断时，先不重试，而是把截断的回答原样还给模型，让它"停止推理，只输出 JSON"。
    提示词本身一个字不改，模型也拿不到任何新信息，只是被要求把已经想到的答案写出来。"""
    for k in range(tries):
        res, finish = request_vlm(llm, meta, texts, images, ep, who, max_tokens, image_note,
                                  temperature=None if k == 0 else 1.0)
        parsed = parse_json_string(res)
        if parsed is not None:
            return parsed, res
        ep.log("note", parse_failed=who, attempt=k + 1, finish=finish)
        if force_finish and finish == "length":
            follow = [{"role": "assistant", "content": res}, {"role": "user", "content": FINISH_NOW}]
            res2, finish2 = request_vlm(llm, meta, texts, images, ep, who + "_finish", 400, image_note,
                                        temperature=0.0, followup=follow)
            parsed = parse_json_string(res2)
            ep.log("note", force_finish=who, ok=parsed is not None, finish=finish2)
            if parsed is not None:
                return parsed, res2
    return None, res


# ================================================================ 一个回合
def run_moka(bench, llm, ep, out_dir=None, max_tokens=2048, tries=3, lift="pixel", num_kps=6, size=800,
             force_finish=False, view="top", robot="hide"):
    from marks import object_xyz, pixel_to_world, render
    prompts = load_prompts()
    import zlib
    rng = np.random.RandomState(zlib.crc32(f"{bench.task.id}_{ep.seed}".encode()))   # 格子里取点、噪声：同一回合可复现
    objects = bench.objects
    tag = f"{bench.task.id}_s{ep.seed}"

    def snap():
        return render(bench.env, size=size, view=view, rng=rng, robot=robot)

    def save(img, name):
        if out_dir:
            import imageio
            os.makedirs(out_dir, exist_ok=True)
            p = os.path.join(out_dir, f"{tag}_{name}.jpg")
            imageio.imwrite(p, img, quality=90)
            return p

    # ---------------- 1. 高层：拆子任务（官方：propose 一次，再把结果交给 filter 整理）
    cam = snap()
    save(cam["color"], "plan")
    task_text = [f"Task: {bench.task.instruction}"]
    for k in range(tries):
        res_prop, _ = request_vlm(llm, prompts["propose_subtasks"], task_text, [cam["color"]], ep, "propose",
                                  max_tokens, "（俯视原图）", temperature=None if k == 0 else 1.0)
        plan, res_filt = _ask_json(llm, prompts["filter_subtasks"], task_text + [res_prop], [cam["color"]], ep,
                                   "filter", max_tokens, 1, "（俯视原图）", force_finish=force_finish)
        if isinstance(plan, list) and plan:
            break
        plan = None
    if not plan:
        ep.failure_type = "plan_parse_failed"
        ep.extra["end_reason"] = "plan_parse_failed"
        return
    ep.extra["plan"] = plan
    bench.note("plan: " + "; ".join(str(s.get("instruction", s)) for s in plan))

    # ---------------- 2. 逐个子任务
    records = []
    for i, sub in enumerate(plan):
        rec = {"i": i, "subtask": sub}
        records.append(rec)
        if not isinstance(sub, dict):
            rec["error"] = "subtask is not a dict"
            continue
        g_name, u_name = sub.get("object_grasped", ""), sub.get("object_unattached", "")
        g_obj, g_how = ground(g_name, objects)
        u_obj, u_how = ground(u_name, objects)
        rec.update(grasped=g_obj, grasped_how=g_how, unattached=u_obj, unattached_how=u_how)
        if g_name and g_obj is None:
            rec["error"] = f"grounding failed for object_grasped '{g_name}' ({g_how})"
            ep.log("note", subtask=i, grounding_failed=g_name, why=g_how)
            continue
        cam = snap()
        kps_g = official_keypoints(cam["seg"] == bench.env.obj_name_to_id[g_obj], num_kps) if g_obj else None
        kps_u = official_keypoints(cam["seg"] == bench.env.obj_name_to_id[u_obj], num_kps) if u_obj else None
        marked = annotate(cam["color"], kps_g, kps_u)
        rec["image"] = save(marked, f"sub{i}")
        motion, res = _ask_json(llm, prompts["select_motion"], [f"Task: {sub}"], [marked], ep, "select_motion",
                                max_tokens, tries, f"（带标记：P×{0 if kps_g is None else len(kps_g)}，"
                                                   f"Q×{0 if kps_u is None else len(kps_u)}，5×5 网格）",
                                force_finish=force_finish)
        if not isinstance(motion, dict):
            rec["error"] = "select_motion parse failed"
            continue
        rec["motion"] = motion

        # -- 抓：候选点 P 都是从 object_grasped 的掩码上取的，所以选了合法的 P 就是抓这个物体
        #    （v4 及以前用"抓取点周围 5×5 像素里最多的物体"，被压住的方块只露出一条边时会变成抓上面那块，已改掉）
        gk = str(motion.get("grasp_keypoint", "") or "")
        pick_obj = None
        if gk and kps_g is not None and re.fullmatch(r"P\d+", gk) and 1 <= int(gk[1:]) <= len(kps_g):
            u, v = kps_g[int(gk[1:]) - 1]
            pick_obj = g_obj
            rec.update(grasp_label=gk, grasp_is_center=(gk == "P1"), object_under_grasp_px=_object_at(cam, bench, u, v),
                       grasped_visible_px=int((cam["seg"] == bench.env.obj_name_to_id[g_obj]).sum()))
        else:
            rec["error"] = f"invalid grasp_keypoint '{gk}'"
            continue

        # -- 放：目标点（Q）→ 3D；没有目标点就用格子
        tk = str(motion.get("target_keypoint", "") or "")
        target_px, src = None, None
        if tk and kps_u is not None and re.fullmatch(r"Q\d+", tk) and 1 <= int(tk[1:]) <= len(kps_u):
            target_px, src = tuple(kps_u[int(tk[1:]) - 1]), tk
        else:
            for key in ["target_tile", "pre_contact_tile"]:
                t = str(motion.get(key, "") or "").strip().lower()
                if re.fullmatch(r"[a-e][1-5]", t):
                    target_px, src = tile_to_pixel(t, size, rng), f"{key}={t}"
                    break
        if target_px is None:
            rec["error"] = "no usable target (keypoint or tile)"
            continue
        if lift == "object" and src.startswith("Q") and u_obj:
            xyz = object_xyz(cam["seg"] == bench.env.obj_name_to_id[u_obj], cam)
        else:
            xyz = pixel_to_world(target_px[0], target_px[1], cam)
        rec.update(target_label=src, target_is_center=(src == "Q1"), target_px=[float(target_px[0]), float(target_px[1])],
                   target_xy=[float(xyz[0]), float(xyz[1])], target_tile_of_point=tile_of_pixel(*target_px, size),
                   pick_obj=pick_obj)
        if u_obj:
            rec["target_err_mm"] = float(np.linalg.norm(xyz[:2] - bench.pos(u_obj))) * 1000
        bench.note(f"{sub.get('instruction', '')}: grasp {gk} on {pick_obj}, target {src}")
        try:
            r = bench.put_first_on_second(pick_obj, [float(xyz[0]), float(xyz[1])])
        except Exception as e:                     # 动作预算用完
            rec["exec"] = f"{type(e).__name__}: {e}"
            break
        rec["exec"] = r["msg"]

    ep.extra["subtasks"] = records
    ep.extra["end_reason"] = "plan_finished"
    errs = [r["error"] for r in records if "error" in r]
    if errs:
        ep.extra["subtask_errors"] = errs
        if any("grounding" in e for e in errs):
            ep.failure_type = "grounding_failed"
        elif any("parse" in e for e in errs):
            ep.failure_type = "motion_parse_failed"


def _object_at(cam, bench, u, v, win=2):
    """抓取点所在像素属于哪个物体（看周围 5×5 像素里最多的那个物体）"""
    H, W = cam["seg"].shape
    patch = cam["seg"][max(0, int(v) - win):min(H, int(v) + win + 1), max(0, int(u) - win):min(W, int(u) + win + 1)]
    id2name = {i: n for n, i in bench.env.obj_name_to_id.items()}
    ids = [int(x) for x in patch.ravel() if int(x) in id2name]
    if not ids:
        return None
    return id2name[max(set(ids), key=ids.count)]
