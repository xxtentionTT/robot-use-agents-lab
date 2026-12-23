"""
阶段 2 的基础工具：相机画面 + 标记（MOKA 风格）+ 像素 ↔ 3D 坐标换算

MOKA 的做法：在相机画面上画出"候选点"和"网格"，让多模态模型从中选一个，
再用深度图把选中的像素换算成机器人能用的 3D 坐标。这个文件只做几何和画图，不调用模型。

和论文的区别（第一版的简化）：
  - 分割：论文用 GroundedSAM（GroundingDINO 框 + SAM 掩码）；这里直接用仿真器给的完美分割掩码
  - 候选点：论文在物体轮廓上最远点采样 K 个点 + 掩码中心；我们的方块和碗是对称的，抓取和放置都只用中心，
    所以默认每个物体只取中心（k_contour=0），需要时可以加轮廓点
  - 网格：和论文一样 5×5，列 a–e 从左到右，行 1–5 从下到上（像国际象棋）；论文用它选空中的路径点，
    我们先用它选桌面上的放置位置（桌面有深度，可以直接换算成 3D）
"""
import numpy as np

ZNEAR, ZFAR = 0.01, 10.0


def camera_pose(view):
    """返回 (R, t)：相机坐标 (x 向右, y 向下, z 向前) → 世界坐标，world = R @ cam + t

    front：官方 PickPlaceEnv.render_image 的相机，在桌子前方斜着往下看（阶段 1 的视频就是这个视角）
    top  ：正上方往下看，图像上方 = 机器人那一侧（CaP 里叫 top），图像左边 = x 负方向（left）。
           MOKA 原文用的就是俯视相机；俯视时图像网格和桌面网格基本一一对应
    """
    if view == "front":
        import pybullet as pb
        quat = pb.getQuaternionFromEuler((np.pi / 4 + np.pi / 48, np.pi, np.pi))
        R = np.array(pb.getMatrixFromQuaternion(quat), np.float32).reshape(3, 3)
        return R, np.array([0.0, -0.85, 0.4], np.float32)
    if view == "top":
        right, down, fwd = [1, 0, 0], [0, -1, 0], [0, 0, -1]     # 图像右 = +x，图像下 = -y，视线朝下
        return np.array([right, down, fwd], np.float32).T, np.array([0.0, -0.5, 0.75], np.float32)
    if view == "topwide":                                      # 俯视，往机器人那边多拍一段，让底座出现在画面上沿
        right, down, fwd = [1, 0, 0], [0, -1, 0], [0, 0, -1]
        return np.array([right, down, fwd], np.float32).T, np.array([0.0, -0.40, 0.95], np.float32)
    raise ValueError(view)


TUCK_TIP = (0.0, -0.10, 0.45)      # "收起"姿态：夹爪停在底座正前方的上空，不挡桌面


def _tuck_robot(env):
    """把机械臂瞬间摆成收起姿态（底座和手臂留在画面上沿），返回恢复用的状态"""
    p = env._p
    saved_j = [p.getJointState(env.robot_id, j)[:2] for j in range(p.getNumJoints(env.robot_id))]
    g = env.gripper.body
    saved_g = (p.getBasePositionAndOrientation(g), [p.getJointState(g, j)[:2] for j in range(p.getNumJoints(g))])
    q = p.calculateInverseKinematics(env.robot_id, env.tip_link_id, TUCK_TIP,
                                     p.getQuaternionFromEuler(env.home_ee_euler), maxNumIterations=200)
    for jid, val in zip(env.joint_ids, q):
        p.resetJointState(env.robot_id, jid, val)
    ee_pos, ee_orn = p.getLinkState(env.robot_id, env.ee_link_id, computeForwardKinematics=True)[4:6]
    inv_pos, inv_orn = p.invertTransform([0, 0, -0.07], p.getQuaternionFromEuler([0, 0, np.pi / 2]))
    gp, go = p.multiplyTransforms(ee_pos, ee_orn, inv_pos, inv_orn)   # 夹爪按约束的相对位置跟过去
    p.resetBasePositionAndOrientation(g, gp, go)
    return saved_j, saved_g


def _untuck_robot(env, saved):
    p = env._p
    saved_j, ((gpos, gorn), saved_gj) = saved
    for j, (pos, vel) in enumerate(saved_j):
        p.resetJointState(env.robot_id, j, pos, vel)
    p.resetBasePositionAndOrientation(env.gripper.body, gpos, gorn)
    for j, (pos, vel) in enumerate(saved_gj):
        p.resetJointState(env.gripper.body, j, pos, vel)


def render(env, size=480, view="top", noise=True, rng=None, hide_robot=True, robot="hide"):
    """渲染一张 RGB-D 图像，同时返回分割图和相机参数。

    robot：拍照时机器人怎么处理（中间都不推进物理仿真，拍完立刻恢复，对仿真没有影响）
      "hide"：机械臂和夹爪瞬间移到地下 5 米（画面里没有机器人，模型不知道底座在哪）
      "tuck"：机械臂瞬间摆成收起姿态，停在底座上方、不挡桌面（配合 view="topwide"，底座和手臂出现在画面上沿）
      "keep"：保持原样（可能挡住物体）
    相当于 MOKA 里"每次看图之前机器人先回到不挡视线的姿态"，省去真的运动过去的时间。
    hide_robot=False 等价于 robot="keep"（兼容旧代码）

    返回 dict：
      color  (H, W, 3) uint8   彩色图
      depth  (H, W)    float32 每个像素沿相机 z 轴的距离（米）
      seg    (H, W)    int32   每个像素属于哪个物体（pybullet 的物体 id，背景是 -1）
      K      (3, 3)            内参：fx = fy = f，主点在图像中心
      R, t                     外参：相机坐标 → 世界坐标，world = R @ cam + t
    """
    p = env._p
    f = size / 2.0 if view == "front" else size / 2.0 / 0.47   # 焦距（像素）。front 视场角 90°（和官方一样）；top 视野约 0.7 m，topwide 约 0.9 m
    K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], np.float32)
    R, t = camera_pose(view)
    lookdir = R @ np.array([0, 0, 1], np.float32)       # 相机 z 轴 = 视线方向
    updir = R @ np.array([0, -1, 0], np.float32)        # 相机 y 轴朝下，所以"上"是 -y
    viewm = p.computeViewMatrix(t, t + lookdir, updir)
    fov = np.degrees(2 * np.arctan((size / 2) / f))
    projm = p.computeProjectionMatrixFOV(fov, 1.0, ZNEAR, ZFAR)
    if not hide_robot:
        robot = "keep"
    moved, tucked = [], None
    if robot == "tuck":
        tucked = _tuck_robot(env)
    if robot == "hide":
        for body in (env.robot_id, env.gripper.body):
            pos, orn = p.getBasePositionAndOrientation(body)
            moved.append((body, pos, orn))
            p.resetBasePositionAndOrientation(body, [pos[0], pos[1], pos[2] - 5], orn)
    try:
        _, _, color, zbuf, seg = p.getCameraImage(
            width=size, height=size, viewMatrix=viewm, projectionMatrix=projm, shadow=1,
            flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    finally:
        for body, pos, orn in moved:
            p.resetBasePositionAndOrientation(body, pos, orn)
        if tucked is not None:
            _untuck_robot(env, tucked)
    color = np.array(color, np.uint8).reshape(size, size, 4)[:, :, :3]
    zbuf = np.array(zbuf, np.float32).reshape(size, size)
    depth = 2 * ZNEAR * ZFAR / (ZFAR + ZNEAR - (2 * zbuf - 1) * (ZFAR - ZNEAR))   # OpenGL 深度缓冲 → 真实距离
    seg = np.array(seg, np.int64).reshape(size, size)
    seg = np.where(seg >= 0, seg & ((1 << 24) - 1), -1).astype(np.int32)        # 去掉高位的 link 编号
    if noise:                                   # 和官方一样加一点传感器噪声
        rng = rng or np.random.RandomState(0)
        color = np.clip(color.astype(np.int32) + rng.normal(0, 3, color.shape), 0, 255).astype(np.uint8)
        depth = depth + rng.normal(0, 0.003, depth.shape).astype(np.float32)
    return dict(color=color, depth=depth.astype(np.float32), seg=seg, K=K, R=R, t=t, view=view)


# ------------------------------------------------------------------ 像素 ↔ 3D
def pixel_to_world(u, v, cam, win=2):
    """像素 (u 向右, v 向下) + 深度 → 世界坐标。深度取周围 (2·win+1)² 个像素的中位数，抗噪声。"""
    H, W = cam["depth"].shape
    u0, u1 = max(0, int(u) - win), min(W, int(u) + win + 1)
    v0, v1 = max(0, int(v) - win), min(H, int(v) + win + 1)
    d = float(np.median(cam["depth"][v0:v1, u0:u1]))
    K = cam["K"]
    x = (u - K[0, 2]) * d / K[0, 0]             # 针孔模型：像素偏离中心的距离 × 深度 / 焦距
    y = (v - K[1, 2]) * d / K[1, 1]
    return cam["R"] @ np.array([x, y, d], np.float32) + cam["t"]


def point_cloud(cam):
    """整张深度图 → 每个像素的世界坐标 (H, W, 3)"""
    H, W = cam["depth"].shape
    v, u = np.mgrid[0:H, 0:W]
    d, K = cam["depth"], cam["K"]
    cam_pts = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1)
    return cam_pts @ cam["R"].T + cam["t"]


def object_xyz(mask, cam):
    """用整个物体的 3D 点估计物体中心：x、y 取包围盒中心，z 取最高点。
    为什么不用"掩码在图上的中心 → 换算 3D"：斜着看时，看得见的是方块的顶面 + 朝向相机的侧面、碗的内壁，
    图上的中心会偏向这些面，换算出来能差 1.5–3.5 厘米；用 3D 点的包围盒中心只差 1–10 毫米。"""
    pts = point_cloud(cam)[mask]
    xy = (pts[:, :2].min(0) + pts[:, :2].max(0)) / 2
    return np.array([xy[0], xy[1], pts[:, 2].max()], np.float32)


def world_to_pixel(xyz, cam):
    """世界坐标 → 像素（上面的逆过程，用来检查）"""
    c = cam["R"].T @ (np.asarray(xyz, np.float32) - cam["t"])
    K = cam["K"]
    return K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]


# ------------------------------------------------------------------ 标记
def object_masks(env, cam, names):
    return {n: cam["seg"] == env.obj_name_to_id[n] for n in names}


def _farthest_points(pts, k, start):
    chosen = [start]
    d = np.linalg.norm(pts - start, axis=1)
    for _ in range(k):
        i = int(np.argmax(d))
        chosen.append(pts[i])
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return chosen[1:]


def candidates(masks, k_contour=0, min_pixels=15):
    """每个物体的候选点：掩码中心 + （可选）轮廓上最远点采样的 k 个点。
    返回列表 [(标签, 物体名, u, v)]，标签 P1、P2……按从左到右排序，这样编号本身不泄露物体名。"""
    out = []
    for name, m in masks.items():
        vs, us = np.nonzero(m)
        if len(us) < min_pixels:                # 被挡住或出画了
            continue
        center = np.array([us.mean(), vs.mean()])
        pts = [center]
        if k_contour:
            edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
            ev, eu = np.nonzero(edge)
            pts += _farthest_points(np.c_[eu, ev].astype(float), k_contour, center)
        out += [(name, float(p[0]), float(p[1])) for p in pts]
    out.sort(key=lambda c: c[1])
    return [(f"P{i + 1}", n, u, v) for i, (n, u, v) in enumerate(out)]


def grid_tiles(size, n=5):
    """n×n 网格每格的中心像素。列 a.. 从左到右，行 1.. 从下到上。"""
    step = size / n
    return {f"{chr(97 + c)}{r + 1}": ((c + 0.5) * step, size - (r + 0.5) * step) for c in range(n) for r in range(n)}


def draw_marks(color, cands=(), grid_n=5, show_grid=True):
    """把候选点和网格画到图像上（返回新图像，不改原图）"""
    import cv2
    img = color.copy()
    H = img.shape[0]
    if show_grid:
        step = H / grid_n
        for i in range(1, grid_n):
            x = int(round(i * step))
            cv2.line(img, (x, 0), (x, H), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(img, (0, x), (H, x), (255, 255, 255), 1, cv2.LINE_AA)
        for lab, (u, v) in grid_tiles(H, grid_n).items():      # 每格左下角写格名，深色底，浅色地面上也看得清
            x0, y0 = int(u - step / 2 + 3), int(v + step / 2 - 4)
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(img, (x0 - 2, y0 - th - 2), (x0 + tw + 2, y0 + 3), (60, 60, 60), -1)
            cv2.putText(img, lab, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    for lab, _, u, v in cands:
        c = (int(round(u)), int(round(v)))
        cv2.circle(img, c, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, c, 5, (0, 0, 0), 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x0, y0 = c[0] + 7, c[1] - 7
        cv2.rectangle(img, (x0 - 2, y0 - th - 3), (x0 + tw + 2, y0 + 3), (0, 0, 0), -1)
        cv2.putText(img, lab, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img
