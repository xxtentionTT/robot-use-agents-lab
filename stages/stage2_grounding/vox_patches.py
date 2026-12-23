"""
VoxPoser + 新版 RLBench 的三个运行时补丁（都不改官方文件，在 import VoxPoser 的环境代码之前调用 apply()）

1. 关掉"关节力"观测：只动夹爪、手臂不动的那一步，RLBench 取观测时读关节力会报
   RuntimeError: No value available yet，紧接着 CoppeliaSim 段错误退出。VoxPoser 用不到关节力。
2. 目标位姿和当前位姿几乎一样时，跳过手臂动作，只执行夹爪动作：
   RLBench 会为"原地不动"规划一条长度为 0 的路径，PyRep 插值时除以 0（divide by zero），
   关节目标变成 NaN，路径永远走不完，程序卡死。官方 rlbench_env.py 的注释里也写了
   "we frequently run into zero division errors and failed path"。
3. 路径看门狗：沿路径每走一步检查一次，关节目标出现 NaN 或者步数超过上限，就停止这条路径
   （把关节目标设回当前位置），不再无限循环。
"""
import numpy as np

MAX_PATH_STEPS = 1000          # 正常的一段路径几十到几百步
POS_TOL = 0.002                # 2 mm 以内算"已经在目标位置"
QUAT_TOL = 0.01

counter = {"arm_skipped": 0, "path_aborted": 0}


def apply():
    import envs.rlbench_env as vox_env
    from pyrep.robots.configuration_paths.arm_configuration_path import ArmConfigurationPath
    from rlbench.observation_config import ObservationConfig

    # 1. 关节力
    _Environment = vox_env.Environment

    def environment_without_joint_forces(action_mode, **kw):
        oc = ObservationConfig()
        oc.joint_forces = False
        return _Environment(action_mode, obs_config=oc, **kw)

    vox_env.Environment = environment_without_joint_forces

    # 2. 原地不动时跳过手臂动作
    _action = vox_env.CustomMoveArmThenGripper.action

    def action(self, scene, act):
        arm = np.asarray(act[:7], dtype=float)
        tip = scene.robot.arm.get_tip()
        pos, quat = np.asarray(tip.get_position()), np.asarray(tip.get_quaternion())
        dq = min(np.linalg.norm(arm[3:] - quat), np.linalg.norm(arm[3:] + quat))   # q 和 -q 是同一个旋转
        if np.linalg.norm(arm[:3] - pos) < POS_TOL and dq < QUAT_TOL:
            counter["arm_skipped"] += 1
            self._prev_arm_action = arm.copy()
            self.gripper_action_mode.action(scene, np.asarray(act[7:]))
            return
        return _action(self, scene, act)

    vox_env.CustomMoveArmThenGripper.action = action

    # 3. 路径看门狗
    _step = ArmConfigurationPath.step

    def step_with_watchdog(self):
        self._watchdog_steps = getattr(self, "_watchdog_steps", 0) + 1
        done = _step(self)
        q = self._joint_position_action
        if (q is not None and not np.all(np.isfinite(q))) or self._watchdog_steps > MAX_PATH_STEPS:
            counter["path_aborted"] += 1
            self._arm.set_joint_target_positions(self._arm.get_joint_positions())
            self._path_done = True
            return True
        return done

    ArmConfigurationPath.step = step_with_watchdog
