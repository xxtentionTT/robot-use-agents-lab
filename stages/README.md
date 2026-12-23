# 前三个阶段

| 目录 | 内容 | 需要另外准备 |
|---|---|---|
| `stage1_planner` | 20 个桌面任务，8 种规划方法 | 官方 [Code as Policies](https://huggingface.co/spaces/jackyliang42/code-as-policies) 的仿真代码 |
| `stage2_grounding` | MOKA 移植到仿真；VoxPoser 运行、评测和补丁 | [MOKA](https://github.com/moka-manipulation/moka)、[VoxPoser](https://github.com/huangwl18/VoxPoser)、RLBench、CoppeliaSim 4.1 |
| `stage3_hierarchical_vla` | VLA 可引导性测试、两步串联、规划器加 VLA 闭环 | [LeRobot](https://github.com/huggingface/lerobot)、LIBERO、SmolVLA 或 π0.5 权重 |

本地大模型用 vLLM 提供 Qwen3.5-9B。DeepSeek 的 key 从环境变量 `DEEPSEEK_API_KEY` 读取。

## 阶段 1：大模型当规划器

![阶段 1](../docs/figures/stage1_success_heatmap.png)

任务分四类：简单分拣、叠放约束、空间推理、放置会失败。每格 15 个回合。Inner Monologue 每步都看结果，在会失败的任务上两个模型都是 15/15；空间推理上最好的是 DeepSeek 写代码，15/15。

## 阶段 2：空间接地

![MOKA](../docs/figures/stage2_moka_vs_text.png)

坐标从"文字直接给"换成"从图里指"，成功率没有显著变化：MOKA 26/60，文字坐标 29/60，McNemar p = 0.61。

![VoxPoser](../docs/figures/stage2_voxposer_modes.png)

VoxPoser 用补全接口 12/27，用聊天接口 0/27。

## 阶段 3：分层 VLA

![三个 VLA](../docs/figures/stage3_steerability_three_vlas.png)

换成场景里另一个物体的名字时，只有当它正好在自己的训练位置上，VLA 才拿得到；在别处时三个 VLA 分别是 0/200、0/200、4/200。

![小结](../docs/figures/stage3_summary.png)

| 接法（自训 SmolVLA） | 两件都放进篮子 |
|---|---|
| 一句话说两件事 | 0/50 |
| 两句话，手臂停在原处 | 0/100 |
| 两句话，中间回原位 | 80/100 |
| 间接指令直接给 VLA | 0/50 |
| Qwen 规划 + 词表和桌上名单 + 回原位 + 松手检测 | 40/50 |
