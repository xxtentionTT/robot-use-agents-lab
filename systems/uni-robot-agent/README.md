# uni-robot-agent 复现笔记（阶段 5 · B4）

日期：2026-12-22　机器：Ubuntu 22.04，RTX 4090 48 GB
仓库：[Open-RUA/uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent)（PyPI 0.2.0，MIT）　论文：arXiv 2611.01560

## 1. 它是什么

uni-robot-agent 是清华和 UC Berkeley 的"统一框架"（harness）。它不提出新的机器人算法，而是把系统拆成有接口的几层，每层都能单独换：

- 模型服务商 → **Provider 网关**（协议转换 + 每次请求原样记录，可导出 SFT 数据）
- **Agent 运行时**（直接用 Codex / Claude Code 的 SDK）
- **共享机器人工具**（MCP + 调度器；Direct / Clean / Hybrid / 代码模式四套）
- **HTTP 服务**（环境、VLA 动作模型、SAM3 感知各一个进程）
- **环境集成**（RoboDojo、LIBERO / LIBERO-PRO、RoboTwin、真机 Piper-X 等）

四条设计原则：统一、高效（机械臂动的时候模型接着想）、真实（只给 RGB + 相机标定，不给深度和裁判反馈）、模块化。

在动作通路四级里，默认的 Direct 模式属于**第 3 级：每次调用给一个末端位姿**。比 ORA（第 2 级，手写工具，自带抓取和运动规划）少一层人写的抽象，比 OpenRUA（第 4 级，ROS 2 原生接口）多一层。

## 2. 我们的配置

| 项 | 值 |
|---|---|
| 规划器环境 | `agent-env`：Python 3.11，`uni-robot-agent==0.2.0`（自带 codex 0.147.0） |
| 仿真环境 | `lp-env`：Python 3.11，`uni-robot-agent-runtime[benchmarks]==0.2.0`，robosuite 1.4.0，mujoco 3.3.0，bddl 1.0.1，torch 2.7.0 |
| 基准 | LIBERO-PRO（检出钉在 eafdb80），种子 0，初始状态 0 |
| 工具 | Direct，关 SAM3（`--no-sam3`），无深度图 |
| 步数上限 | LIBERO-PRO 官方值：spatial 220 / object 280 / goal 300 / libero_10 520（20 Hz） |
| 模型 A | Codex 订阅登录，gpt-5.6-sol，推理 high（和 OpenRUA 那次相同） |
| 模型 B | DeepSeek `deepseek-flash`，推理 low，经网关（和 ORA 那次相同） |

## 3. 安装和运行时踩的坑

1. **两个环境不能和 ORA 共用**：uni 要求 robosuite 正好 1.4.0（ORA 是 1.4.1），LIBERO-PRO 钉的版本也不同。PRO 的 bddl / init 文件可以从 ORA 已下载的数据复制（`prep_pro_data.sh`）。
2. **仿真服务先建环境、后开端口**：服务启动后日志里没有"就绪"字样，直接连会报 `Connection refused`。要先循环问 `/info`，通了再启动规划器。
3. **指令扰动格子给错指令（框架 bug）**：libero_pro 服务用 `task.language` 当指令，这是从 bddl **文件名**推出来的；而 LIBERO-PRO 的 `*_task` 套件保留原文件名、只改 bddl 里的 `(:language ...)` 和目标条件。结果 agent 拿到的是原任务：

   | 格子 | 框架给的指令 | 裁判实际要求 |
   |---|---|---|
   | object_task 4 | 拿番茄酱 | 拿牛奶 |
   | spatial_task 0 | 两者之间的碗 | 不在两者之间的碗 |
   | goal_task 7 | 打开炉子 | 关掉炉子 |
   | libero_10_task 0 | 字母汤 + 番茄酱 | 奶油奶酪 + 番茄酱 |

   ORA 专门处理过这个问题。我们用框架自带的 `--instruction` 参数，对 `*_task` 格子传 bddl 里的指令，框架代码一行不改（`task_language.py` + `run_ura_e2.sh`）。
4. **Codex 额度用完的样子**：会话几秒内结束，没有任何 assistant 消息，框架报 `Codex session ended without output`（`failure_category = agent_stopped_early`，`error` 字段为空）；Codex 日志里 `token_count.info` 是 null，`rate_limits.limit_id = premium`。批量脚本遇到连续 2 格这样就停下。
5. `~/.codex/config.toml` 默认模型 gpt-6.3-astra 在 ChatGPT 账号的 Codex 里不能用。uni 跑回合时会显式指定模型，不受影响。
6. **走 Codex 订阅时没有训练数据**：不经过网关，存不了 `train.jsonl`。走 DeepSeek（经网关）每格都有。
7. **原始数据很大**：一个回合的逐步截图和环境快照有 100 多 MB，用 `process_ura_e2.py` 在本机整理成视频 + 表 + 精简文本，8 格 1.3 GB → 9 MB。

## 4. 怎么跑

```bash
cd ~/rua/ura
bash prep_pro_data.sh                         # 一次性：复制 PRO 数据并检查
bash run_ura_e2.sh codex                      # 或 deepseek（先在本终端 export UNI_ROBOT_AGENT_API_KEY）
~/rua/ORA/.venv/bin/python process_ura_e2.py deepseek   # 整理成小包
```

## 5. 结果

### U0 冒烟（原版 LIBERO-Object 任务 7，牛奶，Codex）

成功，442 s，用 220 / 280 步。

- 第一次 `move` 在 236.7 s，之前在读 5 份技能说明、做三角测量（第 1 次被拒：误差 13.43 / 38.78 px，上限 3 px，两个视角点在了不同物体上）、执行 14 条 shell 命令放大 256 px 的图像。
- 14 次 `move` 里只有 6 次到达目标：Codex 每次给的步数上限很小（6–24），一段路要分好几次走。
- 每次 `move` 后立刻 `wait_for_tool`，单次动作约 1 s，没用上"边动边想"。

图：[ura_u0_milk_timeline.png](../../docs/figures/ura_u0_milk_timeline.png)、[ura_u0_triangulation.png](../../docs/figures/ura_u0_triangulation.png)

### U1 Codex × 4 格（剩下 4 格因额度未跑）

| 格子 | uni + Codex | 步数 | OpenRUA + Codex | ORA + DeepSeek |
|---|---|---|---|---|
| 牛奶 swap 7 | 成功 437 s | 141 / 280 | 成功 335 s | 成功 129 s |
| 牛奶 task 4 | 成功 563 s | 250 / 280 | 成功 723 s | 成功 204 s |
| 碗 swap 0 | **失败**：步数用完时正在松手 | 220 / 220 | 成功 563 s | 成功 117 s |
| 碗 task 0 | 中断：Codex 额度用完 | 201 / 220 | 成功 533 s | 成功 964 s |

碗 swap 0：前 3 次抓取夹爪几乎合拢（空抓），agent 自己发现并重抓；第 4 次抓住、放到盘子上，正在张开夹爪时第 220 步到了，裁判判失败。agent 看图后报告"已放好"，属于误报。

图：[ura_e2_codex_4cells.png](../../docs/figures/ura_e2_codex_4cells.png)

### U2 DeepSeek × 8 格（和 ORA 同模型，只换框架）

| 格子 | uni + DeepSeek | 步数 | ORA + DeepSeek |
|---|---|---|---|
| 牛奶 swap 7 | 成功 300 s | 187 / 280 | 成功 129 s，133 步 |
| 牛奶 task 4 | 成功 314 s | 153 / 280 | 成功 204 s，190 步 |
| 碗 swap 0 | 成功 196 s | 150 / 220 | 成功 117 s，169 步 |
| 碗 task 0 | **失败**：agent 没说话就结束 | 20 / 220 | 成功 964 s，1309 步 |
| 开炉子 swap 7 | 成功 148 s | 148 / 300 | 成功 145 s，119 步 |
| 关炉子 task 7 | **失败**：夹住旋钮后 agent 没说话就结束 | 119 / 300 | 成功 80 s，108 步 |
| 两件 swap 0 | **失败**：步数用完，放进 1 件 | 520 / 520 | 成功 281 s，638 步 |
| 两件 task 0 | 成功 453 s | 335 / 520 | 成功 186 s，413 步 |

5/8 成功（ORA 8/8）。用时中位 275 s（ORA 165 s）。8 格输入 token 共 58.5M（98.8% 命中缓存），7 格多于 ORA。

图：[ura_e2_deepseek_8cells.png](../../docs/figures/ura_e2_deepseek_8cells.png)　视频：[uni_eight_cells.mp4](../../docs/media/uni_eight_cells.mp4)

## 6. 发现

1. **框架本身的代价看得见**：同一个 DeepSeek，ORA 更快、token 更少。ORA 一次 `move_pose` 规划走完整段，上下文也更短；uni 的 `move` 要模型自己分段走，每次调用带完整历史和图片。
2. **步数上限是真实约束**：uni 用 LIBERO-PRO 官方上限，两次失败（Codex 碗 swap、DeepSeek 两件 swap）都是步数用完。ORA 用的是 10000 步，它在两件 swap 用了 638 步、碗 task 用了 1309 步，换成官方上限也会失败。
3. **同一框架里换模型，差别也很大**：uni 里 DeepSeek 比 Codex 快、省步，碗 swap 一次抓住（Codex 空抓 3 次）。
4. **"空间接地"是最花时间的环节**：三角测量每格调用几次到几十次，被拒很常见（Codex 常一次并行提交几组候选点）。这和论文说的头号瓶颈一致。
5. **"边动边想"在这些短任务里基本用不上**：两种模型都是每次 `move` 后立刻 `wait_for_tool`，单次动作只有约 1 s。
6. **误报完成仍会发生**：框架不给裁判反馈，Codex 在碗 swap 0 看图后报告成功，实际回合已在松手途中结束。
7. **DeepSeek 两格"没说话就结束"**：最后一次 DeepSeek 调用 HTTP 200、正常完成（碗 task 那次输出 2882 token，其中推理 2784），但 Codex 没有收到工具调用或完成消息。原因未查（推测是回复格式，未证实）。

## 7. 限制

- 每格只跑一个种子，不能下统计结论。
- Codex 只跑了 4 格，其中 1 格被额度打断。
- 只用了 Direct 工具、关了 SAM3、没有深度图；没试 Clean、代码模式和 Hybrid（LIBERO-PRO 上没有现成的 Hybrid）。
- 三个系统的模型、工具、步数上限、提示词都不同，跨系统比较只能看方向。
