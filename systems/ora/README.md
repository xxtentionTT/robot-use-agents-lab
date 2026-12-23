# ORA（Open Robot-use Agent）复现记录

阶段 5 · Robot-Use Agent · 第三个复现的系统（前两个：CaP-X、OpenRUA）。日期：2026-12-21 / 22。

> **关于步数上限**：本文的成功按该系统自带的预算判定。仓库首页把所有系统统一按 LIBERO-PRO 官方步数上限重判：ORA 默认档是 6/8，自带的 10000 步预算下是 8/8。


## 1. ORA 是什么

- 仓库：github.com/fast-rua/ORA（原 hao-ai-lab/ORA），我们用的是 **v0.1.0，提交 ccd1801（2026-11-18）**。
- 一句话：**开源模型 + 手写的高层工具 + 监督者**。模型（默认 DeepSeek）不碰底层接口，只调用 ORA 定义好的工具：
  - 感知：`vision_ground` / `vision_segment`（SAM3 分割）、`grasp_plan`（Contact-GraspNet 抓取候选）、`geometry_query`（像素↔世界坐标、深度）
  - 计算：`compute`（受限的几何计算，模型自己写算式）
  - 动作：`move_pose` / `move_to`（cuRobo V2 规划 + OSC 直线执行）、`set_gripper`、`wait_ticks`、`recover_pose`
  - 生命周期：`check_task`（查询官方判定，只返回真 / 假）、`finish_episode`、`report_issue`
- 三方分工：agent 决定看什么、试什么；**监督者**审核每个动作提议、决定怎么执行；**环境的官方评测器**决定成功与否（模型说"做完了"不算数）。
- 在我们的"动作通路四级"里属于**第 2 级：手写工具**（OpenRUA 是第 4 级：只给原生接口）。
- 论文 / README 成绩（DeepSeek-V4.1-Flash 零样本）：LIBERO-Pro 87.5%（代码模式）/ 85.4%（逐个调用工具）。

## 2. 我们的配置

| 项 | 值 |
|---|---|
| 机器 | Ubuntu 22.04，RTX 4090 48 GB，驱动 580.196（作者只在 24.04、Blackwell / Hopper 上验证过） |
| 模型 | 默认配置 `deepseek_flash_openai_low_16k_v1`：deepseek-flash，推理强度 low，单次输出 ≤16K，支持图片 |
| key | 只在自己终端 `export DEEPSEEK_LOW_API_KEY=...`，不用 `ora providers key`（会存盘） |
| 档位 | `zero_shot`（默认，有 `check_task`）和 `zero_shot_no_check`（RunSpec 顶层加 `"result_tier": "zero_shot_no_check"`） |
| 预算（默认） | 最多 80 个动作、200 次模型调用、10000 个控制步（= 500 s 仿真）、6 h 墙钟 |
| 种子 | 0（第 0 个初始状态），和 OpenRUA E1 / E2 同格 |

## 3. 安装（以及两个坑）

```bash
# Node 22（Ubuntu 自带的太旧），装到 ~/.local，不用 sudo
curl -fsSL https://nodejs.org/dist/v22.20.0/node-v22.20.0-linux-x64.tar.xz | tar -xJ -C ~/.local --strip-components=1
cd ~/rua/ORA
uv sync --all-extras --locked
npm ci --prefix ora-pi --prefer-offline --no-audit --no-fund
uv run --locked ora doctor
./scripts/ora setup --env libero --cuda-home ~/cuda-12.8.1 --dry-run   # 先预演
./scripts/ora setup --env libero --cuda-home ~/cuda-12.8.1             # 正式
```

**坑 1：RoboDojo 资源钉住的版本在 Hugging Face 上已失效（`not our ref`）。**
- ORA 把 RoboDojo 资源钉在 HF 数据集 `RoboDojo-Benchmark/RoboDojo` 的提交 `1127bda…`（`setup_runtime.py` 第 21 行）。
- 验证：HF 接口对 `1127bda…` 和更早的钉点 `a14409d7…` 都返回 `Invalid rev id`；服务器上只有 main（`7289160`，2026-12-01）和 69 个 PR 引用；但当前 main 上 `Assets/Robots/x5/robot_config.yml` 的 SHA-256 和 ORA 记录的完全一致 → 判断：数据集 git 历史被重写（12 月 1 日那轮"腾出存储空间"的清理），内容没变、编号变了。
- **LIBERO 根本不用这 66 GB 资源**：LIBERO 回合只要求 `LIBERO_PRO_*`、`CUROBO_V2_ROOT/PYTHON`、`ORA_TIMING_PYTHON`（`libero_pro/run_cell.py`），只是借 RoboDojo 的 Python 环境跑 cuRobo V2。
- 解决（不改 ORA 代码）：跳过资源，其余按单卡指南 §9 手动装：
  ```bash
  P=~/.local/share/ora/gpu; R=$P/robodojo-runtime
  # 源码和 Isaac Sim SDK 在失败那次已经并行装完
  ./scripts/setup-robodojo resolve --root $R && ./scripts/setup-robodojo packages --root $R
  uv venv --python 3.11 $P/envs/motion-timing
  uv pip install --python $P/envs/motion-timing/bin/python <源码 TIMING_PINS 里的 15 个包>
  ./scripts/ora setup --env perception --cuda-home ~/cuda-12.8.1   # 写入感知服务那部分 .env
  # 再手动追加 9 个变量：LIBERO_PRO_PYTHON/ROOT/DATA_ROOT、MUJOCO_GL、PYOPENGL_PLATFORM、
  # TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD、CUROBO_V2_PYTHON/ROOT、ORA_TIMING_PYTHON（值见源码 env_keys）
  uv run --locked ora doctor --env libero_pro
  ```
- SAM3 不需要 HF 权限：ORA 从 ModelScope 下载 `sam3.pt`（3.45 GB，校验 SHA-256）。

**坑 2：无查询档里 `finish_episode` 会报内部错误。**
- `tools/finish_episode/tool.py` 第 27–28 行：LIBERO 的工具面带 `faithful_check_task`，`finish_episode` 内部会调用 `check_task`；无查询档禁用了它 → `internal_tool_error: check_task capability disabled`。
- 7 个成功的无查询档回合，agent 都没法正常报告完成（几次改报 `abort`）；官方判定不受影响（判定权在环境）。

## 4. 怎么跑

- 单个回合（交互界面）：`./scripts/ora run --env libero --task libero_object_swap/7 --seed 0 --confirm-launch`，在任务列表里按 Enter。`http://127.0.0.1:<端口>/live` 是实时相机画面。
- 批量（无界面）：`prep_e2.sh` 生成 RunSpec（每格两档；无查询档要换 `config` 和 `launch_admission.cell_id`，因为每格只允许一次尝试），`run_e2.sh` 逐份 `ora launch SPEC --yes` 并等封存。
- 记录在 `outputs/ora-interactive/runs/<run_id>/`（单回合 85 MB 到几百 MB）。本机用 `process_e2.sh` 处理成小文件：`transcript.txt/json`、`replay/`（回放网页 + 视频）、`run/`（结果、指标、事件、回执）。
- 回放网页用"回放时钟"：思考时按墙钟、机器人运动时按仿真时间（ORA 的仿真比真实时间快，按墙钟运动会一闪而过）。

## 5. 结果

### E1：牛奶 `libero_object_swap/7` 种子 0（默认档）
成功；18 次模型调用、7 个动作、整回合 129 s；机器人运动 6.65 s；输入 1.21M token（缓存 89%），输出 13.0k（思考 10.9k）。判定成功时牛奶还在夹爪里（LIBERO 的"在篮子里"不检查松手）。初始画面和 OpenRUA E1 种子 0 一致（相机分辨率不同）。

### E2：8 格 × 2 档（种子 0），对照 OpenRUA + Codex（GPT-5.6 Sol）

| 格子 | ORA 默认档 | ORA 无查询档 | OpenRUA + Codex |
|---|---|---|---|
| 牛奶 swap 7 | ✅ 18 调用 / 129 s | ✅ 16 / 108 s | ✅ 36 轮 / 335 s |
| 牛奶 task 4（换名） | ✅ 19 / 204 s | ✅ 27 / 235 s | ✅ 72 / 723 s |
| 碗 swap 0（在两者之间） | ✅ 16 / 117 s | ✅ 27 / 220 s | ✅ 39 / 563 s |
| 碗 task 0（不在两者之间） | ✅ 101 / 964 s | ❌ 49 / 433 s | ✅ 42 / 533 s |
| 开炉子 swap 7 | ✅ 15 / 145 s | ✅ 29 / 217 s | ✅ 21 / 321 s |
| 关炉子 task 7 | ✅ 15 / 80 s | ✅ 16 / 138 s | 裁判 347 s 判成功，agent 没察觉，跑到 25 min 上限 |
| 两件物体 swap 0 | ✅ 34 / 281 s | ✅ 39 / 282 s | 1/2，到上限 |
| 两件物体 task 0 | ✅ 36 / 186 s | ✅ 27 / 140 s | 1/2，到上限 |
| 合计 | **8/8**，中位 166 s | **7/8**，中位 219 s | 5/8 + 1 漏报，中位 643 s |

- token（含 E1）：默认档 8 回合输入 33.0M（缓存 31.1M）、输出 397k；无查询档 8 回合输入 23.4M（缓存 21.8M）、输出 287k。
- 表：[ora_e2_runs.csv](../../results/ora_e2_runs.csv)（16 回合）、[ora_e2_cells_vs_openrua.csv](../../results/ora_e2_cells_vs_openrua.csv)（8 格三系统）；图：[ora_e2_vs_openrua_cells.png](../../docs/figures/ora_e2_vs_openrua_cells.png)。
- 视频：[ora_eight_cells.mp4](../../docs/media/ora_eight_cells.mp4)（8 格同播）。

### E4：并入跨系统对比视频（`compare_grid.py` 合成，思考时间剪掉，只按机器人动作时间播放）
- 同一牛奶任务，五个系统的机器人动作时长 SmolVLA 6.1 s、CaP-X 专家 5.8 s、CaP-X + Qwen 19.9 s、OpenRUA + Codex 32.6 s、**ORA 6.7 s**
- [renamed_milk_vla_vs_agents.mp4](../../docs/media/renamed_milk_vla_vs_agents.mp4)：换名场景（原任务 4 场景叫它拿牛奶）SmolVLA 6.7 s 失败、Codex 90.9 s 成功（抓 4 次）、**ORA 9.5 s 成功（抓 1 次）**
- [bowl_not_between.mp4](../../docs/media/bowl_not_between.mp4)：Codex 37.1 s 选对碗；ORA 默认档先拿错、查询后换碗（片段 70.3 s，含每段动作 0.1 s 衔接，实际运动 65.4 s）；ORA 无查询档拿错（只放到自以为成功为止，17.6 s）
- 阶段 3 SmolVLA 的片段这次加了 `hflip` 翻正（原视频左右镜像保存）；ORA 片段由 `ora_motion_clip.py` 从回放视频里剪出
- 每个系统只放一个回合，只展示过程；成功率以表为准

## 6. 发现

1. **快**：同一批格子，ORA 单回合中位 166 s，Codex 643 s。机器人运动也短：牛奶 6.65 s（Codex 32.5 s），和 SmolVLA（6.1 s）、CaP-X 专家代码（5.8 s）同一量级。原因在设计：一次 `move_pose` 由 cuRobo 规划整段路径再直线执行；Codex 用 `ik_move` 小步挪 + 伺服微调。手写高层工具 vs 原生接口的差别。
2. **两件物体的任务** ORA 两档都在 2–5 分钟内完成，Codex 两格都只完成一半就到 25 分钟上限（注意：上限只约束了 Codex；ORA 的预算宽得多，但它没用上）。
3. **"不在两者之间"是语义难点**：两档 DeepSeek 都把"在盘子—小碗连线延长线上、但在线段外"的那个碗当成"不在两者之间"，拿错了；Codex 选对了。默认档把错碗放上盘子后 `check_task=false`，推翻判断、挪走错碗、换碗，最终成功（101 次调用、16 min）；无查询档自以为成功，`finish_episode` 又报错，最后用 0.002 m/s 的慢速移动**故意耗光 10000 步仿真预算**来结束回合。
   → `check_task` 的价值主要在告诉 agent "**还没成功**"。
4. **无查询档并不等于"没有判定信号"**：16 个回合全部由环境结束（`termination_authority: environment`）；成功那一刻回合在动作中途被终止，agent 看得到 `environment_terminated`；反过来"做完了环境却不结束"也是信号（失败那格 agent 的思考里用上了）。所以无查询档不能当作"真实机器人没有判定"的模拟，和 OpenRUA 也不是公平对比。这也解释了为什么 ORA 不会出现 OpenRUA 关炉子那种"漏报完成"。
5. **感知置信度很低也能成功**：`vision_ground` 的分数常在 0.0–0.1（例如手腕相机找篮子 0.07、场景相机找黑碗 0.04、找小碗 0.00），agent 靠换相机、深度和几何核对弥补。
6. DeepSeek 的思考过程（reasoning）全部可见，回放网页每次调用都能展开；Codex 的是加密的。

## 7. 限制

- 每格一个种子、一次运行；8/8 vs 7/8 不能说明档位的统计差异。
- 两边模型（DeepSeek-Flash low vs GPT-5.6 Sol high）、harness、工具、预算都不同，不是受控对比；OpenRUA 用的 LIBERO-PRO 版本和 ORA 钉的 `2b910b5` 可能不同（E1 格初始画面已核对一致，其他格未逐一核对）。
- 我们跳过了 RoboDojo 资源、手写了部分 `.env`：LIBERO 回合不受影响（自检和 16 个回合都通过），但 RoboDojo 任务在上游重新钉版本前跑不了。
- 只跑了逐个调用工具的模式；README 里的"代码模式"没有单独试。
