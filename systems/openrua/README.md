# OpenRUA：让编程 agent 直接操作机器人

阶段 5（Robot-Use Agent）的第二个复现系统，2026-12-21 完成。

> **关于步数上限**：本文的成功按该系统自带的预算判定。仓库首页把所有系统统一按 LIBERO-PRO 官方步数上限重判：OpenRUA 是 2/8（只有开炉子和关炉子在上限内），自带的 25 分钟预算下是 6/8。OpenRUA 并不知道有这个上限。


## 1. 它是什么

OpenRUA（arXiv 2610.02459，UCL + CMU，2026-10，Apache 2.0，github.com/terminalworld/OpenRUA）把机器人当成编程 agent 的"工具"。它不提供为任务定制的函数，只做三件事：

- 把机器人（仿真或真机）和 ROS 2、MoveIt 2 放进 Docker 容器；
- 给 agent 一个终端和一个工作区：机器说明书 `machine.yaml`、四份文档、6 个与任务无关的通用小工具（拍照、像素换算成世界坐标、末端位姿 IK、关节轨迹、夹爪、底盘）；
- 让现成的编程 agent（Claude Code / Codex）自己读文档、看图、动手，并把全过程录下来。

论文结果（Claude Code + Opus 5）：CaP-Bench 99.0%，LIBERO-PRO 87.0%。

**和 CaP-X 的区别**：CaP-X 给模型 8 个人写的高层函数，物体位置直接读仿真器真值；OpenRUA 不给真值，物体在哪要 agent 自己看图、用深度换算。所以准确的说法是"零**任务定制**抽象"，不是"零抽象"。

## 2. 我们的配置

| 项 | 值 |
|---|---|
| OpenRUA | 0.33.3（pip，独立 venv，Python 3.12） |
| 镜像 | sim-libero_pro 18.6 GB、sandbox-jazzy 4.9 GB、sim-base-jazzy 3.7 GB、proxy 12 MB |
| agent | Codex CLI 0.179.0（沙箱镜像内） |
| 模型 | GPT-5.6 Sol，推理强度 high，ChatGPT 订阅登录 |
| 基准 | LIBERO-PRO，每格种子 0，每回合 agent 工作上限 25 分钟（论文协议默认 240 分钟） |
| 网络 | 只放行模型服务（model-only），agent 不能上网搜 |

和论文不同：论文主结果用 Claude Code + Opus 5，我们用 Codex + GPT-5.6 Sol。

## 3. 怎么跑

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -U 'openrua>=0.4.1' && uv pip install 'openrua[demo]==0.33.3'
openrua build sandbox --distro jazzy --agent claude-code --agent codex
openrua build proxy && openrua build --bench libero_pro
openrua doctor panda --bench libero_pro --agent codex
openrua bench --config libero_pro --agent codex --run-id <名字> \
  --task-suite libero_object_swap --task-ids 7 --seeds 0 \
  --operator agent --record --wall-clock-min 25
openrua demo <回合目录> --pace 3            # 左终端右相机的演示视频
python3 make_replay.py <回合目录> <输出目录> --reencode   # 交互式回放网页
```

**踩过的坑**

- Docker 要用官方 apt 源安装；加入 docker 组后要重新登录。旧的 tmux 服务器是加组之前启动的，里面没有 docker 权限。
- `bench` 不加 `--agent` 时用配置默认的 claude-code，没登录就在启动前被拦下，`--operator none` 也一样。
- `bench` 跑的时候屏幕几乎不输出东西；看进度要用 `sudo docker logs` 看 sim 容器的 `[fjt]` 行。
- 额度用完时，`result.json` 记成 `self_finished` + `success=False`，不是 anomaly，`SUMMARY.md` 会把它算成 agent 失败。统计前要检查记录里有没有 "usage limit"。
- 偶发启动检查失败（伺服、夹爪接口没准备好），记为 anomaly，重跑即可。
- `rollout.jsonl` 里有账号 id，不要原样公开。
- 11 个回合（输入约 1900 万 token，98% 命中缓存）约 6 小时就用完了一个订阅周期的额度。

## 4. 实验和结果

### E0 场景检查（`--operator none`，不耗额度）
LIBERO-PRO 的 `task` 扰动是"场景不变、换指令，目标变成原场景的干扰物"。`object_task` 4 用的就是原版 LIBERO-Object 任务 4 的场景、指令换成拿牛奶，正是阶段 3 可引导性探针里的"换名"情况。

### E1 稳定性：牛奶 `object_swap` 7，种子 0–4
图：[e1_codex_milk_timelines.png](../../docs/figures/e1_codex_milk_timelines.png)；表：[e1_codex_milk_trials.csv](../../results/e1_codex_milk_trials.csv)。

| 种子 | 轮数 | agent 工作 | 机器人运动 | 闭合夹爪 |
|---|---|---|---|---|
| 0 | 36 | 335 s | 32.5 s | 1 |
| 1 | 98 | 1001 s | 108.0 s | 4 |
| 2 | 37 | 374 s | 34.5 s | 1 |
| 3 | 56 | 651 s | 57.8 s | 2 |
| 4 | 47 | 536 s | 45.0 s | 1 |

5/5 成功，每次都是 agent 自己宣布完成、裁判也判成功。9 次闭合夹爪里有 4 次没抓起来，都是抬起来拍照后自己发现、重抓成功。

### E2 难度切片：4 类任务 × 2 种扰动，各 1 个回合
图：[e2_codex_cells_timelines.png](../../docs/figures/e2_codex_cells_timelines.png)；表：[e2_codex_cells.csv](../../results/e2_codex_cells.csv)。

| 类别 | swap | task |
|---|---|---|
| 牛奶（object） | 成功 | 成功（抓 4 次） |
| 碗（spatial） | 成功 | 成功 |
| 炉子（goal） | 开：成功 | 关：裁判第 347 s 判成功，agent 没察觉，超时 |
| 两件物体（10） | 放进 1/2，超时 | 放进 1/2，超时 |

裁判判定 6/8。两件物体那两格的失败有一部分是 25 分钟上限造成的，不能直接和论文的成功率比较。

### E4 同一个牛奶场景，四种做法
视频：[renamed_milk_vla_vs_agents.mp4](../../docs/media/renamed_milk_vla_vs_agents.mp4)（思考时间已剪掉，只保留机器人动作）。

| | SmolVLA（阶段 3） | CaP-X 专家 | CaP-X + Qwen3.5-9B | OpenRUA + Codex |
|---|---|---|---|---|
| 谁决定怎么做 | 训练好的网络 | 人写代码 | 9B 小模型写代码 | 旗舰模型 |
| 物体位置从哪来 | 网络自己从图像里学 | 仿真器真值 | 仿真器真值 | 看图 + 深度自己换算 |
| 原任务成功 | 48/50（10 个场景原指令合计） | 3/3 | S1 0/3，B 组 1/3 | 5/5 |
| 换名场景 | 0/5（阶段 3 三个 VLA 合计 4/400） | — | — | 1/1 |
| 视频里机器人动作时长 | 6.1 s | 5.8 s | 19.9 s | 32.6 s（中位数 45 s） |
| 大模型思考 | 无 | 无 | 9 次调用 | 约 5–17 分钟 / 回合 |
| 每回合 token | 0 | 0 | 本地模型，没有统计 | 输入 0.5–8M（98% 左右命中缓存） |

注意：视频里每个系统只放一个成功的回合，用来展示过程，不代表成功率。场景也不完全相同：阶段 3 是原版 LIBERO，另外两个是 LIBERO-PRO。

## 5. 看到了什么

1. **单件抓放、空间关系、旋钮都很稳**，包括 VLA 做不到的换名场景。VLA 把名字和训练时的抓取位置绑在一起；agent 是先看图找到物体再去抓，所以场景换了也不影响。
2. **慢和贵是代价**：机器人真正在动的时间只占约 1/10，其余都在思考，思考时仿真暂停。真机上不能暂停，这是 RUA 上真机的主要障碍之一。
3. **反复出现的物理坑**：控制器在低位姿时末端停在目标上方 3–4 cm；夹爪的返回值总是 0（要改读 `/joint_states`）；深度测量量到物体靠近相机的那个面，而不是中心；圆柱形罐子抓不稳、会滚。agent 每个回合都要重新发现这些，下一回合又全部忘掉。
4. **Codex 几乎不写程序**：没有回合在工作区留下 `.py` 文件，只有零星几条单行 `python3 -c`。论文里 Claude Code + Opus 5 在约 96% 的回合里写了测量程序和运动控制程序。差别可能来自 harness，也可能来自模型，没有拆开验证。
5. **验证取决于结果能不能看见**：开炉子能看到炉圈变红，所以确认得很快；关炉子没有明显的视觉信号，agent 在第 347 s 已经成功却没察觉，又白白试了 19 分钟。
6. **认错物体**：第一次跑两件物体时，agent 把番茄沙司罐当成字母汤放进了篮子；重跑时认对了。看得见物体，不等于把名字和物体对上了。
7. **记账和基础设施会伪装成 agent 失败**（额度用完、启动检查失败）。必须读记录才能区分。

## 6. 限制

- 每格只跑了 1 个种子（牛奶 5 个），数字只能当作观察，不是统计结论；
- 用的是 Codex + GPT-5.6 Sol，不是论文的 Claude Code + Opus 5，模型和 harness 的影响混在一起；
- 25 分钟上限比论文协议严格得多；
- 只在仿真里跑过。
