# Fast-RUA 复现记录

- 论文 arXiv 2612.06021，代码 [roboterax/Fast-RUA](https://github.com/roboterax/Fast-RUA) @ `5fcb7f3`（Apache-2.0）
- 一句话：把一个 27B 模型专门训练成 Robot-Use Agent。只有一个 `python(code)` 工具，每轮写约 100 token 的短代码，不输出思考。

## 配置

| 项 | 值 |
|---|---|
| 机器 | Ubuntu 22.04，RTX 4090 48 GB |
| 服务 | vLLM 0.28.0，在线 FP8（27B 的 bf16 权重约 55 GB，放不进 48 GB），DFlash2 投机解码 |
| 感知 | SAM3 服务，约 3 GB 显存 |
| 评测 | 官方 harness 和网关，温度 1.0，LIBERO-PRO 官方步数上限 |

| 模型 | 权重版本 |
|---|---|
| 原版 Qwen3.8-27B（关闭思考） | `1d4bf0f`（官方 RL 配方指定的版本） |
| Fast-RUA-27B-SFT | `00c03a1` |
| Fast-RUA-27B-RL | `5b1079a` |

## 结果

**训练阶梯（LIBERO 40 个任务）**

| | 种子 20 | 种子 20 + 21 |
|---|---|---|
| 原版 | 0/40 | 未完成，不比较 |
| SFT | 28/40 | 61/80 = 76.2%（95% CI 65.9–84.2） |
| RL | 36/40 | 72/80 = 90.0%（95% CI 81.5–94.8） |

配对比较：只有 RL 成功 11 回合，只有 SFT 成功 0 回合（McNemar p = 0.001）。原版的种子 21 跑到第 17 回合时模型服务停了，所以只用种子 20。

- 种子 s 对应初始状态 s % 50，RL 训练用了全部 50 个初始状态。所以这里的 90% 是训练分布内的成绩，不是泛化。
- 论文说原版加 harness 在 LIBERO 上约 20%，我们测得 0/40。论文没写原版是否开了思考模式，差距原因没有确定。

**LIBERO-PRO 8 格，种子 0、20、21、22**：RL 版 28/32 = 87.5%（95% CI 71.9–95.0）。

**速度**：RL 版每轮中位 1.9 秒，成功回合中位约 20 秒。论文报告每轮不到 1 秒，我们没有达到。

![训练阶梯](../../docs/figures/fastrua_f3b_ladder.png)

## 失败在哪里

RL 版在两个种子上失败的是同样 4 个任务：抽屉里的碗选成柜顶那只；拉开的抽屉挡住拿碗的路；碗放进底层抽屉后关不上；SAM3 认不出微波炉。

![失败回合](../../docs/figures/fastrua_f3a_failures.png)

## 脚本

脚本假设工作目录是 `~/agent_ws/stage5/fastrua`，换地方时改 `env.sh` 和各脚本开头的 `FR`。

| 文件 | 用途 |
|---|---|
| `serve_fp8.sh` | 启动 vLLM（FP8，可选 DFlash2） |
| `smoke_libero.sh` | 跑一个回合 |
| `run_f3a.sh` | 批量跑，可断点续跑；模型服务停了会立刻停下 |
| `run_f3b.sh` | 依次换 SFT、原版跑同一批任务，最后换回 RL |
| `run_f3c.sh` | LIBERO-PRO 8 格 |
| `pack_f3a.sh` | 汇总成功率和置信区间，生成每个回合的回放网页 |
| `record_video.patch` | 让官方仿真环境逐步存图。改的是 Fast-RUA 的 `sim.py`，沿用 Apache-2.0 |
| `make_replay_fastrua.py` | 单个回合生成回放网页 |
| `compare_pro_init.py` | 核对两套 LIBERO-PRO 数据的初始状态 |

## 踩过的坑

1. 官方 vLLM 启动脚本假设系统装了 `/usr/local/cuda`。单独调用时要把 `CUDA_HOME` 指到环境里的 `nvidia/cu13`，并把 `ninja` 加进 PATH，否则采样内核编译失败。
2. SAM3 要从源码安装（带词表文件），并补上 `setuptools<81`、`scipy`、`einops`、`pycocotools`、`psutil`。
3. Ubuntu 默认的 `awk` 会把大数字显示成 `5.47136e+10`，用它核对文件大小时要写 `printf "%.0f"`。
4. 模型服务中途停止时，后面的回合会全部空跑，统计前要先看结束原因。
