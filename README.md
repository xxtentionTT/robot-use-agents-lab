# robot-use-agents-lab

[English](README.en.md) | **[项目主页](https://xxtentionTT.github.io/robot-use-agents-lab/)**

让大模型直接操作机器人（Robot-Use Agent）：在一张 RTX 4090 上复现四个系统，用同一组 LIBERO-PRO 任务对比，并把每个回合做成可以逐步查看的回放。

[![40 个任务同时播放](docs/media/wall_rl.gif)](https://xxtentionTT.github.io/robot-use-agents-lab/)

*Fast-RUA 做 LIBERO 的 40 个任务，绿框是做成，红色是失败，36/40。[在主页上](https://xxtentionTT.github.io/robot-use-agents-lab/)可以切换三个训练阶段，点任意一格看逐步回放。*

## 演示

| 四个系统做同一个任务 | 同一个模型，训练前后 |
|---|---|
| ![四个系统](docs/media/four_agents_milk.gif) | ![训练前后](docs/media/train_ketchup.gif) |
| 把牛奶放进篮子 | 拿番茄酱：原版和微调版失败，强化学习版拿对了 |

思考时间已剪掉，3 倍速播放。主页有 225 个回合可以逐步回放：每一轮的代码、机器人的返回和模型看到的图。

## 主要结果

![8 个任务，4 个系统](docs/figures/rua_eight_cells_unified.png)

| 系统 | 模型 | 官方步数上限 | 自带预算 | 回合用时中位数 |
|---|---|---|---|---|
| [Fast-RUA](systems/fast-rua) | Qwen3.8-27B，经 SFT 和 RL 训练 | 6/8 | 6/8 | 20 秒 |
| [ORA](systems/ora) | DeepSeek Flash | 6/8 | 8/8 | 165 秒 |
| [uni-robot-agent](systems/uni-robot-agent) | DeepSeek Flash | 5/8 | 5/8 | 275 秒 |
| [OpenRUA](systems/openrua) | Codex，GPT-5.6 Sol | 2/8 | 6/8 | 643 秒 |

每格只有 1 个回合，模型和框架都不同，所以这不是受控实验。6/8 和 5/8 的差别没有统计意义，耗时和步数的量级差别才值得看。

**Fast-RUA 的训练带来了什么**（同样 40 个 LIBERO 任务，种子 20）：原版 0/40，SFT 后 28/40，RL 后 36/40。RL 没有让动作更快，而是更少失败。

![训练阶梯](docs/figures/fastrua_f3b_ladder.png)

## 四个设计角度

比较角度来自 [JustRUA](https://github.com/ZefanW/JustRUA)。

| 系统 | 控制框架 | 动作接口 | 经验复用 | 场景几何 |
|---|---|---|---|---|
| [CaP-X](systems/cap-x) | 每轮写 Python，不带更早的历史 | 8 个高层函数 | 有技能库，这次没用 | 仿真器真值（S1 档） |
| ORA | 逐个调用工具，监督者审核动作 | 手写工具加 cuRobo 规划 | 无 | SAM3、深度、抓取候选 |
| OpenRUA | 编程 agent 加终端 | ROS 2 原生接口加 6 个通用小工具 | 无 | 自己挑像素，用深度换算 |
| uni-robot-agent | Codex 循环，带完整历史 | move / grasp，限定步数 | 附带的技能说明 | 两视角三角测量 |
| Fast-RUA | 单个 python 工具，不输出思考 | goto / arc / gripper | 写进权重 | SAM3 加深度 |

## 观察到的现象

1. **步数上限会改变结论。** 同一批回合换一种判法，OpenRUA 从 6/8 变成 2/8，ORA 从 8/8 变成 6/8。
2. **同一个模型，换框架差很多。** 同是 DeepSeek，ORA 中位 165 秒，uni-robot-agent 275 秒。
3. **VLA 做不到的换名任务，agent 做得到。** 物体不在训练位置时，三个 VLA 合计 4/600。
4. **剩下的失败常常是认错东西。** SAM3 按名字认不出罐头、奶油奶酪和微波炉。
5. **基础设施问题会伪装成模型失败。** 额度用完、指令给错、服务中断都要先从记录里排除。

## 目录

```
docs/       项目主页、225 个逐步回放、图和视频
results/    逐回合结果表（CSV）
systems/    每个系统的配置、结果、踩坑和脚本
stages/     前三个阶段：任务规划、空间接地、分层 VLA
```

本地看主页：`python3 -m http.server -d docs 8000`，然后打开 `http://localhost:8000`。

## 限制

- 全部在仿真里完成，没有上真机。
- OpenRUA 用的不是论文里的 Claude Code + Opus 5，它也不知道有官方步数上限，重判对它偏严。
- uni-robot-agent 只用了 Direct 工具，关了 SAM3。它的 4 个换指令任务由我手动传入了正确指令，因为框架默认给的是原指令。
- 8 格里有 2 格的初始状态，Fast-RUA 与 ORA 的数据有几厘米差异。
- 脚本里的路径按我的机器写，换机器需要修改。

## 致谢和许可

自己写的代码用 [MIT](LICENSE)。各系统的代码和权重不在本仓库里，来源和许可见 [NOTICE.md](NOTICE.md)。
