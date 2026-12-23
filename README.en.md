# robot-use-agents-lab

[中文](README.md) | **[Project page (Chinese)](https://xxtentionTT.github.io/robot-use-agents-lab/)**

I reproduced four robot-use agents (large models that operate a robot through tools or code) on one RTX 4090, ran them on the same eight LIBERO-PRO tasks, and turned the episodes into step-by-step replays.

![Fast-RUA on 40 LIBERO tasks](docs/media/wall_rl.gif)

*Fast-RUA on 40 LIBERO tasks: green is success, red is failure. The project page has 225 step-by-step replays.*

![Four agents on the same task](docs/media/four_agents_milk.gif)

*Same task: put the milk in the basket. Thinking time is cut; 3x speed.*

| System | Model | Official step limit | Own budget | Median episode time |
|---|---|---|---|---|
| [Fast-RUA](systems/fast-rua) | Qwen3.8-27B with SFT and RL | 6/8 | 6/8 | 20 s |
| [ORA](systems/ora) | DeepSeek Flash | 6/8 | 8/8 | 165 s |
| [uni-robot-agent](systems/uni-robot-agent) | DeepSeek Flash | 5/8 | 5/8 | 275 s |
| [OpenRUA](systems/openrua) | Codex, GPT-5.6 Sol | 2/8 | 6/8 | 643 s |

One episode per cell, with different models and harnesses, so this is not a controlled comparison. The differences in time and steps are worth reading; 6/8 against 5/8 is not. OpenRUA was not told about the step limit.

**Fast-RUA training stages** (same 40 LIBERO tasks, seed 20): base model 0/40, after SFT 28/40, after RL 36/40. RL did not make motions faster; it made failures rarer. RL trained on these initial states, so this is not a generalization result.

Earlier stages cover LLM task planners, spatial grounding (MOKA, VoxPoser) and hierarchical VLAs: see [stages](stages). Detailed notes are in Chinese.

My own code is under [MIT](LICENSE). See [NOTICE.md](NOTICE.md) for upstream projects.
