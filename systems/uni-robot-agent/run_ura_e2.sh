#!/usr/bin/env bash
# uni-robot-agent × LIBERO-PRO 8 格批量运行（和 OpenRUA / ORA 的 E2 同一批格子，种子 0、初始状态 0）。
# 每一格：启动仿真服务（后台）→ 等 /info 就绪 → 跑规划器 → 关服务 → 往 TSV 记一行。
# 已经成功记过（status=ok）的格子会跳过；中断、额度用完导致 agent 没动手的格子（agent_error）重跑时会再跑。
#
# 用法：
#   bash run_ura_e2.sh codex                 # Codex 订阅，gpt-5.6-sol，high
#   bash run_ura_e2.sh deepseek              # DeepSeek（需要先在本终端 export UNI_ROBOT_AGENT_API_KEY）
#   CELLS="libero_object_swap:7" bash run_ura_e2.sh codex   # 只跑指定格子
set -uo pipefail
TAG=${1:?用法: bash run_ura_e2.sh codex|deepseek}
URA=~/agent_ws/stage5/ura
cd "$URA"
PORT=${PORT:-18782}
CELLS=${CELLS:-"libero_object_swap:7 libero_object_task:4 libero_spatial_swap:0 libero_spatial_task:0 libero_goal_swap:7 libero_goal_task:7 libero_10_swap:0 libero_10_task:0"}

case "$TAG" in
  codex)    AGENT_ARGS=(--agent codex --model gpt-5.6-sol --reasoning-effort high) ;;
  deepseek) : "${UNI_ROBOT_AGENT_API_KEY:?先在本终端 export UNI_ROBOT_AGENT_API_KEY（不要发给任何人）}"
            AGENT_ARGS=(--agent codex --model deepseek-flash --reasoning-effort low
                        --provider-url https://api.deepseek.com
                        --provider-profile deepseek.chat_completions --context-policy identity) ;;
  *) echo "未知 TAG: $TAG"; exit 1 ;;
esac

OUT=$URA/runs/e2_$TAG; ENVOUT=$URA/env_runs/e2_$TAG; LOGS=$URA/logs/e2_$TAG
TSV=$URA/ura_e2_$TAG.tsv
mkdir -p "$OUT" "$ENVOUT" "$LOGS"
[ -f "$TSV" ] || printf 'cell\trun_id\trun_dir\ttask_success\tagent_finished\telapsed_s\tnative_steps\tmax_steps\tstatus\n' > "$TSV"
export MUJOCO_GL=egl TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
FAILS=0   # 连续 agent_error 次数；连续 2 次就停，免得额度出问题时把后面的格子一路刷掉

for cell in $CELLS; do
  suite=${cell%%:*}; task=${cell##*:}
  rid=ura-$TAG-$suite-t$task-s0
  if awk -F'\t' -v r="$rid" '$2==r && $9=="ok"{f=1} END{exit !f}' "$TSV"; then echo "== 已完成，跳过 $rid"; continue; fi
  echo "== $(date +%H:%M:%S) 开始 $rid"

  # 0) 任务指令：*_task 套件（指令扰动）用 bddl 文件里的 (:language ...)。
  #    uni-robot-agent 0.2.0 的 libero_pro 服务用文件名推指令（task.language），
  #    而 LIBERO-PRO 的指令扰动保留了原文件名、只改了 bddl 里的指令和目标，所以会给 agent 错误的任务。
  INSTR_ARGS=()
  if [[ $suite == *_task ]]; then
    INSTR=$(lp-env/bin/python "$URA/tools/task_language.py" "$URA/LIBERO-PRO" "$suite" "$task" --bddl-only)
    [ -n "$INSTR" ] || { echo "!! 读不到 bddl 指令"; continue; }
    INSTR_ARGS=(--instruction "$INSTR")
  fi
  lp-env/bin/python "$URA/tools/task_language.py" "$URA/LIBERO-PRO" "$suite" "$task" > "$LOGS/$rid.instruction.txt"
  echo "   传给 agent 的指令: ${INSTR:-（框架默认，文件名推出）}" | tee -a "$LOGS/$rid.instruction.txt"
  INSTR=""

  # 上次失败留下的服务输出目录挪开（服务要求输出目录是新的）
  [ -e "$ENVOUT/$rid" ] && mv "$ENVOUT/$rid" "$ENVOUT/$rid.prev-$(date +%m%d%H%M%S)"

  # 1) 仿真服务（后台），日志写文件
  lp-env/bin/python -m uni_robot_agent.integrations.libero_pro.server \
    --native-root "$URA/LIBERO-PRO" --suite "$suite" --task "$task" \
    --init-state-index 0 --seed 0 --run-id "$rid" \
    --output-dir "$ENVOUT/$rid" --no-depth --port "$PORT" > "$LOGS/$rid.server.log" 2>&1 &
  SPID=$!

  # 2) 等服务就绪；服务提前退出就记失败、跳到下一格
  ok=0
  for i in $(seq 1 300); do
    if curl -sf -m 2 "http://127.0.0.1:$PORT/info" > /dev/null; then ok=1; break; fi
    kill -0 $SPID 2>/dev/null || break
    sleep 2
  done
  if [ $ok -ne 1 ]; then
    echo "!! 仿真服务没起来，看 $LOGS/$rid.server.log"
    kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
    printf '%s\t%s\t\t\t\t\t\t\tserver_failed\n' "$cell" "$rid" >> "$TSV"; continue
  fi

  # 3) 规划器（前台），屏幕输出同时存一份
  agent-env/bin/uni-robot-agent run --integration libero_pro \
    --env-url "http://127.0.0.1:$PORT" "${AGENT_ARGS[@]}" "${INSTR_ARGS[@]}" \
    --action-profile direct --no-sam3 \
    --output-dir "$OUT" --monitor --monitor-port 8765 2>&1 | tee "$LOGS/$rid.agent.log"

  # 4) 关服务
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null

  # 5) 从输出里找运行目录，读结果，记一行
  rdir=$(grep -o 'monitor --run-dir [^ ]*' "$LOGS/$rid.agent.log" | head -1 | awk '{print $3}')
  agent-env/bin/python - "$cell" "$rid" "$rdir" >> "$TSV" <<'EOF'
import json, sys, pathlib
cell, rid, rdir = sys.argv[1:4]
p = pathlib.Path(rdir) if rdir else None
def load(n):
    try: return json.loads((p / n).read_text())
    except Exception: return {}
r, n = load("result.json"), load("native_outcome.json")
md = (r.get("episode_identity") or {}).get("metadata") or {}
status = "no_result" if not r else ("agent_error" if not n.get("native_steps") and not r.get("task_success")
          and (r.get("error") or r.get("failure_category") == "agent_stopped_early") else "ok")
print("\t".join(str(x) for x in [cell, rid, rdir, r.get("task_success"), r.get("agent_finished"),
      r.get("elapsed_s"), n.get("native_steps"), md.get("max_steps"), status]))
EOF
  tail -1 "$TSV"
  if [ "$(tail -1 "$TSV" | cut -f9)" = "agent_error" ]; then FAILS=$((FAILS+1)); else FAILS=0; fi
  if [ $FAILS -ge 2 ]; then
    echo "!! 连续 $FAILS 格 agent 没动手就结束（多半是模型额度/服务问题），先停下。确认 Codex 能用后重跑同一条命令即可接着跑。"
    break
  fi
done
echo "== 全部结束：$TSV"
column -t -s $'\t' "$TSV" 2>/dev/null || cat "$TSV"
