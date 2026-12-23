#!/usr/bin/env bash
# 按清单依次跑 ORA 的回合，不用界面：每份说明书 launch 一次，等它封存结束再跑下一份。
# 用法：bash run_e2.sh [清单文件]（默认 ~/agent_ws/stage5/ora_e2_specs.txt）
# 需要当前终端里已经 export DEEPSEEK_LOW_API_KEY。
# 结果一行一个回合追加到 ~/agent_ws/stage5/ora_e2_runs.tsv；完整记录照常在 outputs/ora-interactive/runs/ 下。
set -uo pipefail
ORA=~/agent_ws/stage5/ORA
LIST=${1:-~/agent_ws/stage5/ora_e2_specs.txt}
OUT=~/agent_ws/stage5/ora_e2_runs.tsv
cd "$ORA"
[ -n "${DEEPSEEK_LOW_API_KEY:-}" ] || { echo "先 export DEEPSEEK_LOW_API_KEY"; exit 1; }
[ -f "$OUT" ] || printf 'spec\trun_id\tstate\tofficial_success\tdecisions\tmodel_calls\twall_s\n' > "$OUT"
n=$(grep -c . "$LIST"); k=0
while read -r spec; do
  [ -n "$spec" ] || continue
  k=$((k+1)); name=$(basename "$spec" .json)
  echo; echo "=== [$k/$n] $name  $(date +%H:%M:%S)"
  if awk -F'	' -v s="$spec" '$1==s && $3!="not_launched"{f=1} END{exit !f}' "$OUT"; then echo "已经跑过，跳过"; continue; fi
  log=$(mktemp)
  # --yes：这一批你已经批准过，不再逐个输入确认码；ORA 会在 launch.json 里如实记下 non_interactive_confirmation
  ./scripts/ora launch "$spec" --yes 2>&1 | tee "$log" | grep -E "^\[FAIL\]|preflight:|launched|Error|error"
  run_id=$(sed -n 's/^launched \([^ ]*\) pid=.*/\1/p' "$log")
  if [ -z "$run_id" ]; then
    echo "没有启动（自检没过或被拒绝），完整输出在 $log"
    printf '%s\t-\tnot_launched\t-\t-\t-\t-\n' "$spec" >> "$OUT"
    continue
  fi
  dir=outputs/ora-interactive/runs/$run_id
  pid=$(.venv/bin/python -c "import json;print(json.load(open('$dir/process.json'))['pid'])")
  t0=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    st=$(.venv/bin/python -c "import json;d=json.load(open('$dir/status.json'));print(d.get('state'),'动作',d.get('decisions'),'调用',d.get('model_calls'))" 2>/dev/null)
    printf '\r  进行中 %4ds  %s   ' $(( $(date +%s) - t0 )) "$st"
    sleep 10
  done
  echo
  line=$(.venv/bin/python - "$dir" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); s = json.loads((d / "status.json").read_text())
m = json.loads((d / "runtime-metrics.json").read_text()) if (d / "runtime-metrics.json").is_file() else {}
w = (m.get("latency") or {}).get("episode_wall_s")
print("\t".join(str(x) for x in (s.get("state"), s.get("official_success"), s.get("decisions"), s.get("model_calls"),
                                  round(w) if w else "-")) + ("" if (d / "seal.json").is_file() else "\t(未封存)"))
EOF
)
  printf '%s\t%s\t%s\n' "$spec" "$run_id" "$line" >> "$OUT"
  echo "  结束：$line"
done < "$LIST"
echo; echo "全部完成。汇总："; column -t -s $'\t' "$OUT"
