#!/usr/bin/env bash
# 为 ORA 的 E2 实验准备任务说明书（RunSpec）：8 格 × 2 档（zero_shot / zero_shot_no_check）。
# 用法：在 ORA 目录外也能跑；需要当前终端里已经 export DEEPSEEK_LOW_API_KEY。
# 只写 outputs/ora-interactive/specs/ 下的文件（已被 Git 忽略），不启动任何回合。
set -euo pipefail
ORA=~/agent_ws/stage5/ORA
cd "$ORA"
CELLS="libero_object_swap/7 libero_object_task/4 libero_spatial_swap/0 libero_spatial_task/0
       libero_goal_swap/7 libero_goal_task/7 libero_10_swap/0 libero_10_task/0"
LIST=~/agent_ws/stage5/ora_e2_specs.txt
: > "$LIST"
for c in $CELLS; do
  suite=${c%/*}; id=${c#*/}
  ./scripts/ora run --env libero --task "$c" --seed 0 --prepare-only > /tmp/ora_prep.log 2>&1 \
    || { cat /tmp/ora_prep.log; exit 1; }
  spec=outputs/ora-interactive/specs/lp-${suite}-t$(printf %02d "$id")-s0.json
  [ -f "$spec" ] || { echo "没找到 $spec"; cat /tmp/ora_prep.log; exit 1; }
  nocheck=${spec%.json}-nocheck.json
  .venv/bin/python - "$spec" "$nocheck" <<'EOF'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(src))
d["result_tier"] = "zero_shot_no_check"           # ORA 会据此把 check_task 从工具清单里拿掉
d["config"] += "-nocheck"
d["launch_admission"]["cell_id"] += "-nocheck"    # 每个格子只允许跑一次，所以无查询档要用自己的格子名
open(dst, "w").write(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
EOF
  # 第一格的默认档已经跑过（ora-milk-01），只排它的无查询档
  if [ "$c" != "libero_object_swap/7" ]; then echo "$spec" >> "$LIST"; fi
  echo "$nocheck" >> "$LIST"
  printf '%-24s %s\n' "$c" "$(.venv/bin/python -c "import json;print(json.load(open('$spec'))['task_instruction'])")"
done
echo "共 $(wc -l < "$LIST") 份，清单在 $LIST"
