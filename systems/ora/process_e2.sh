#!/usr/bin/env bash
# 在本机把 ORA 回合处理成小文件：逐回合文字记录、回放网页（含视频）、分析要用的小 JSON。
# 只读 ORA 的运行目录，结果全部写到 ~/agent_ws/stage5/ora_e2_out/，最后打成 ora-e2-out.tgz。
# 需要同目录下的 ora_parse.py、make_replay_ora.py、replay_template_ora.html。
set -euo pipefail
ORA=~/agent_ws/stage5/ORA
TOOLS=$(cd "$(dirname "$0")" && pwd)
OUT=~/agent_ws/stage5/ora_e2_out
PY=$ORA/.venv/bin/python          # ORA 自己的环境里有 Pillow 和 imageio-ffmpeg
RUNS=$( { echo ora-interactive-libero-pro-e6f033091fcd--20261221T170646Z;   # 第一个牛奶回合（默认档）
          awk -F'\t' 'NR>1 && $2!="-"{print $2}' ~/agent_ws/stage5/ora_e2_runs.tsv; } )
mkdir -p "$OUT"
for id in $RUNS; do
  run=$ORA/outputs/ora-interactive/runs/$id
  cfg=$("$PY" -c "import json;print(json.load(open('$run/plan.json'))['config'])")
  dst=$OUT/$cfg
  echo "== $cfg"
  rm -rf "$dst"; mkdir -p "$dst/run"
  "$PY" -I "$TOOLS/ora_parse.py" "$run" --json "$dst/transcript.json" --text > "$dst/transcript.txt"
  "$PY" -I "$TOOLS/make_replay_ora.py" "$run" "$dst/replay" || echo "  回放生成失败，跳过（其他文件照常保存）"
  "$PY" -I - "$run" "$dst/run" <<'EOF'
import json, shutil, sys
from pathlib import Path
run, dst = Path(sys.argv[1]), Path(sys.argv[2])
keep = ["result.json", "status.json", "evaluation.json", "runtime-metrics.json", "launch.json", "plan.json",
        "preflight.json", "agent-events.jsonl", "native/execution-capture/timeline.jsonl",
        "native/execution-capture/manifest.json", "sandbox/workspace/AGENTS.md",
        "sandbox/workspace/contract/task.md", "sandbox/workspace/contract/episode-prefix.md"]
for line in (run / "agent-events.jsonl").open():
    e = json.loads(line)
    p = (e.get("artifact_ref") or {}).get("path")
    if p and p.endswith(".json") and e["type"] in ("tool_result", "environment_receipt", "official_verdict",
                                                   "action_proposed"):
        keep.append(p)
for rel in dict.fromkeys(keep):
    src = run / rel
    if src.is_file():
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / rel)
EOF
  du -sh "$dst" | cut -f1
done
cd ~/agent_ws/stage5 && tar czf ora-e2-out.tgz ora_e2_out && ls -lh ora-e2-out.tgz
