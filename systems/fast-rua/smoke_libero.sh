#!/usr/bin/env bash
# One LIBERO episode with the official eval script (examples/eval/eval_libero.sh, Mode B: reuse running servers),
# with the official capture gateway (serving/local_gateway.py) between the harness and vLLM, as Mode A would run it.
#   bash smoke_libero.sh [TASK] [SEED] [RUN_NAME]      defaults: libero_object_t7 (milk) 20 smoke
# Needs: vLLM on 18080 (serve_fp8.sh) and SAM3 on 18300 (harness/scripts/sam3_service.sh start 0 18300).
# Seeds: the harness splits 0-9 learn / 10-19 validation / 20-29 test; seed s starts from init state s % 50.
set -euo pipefail
FR=$HOME/agent_ws/stage5/fastrua
TASK=${1:-libero_object_t7}; SEED=${2:-20}; RUN=${3:-smoke}
OUT=$FR/runs/$RUN; mkdir -p "$OUT"
PY=$FR/envs/policy/bin/python
TAG=${TASK}_s${SEED}
ok() { curl -sf --noproxy '*' --max-time 5 "$1" >/dev/null; }
ok http://127.0.0.1:18080/v1/models || { echo "vLLM is not answering on 18080 (start serve_fp8.sh)"; exit 1; }
ok http://127.0.0.1:18300/health    || { echo "SAM3 is not answering on 18300"; exit 1; }
# the gateway pins temperature 1.0 / top_p 0.95 / enable_thinking=false (the eval scripts' defaults) and records
# every request and response under $OUT/gateway/$TAG/NNNNN/
"$PY" -u "$FR/Fast-RUA/serving/local_gateway.py" --port 48710 --model fast-rua-qwen27b \
  --upstream http://127.0.0.1:18080/v1/chat/completions --records-dir "$OUT/gateway/$TAG" \
  --temperature 1.0 --top-p 0.95 > "$OUT/gateway_$TAG.log" 2>&1 &
GW=$!; trap 'kill $GW 2>/dev/null || true' EXIT
for i in $(seq 30); do ok http://127.0.0.1:48710/health && break; sleep 1; done
ok http://127.0.0.1:48710/health || { echo "gateway did not start, see $OUT/gateway_$TAG.log"; exit 1; }
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/[smoke] GPU before: /'
cd "$FR/Fast-RUA"
START=$(date +%s)
RUA_HARNESS_ENV=$FR/tools/env.sh API_BASE=http://127.0.0.1:48710/v1 MODEL=fast-rua-qwen27b \
  OUT_DIR="$OUT" TASK="$TASK" SEED="$SEED" \
  bash examples/eval/eval_libero.sh 2>&1 | tee "$OUT/eval_$TAG.log"
echo "[smoke] wall clock $(( $(date +%s) - START )) s; gateway records: $(ls "$OUT/gateway/$TAG" | wc -l)"
