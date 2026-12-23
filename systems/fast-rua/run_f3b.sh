#!/usr/bin/env bash
# F3b: the training ladder on LIBERO. The same 40 tasks (4 suites x t0-t9) and seeds as F3a, for the checkpoints
# before RL:  sft = Fast-RUA-27B-SFT,  base = Qwen3.8-27B (rev 1d4bf0f, thinking off).  27B-RL is not rerun: F3a's
# runs f3a_rl (seed 20) and f3a_rl_s21 (seed 21) are its results.
#   bash run_f3b.sh                         sft then base, seeds 20 and 21
#   MODELS="base" SEEDS="20" bash run_f3b.sh
#   DRY=1 bash run_f3b.sh                   print what it would do, change nothing
# For each model: stop the running vLLM server, serve the model with serve_fp8.sh exactly as the RL runs were served
# (online FP8, DFlash2, GPU_MEM_UTIL 0.87, MAX_MODEL_LEN 49152, --enable-prompt-tokens-details; same served name, so
# the gateway and harness settings do not change), wait until it answers, then run_f3a.sh once per seed
# (RUN=f3b_<model>, replay video on). At the end Fast-RUA-27B-RL is served again (RESTORE=rl; RESTORE= keeps the
# last model). The episode limits stay the official ones for every model: step limit per suite, 60 replies,
# 1800 s per episode. Afterwards, for each model: RUN=f3b_sft SEED=all bash pack_f3a.sh (and f3b_base).
set -uo pipefail
FR=$HOME/agent_ws/stage5/fastrua
MODELS=${MODELS:-"sft base"}; SEEDS=${SEEDS:-"20 21"}; RESTORE=${RESTORE-rl}; DRY=${DRY:-0}
declare -A CKPT=([sft]=$FR/ckpt/Fast-RUA-27B-SFT [base]=$FR/ckpt/Qwen3.8-27B [rl]=$FR/ckpt/Fast-RUA-27B-RL)
# bytes of all *.safetensors of the pinned revisions (HF API): a half-finished download is refused before vLLM sees it
declare -A BYTES=([sft]=54713608144 [base]=55563006776 [rl]=55635071320)
declare -A REV=([sft]=00c03a17e15d7fc08feee49199fb936a84b1a177 [base]=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 [rl]=5b1079a212feeb20c649c516d46acc64227d5a44)
LOG=$FR/logs/f3b_driver.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
run() { if [[ $DRY == 1 ]]; then echo "  DRY: $*"; else "$@"; fi; }

stop_vllm() {
  pgrep -f "vllm.entrypoints.cli.main serve" >/dev/null || { say "no vLLM server running"; return 0; }
  say "stopping vLLM"
  run pkill -TERM -f "vllm.entrypoints.cli.main serve"
  [[ $DRY == 1 ]] && return 0
  for _ in $(seq 1 60); do
    pgrep -f "vllm.entrypoints.cli.main serve" >/dev/null || break; sleep 2
  done
  pgrep -f "vllm.entrypoints.cli.main serve" >/dev/null && { say "vLLM still alive after 120 s: SIGKILL"; pkill -KILL -f "vllm.entrypoints.cli.main serve"; sleep 5; }
  # vLLM's engine runs in a child process titled VLLM::EngineCore; after a clean stop it is gone, after a kill it may not be
  pgrep -f "VLLM::EngineCore" >/dev/null && { say "leftover VLLM::EngineCore: SIGKILL"; pkill -KILL -f "VLLM::EngineCore"; sleep 5; }
  for _ in $(seq 1 30); do   # wait until its GPU memory is free (SAM3 keeps ~3 GB)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    (( used < 9000 )) && { say "GPU memory used now ${used} MiB"; return 0; }
    sleep 2
  done
  say "GPU memory still ${used} MiB after stopping vLLM: stop here"; exit 1
}

start_vllm() {   # $1 = model key
  local m=$1 p=${CKPT[$1]}
  [[ -f $p/config.json ]] || { say "checkpoint missing: $p"; exit 1; }
  local got; got=$(stat -c %s "$p"/*.safetensors 2>/dev/null | awk '{s += $1} END {printf "%.0f", s}')
  if [[ $got != "${BYTES[$m]}" ]]; then
    if [[ $m == rl ]]; then say "note: rl safetensors are $got bytes (HF revision ${REV[rl]} has ${BYTES[rl]})"
    elif [[ $DRY != 1 ]]; then say "$m: safetensors are $got bytes, expected ${BYTES[$m]} (download incomplete?)"; exit 1; fi
  fi
  say "serving $m from $p"
  # keep the previous server log of this model (it may say why that server stopped)
  local vl=$FR/logs/vllm_f3b_$m.log
  [[ $DRY != 1 && -s $vl ]] && mv "$vl" "${vl%.log}.$(date +%Y%m%dT%H%M%S).old.log"
  run setsid nohup env MODEL_PATH="$p" SPEC=dflash GPU_MEM_UTIL=0.87 MAX_MODEL_LEN=49152 LOG="$FR/logs/vllm_f3b_$m.log" \
    bash "$FR/tools/serve_fp8.sh" --enable-prompt-tokens-details >/dev/null 2>&1 < /dev/null &
  local job=$!
  [[ $DRY == 1 ]] && return 0
  for i in $(seq 1 180); do   # up to 15 min: loading 55 GB + FP8 + graph capture
    if curl -sf --noproxy '*' --max-time 5 http://127.0.0.1:18080/v1/models >/dev/null; then
      say "vLLM answers after $((i * 5)) s ($m)"; return 0; fi
    kill -0 "$job" 2>/dev/null || { say "vLLM exited while loading $m: see $FR/logs/vllm_f3b_$m.log"; exit 1; }
    sleep 5
  done
  say "vLLM did not answer within 15 min ($m)"; exit 1
}

curl -sf --noproxy '*' --max-time 5 http://127.0.0.1:18300/health >/dev/null || { echo "SAM3 is not answering on 18300"; exit 1; }
for m in $MODELS; do [[ -n ${CKPT[$m]:-} ]] || { echo "unknown model: $m (sft | base)"; exit 1; }; done
say "F3b start: MODELS=$MODELS SEEDS=$SEEDS RESTORE=$RESTORE"
for m in $MODELS; do
  stop_vllm; start_vllm "$m"
  mkdir -p "$FR/runs/f3b_$m"
  printf 'model=%s\ncheckpoint=%s\nrevision=%s\nserved_at=%s\n' "$m" "${CKPT[$m]}" "${REV[$m]}" "$(date '+%F %T')" \
    >> "$FR/runs/f3b_$m/MODEL.txt"
  for s in $SEEDS; do
    say "$m seed $s"
    run env SEED="$s" RUN="f3b_$m" bash "$FR/tools/run_f3a.sh" || { say "run_f3a.sh failed ($m seed $s): stop here"; exit 1; }
  done
done
if [[ -n $RESTORE ]]; then stop_vllm; start_vllm "$RESTORE"; fi
say "F3b done"
