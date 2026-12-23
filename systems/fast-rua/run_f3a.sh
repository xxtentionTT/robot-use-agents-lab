#!/usr/bin/env bash
# F3a: Fast-RUA-27B-RL on LIBERO's four suites x 10 tasks at one test seed (default 20) = 40 episodes,
# one after another, each through tools/smoke_libero.sh (official eval_libero.sh Mode B + official gateway).
#   bash run_f3a.sh
#   SEED=21 RUN=f3a_rl_s21 bash run_f3a.sh            (another test seed)
#   SUITES="libero_10" bash run_f3a.sh                (only some suites)
#   TASKS="libero_object_swap_t7 libero_goal_task_t7" SEED=0 RUN=f3c bash run_f3a.sh   (given tasks, e.g. LIBERO-PRO cells)
#   VIDEO=0 bash run_f3a.sh                           (no replay video)
# Replay video (VIDEO=1, the default) needs record_video.patch applied to the Fast-RUA checkout: the simulator
# then saves both cameras after every control step to runs/$RUN/video/ (pictures only; physics and what the
# model sees are unchanged). pack_f3a.sh turns them into MP4s.
# Why not the official MODE=batch: eval_libero.sh batch mode calls protocol.tasks(), which does not exist
# (protocol.py only has test_tasks(), the 16 LIBERO-PRO perturbed suites).
# Step limits come from the harness itself (protocol.OFFICIAL_STEPS): spatial 220, object 280, goal 300, 10 520.
# Safe to re-run: an episode whose newest record ended normally (success or fail) is skipped. An episode that
# ended in error / gateway_error / without result.json (harness or server trouble, not the model failing
# the task) is played once more, as the official batch runner does.
set -uo pipefail
FR=$HOME/agent_ws/stage5/fastrua
SEED=${SEED:-20}; RUN=${RUN:-f3a_rl}
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
OUT=$FR/runs/$RUN; mkdir -p "$OUT"
PY=$FR/envs/policy/bin/python
PROGRESS=$OUT/progress.log
VIDEO=${VIDEO:-1}
if [[ $VIDEO == 1 ]]; then
  grep -q "class _Video" "$FR/Fast-RUA/harness/src/rua_harness/benches/libero/sim.py" || {
    echo "VIDEO=1 but record_video.patch is not applied:"
    echo "  cd $FR/Fast-RUA && git apply $FR/tools/record_video.patch      (or run with VIDEO=0)"; exit 1; }
  export FASTRUA_VIDEO_DIR=$OUT/video; mkdir -p "$FASTRUA_VIDEO_DIR"
fi

state_of() {   # newest record of task $1 -> "success|fail|error|none  steps/limit  turns  seconds"
  local rec; rec=$(ls -d "$OUT/${1}_s${SEED}-"* 2>/dev/null | sort | tail -n 1)
  [[ -n "$rec" && -f "$rec/result.json" ]] || { echo "none"; return; }
  "$PY" -I -c '
import json, sys
r = json.load(open(sys.argv[1])); v = r.get("verdict") or {}
bad = r.get("end") in ("error", "gateway_error") or v.get("failure")
s = "error" if bad else ("success" if r.get("success") else "fail")
print("%s  %s/%s steps  %s turns  %s s  end=%s" % (s, r.get("step"), r.get("step_limit"), r.get("turns"), r.get("seconds"), r.get("end")))
' "$rec/result.json" 2>/dev/null || echo "error  unreadable result.json"
}

curl -sf --noproxy '*' --max-time 5 http://127.0.0.1:18080/v1/models >/dev/null || { echo "vLLM is not answering on 18080"; exit 1; }
curl -sf --noproxy '*' --max-time 5 http://127.0.0.1:18300/health >/dev/null || { echo "SAM3 is not answering on 18300"; exit 1; }
WHAT="SUITES=$SUITES"; [[ -n ${TASKS:-} ]] && WHAT="TASKS=$TASKS"
echo "$(date '+%F %T') start RUN=$RUN SEED=$SEED VIDEO=$VIDEO $WHAT" | tee -a "$PROGRESS"
T0=$(date +%s); n=0; ok=0
if [[ -n ${TASKS:-} ]]; then LIST=$TASKS
else LIST=$(for suite in $SUITES; do for i in 0 1 2 3 4 5 6 7 8 9; do echo "${suite}_t$i"; done; done); fi
for task in $LIST; do
  {
    # a server that went down makes every later episode fail at once: stop here instead (re-running resumes)
    curl -sf --noproxy '*' --max-time 10 http://127.0.0.1:18080/v1/models >/dev/null || {
      echo "$(date '+%F %T') vLLM stopped answering before $task: stop here" | tee -a "$PROGRESS"; exit 1; }
    s=$(state_of "$task")
    for attempt in 1 2; do
      case "$s" in success*|fail*) break ;; esac
      [[ $attempt == 2 ]] && echo "   $task: '$s' -> playing it once more" | tee -a "$PROGRESS"
      bash "$FR/tools/smoke_libero.sh" "$task" "$SEED" "$RUN" > "$OUT/run_${task}_s${SEED}.log" 2>&1
      s=$(state_of "$task")
    done
    n=$((n + 1)); [[ $s == success* ]] && ok=$((ok + 1))
    printf '%s [%2d] %-24s s%-3s %s   (so far %d/%d, %d min)\n' "$(date +%T)" "$n" "$task" "$SEED" "$s" "$ok" "$n" \
      $(( ($(date +%s) - T0) / 60 )) | tee -a "$PROGRESS"
  }
done
echo "$(date '+%F %T') done: $ok/$n successful, $(( ($(date +%s) - T0) / 60 )) min" | tee -a "$PROGRESS"
