#!/usr/bin/env bash
# F3c: Fast-RUA-27B-RL on the 8 LIBERO-PRO cells used for OpenRUA / ORA / uni-robot-agent (E2 / E4),
# several seeds each, through run_f3a.sh (same harness, gateway, step limits, replay video).
#   bash run_f3c.sh                          8 cells x seeds 0 20 21 22 = 32 episodes
#   SEEDS="0" bash run_f3c.sh                only seed 0
# Seed 0 = initial state 0, the index the other systems ran (a harness "learning" seed, so it may be among the
# LIBERO-PRO episodes of Fast-RUA's SFT data); seeds 20-22 = the harness's test seeds (initial states 20-22).
# Instructions: the harness's LIBERO-PRO (RLinf fork d1e11fb) reads the BDDL's (:language ...), so the *_task
# cells get their real (changed) instruction; no --instruction workaround needed.
# Afterwards: RUN=f3c SEED=all bash pack_f3a.sh
set -uo pipefail
FR=$HOME/agent_ws/stage5/fastrua
CELLS=${CELLS:-"libero_object_swap_t7 libero_object_task_t4 libero_spatial_swap_t0 libero_spatial_task_t0 libero_goal_swap_t7 libero_goal_task_t7 libero_10_swap_t0 libero_10_task_t0"}
SEEDS=${SEEDS:-"0 20 21 22"}
for s in $SEEDS; do
  TASKS="$CELLS" SEED=$s RUN=${RUN:-f3c} bash "$FR/tools/run_f3a.sh" || exit $?
done
