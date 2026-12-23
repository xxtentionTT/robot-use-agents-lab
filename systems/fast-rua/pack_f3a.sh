#!/usr/bin/env bash
# Summarise an F3a run on the Ubuntu host and pack a small archive to send back.
#   bash pack_f3a.sh                 [RUN=f3a_rl SEED=20]      SEED=all: every seed in the run
# Prints the per-suite success table and writes runs/$RUN/summary.csv.
# Archive ~/arun_share/robot_agent/fastrua/$RUN.tgz holds, for every episode: result.json, events.jsonl,
# cells/ + cells.jsonl (the model's code), transcript.json (the robot's replies), states.jsonl (arm state per
# step), server.log, pictures/ and frames/ (what the model saw), and replay/ (the replay page with its videos:
# open replay/index.html in a browser).
# Plus summary.csv, progress.log, run logs, and the vLLM speculative-decoding lines.
set -euo pipefail
FR=$HOME/agent_ws/stage5/fastrua
RUN=${RUN:-f3a_rl}; SEED=${SEED:-20}
[[ $SEED == all ]] && SP="[0-9]*" || SP=$SEED
OUT=$FR/runs/$RUN; PY=$FR/envs/policy/bin/python
DEST=$HOME/arun_share/robot_agent/fastrua/$RUN.tgz
cd "$OUT"
# replay pages: <record>/replay/{index.html, videos/*.mp4, img/} for every episode, built here with
# make_replay_fastrua.py (+ replay_template_fastrua.html); with the per-step frames of record_video.patch when
# the run has them (runs/$RUN/video/), else one frame per turn.
command -v ffmpeg >/dev/null || { echo "ffmpeg is missing: sudo apt install -y ffmpeg, then run this again"; exit 1; }
TOOLS=$(cd "$(dirname "$0")" && pwd)
for rec in $(ls -d libero_*_t*_s${SP}-* | sort); do
  [[ -f $rec/result.json && ! -f $rec/replay/index.html ]] || continue
  tag=${rec%-*}; vd=$(ls -d video/${tag}-* 2>/dev/null | sort | tail -n 1 || true)
  "$PY" -I "$TOOLS/make_replay_fastrua.py" "$rec" "$rec/replay" ${vd:+--frames "$vd"} || echo "  replay failed for $rec (the rest is packed as usual)"
done
LIST=$(mktemp)
"$PY" -I - "$OUT" "$SEED" "$LIST" <<'PY'
import csv, glob, json, math, os, re, sys
out, seed, listfile = sys.argv[1], sys.argv[2], sys.argv[3]
newest = {}
for rec in glob.glob(f"{out}/libero_*_t*_s*-*"):
    m = re.match(r"(.+_t\d+)_s(\d+)-(\d{8}T\d{6})$", os.path.basename(rec))
    if not m or not os.path.isdir(rec) or (seed != "all" and m.group(2) != seed):
        continue
    key = (m.group(1), int(m.group(2)))
    if key not in newest or os.path.basename(rec) > os.path.basename(newest[key]):
        newest[key] = rec
rows = []
for (task, s), rec in sorted(newest.items()):
    f = os.path.join(rec, "result.json")
    if not os.path.isfile(f):
        rows.append(dict(record=os.path.basename(rec), task=task, seed=s, result="no result.json")); continue
    r = json.load(open(f)); v = r.get("verdict") or {}
    lat, comp = [], []
    for line in open(os.path.join(rec, "events.jsonl")):
        e = json.loads(line)
        if e.get("kind") == "reply":
            lat.append(e.get("seconds") or 0); comp.append((e.get("usage") or {}).get("completion") or 0)
    bad = r.get("end") in ("error", "gateway_error") or v.get("failure")
    rows.append(dict(record=os.path.basename(rec), suite=r["suite"], task=r["task"], seed=r["seed"], init_state=r.get("init_state"),
                     instruction=r["instruction"], result="error" if bad else ("success" if r["success"] else "fail"), end=r.get("end"),
                     step=r.get("step"), step_limit=r.get("step_limit"), turns=r.get("turns"),
                     seconds=r.get("seconds"), open_s=r.get("open_s"),
                     model_s_median=sorted(lat)[len(lat)//2] if lat else "", completion_mean=round(sum(comp)/len(comp),1) if comp else "",
                     robot_calls=json.dumps(r.get("robot_calls")), errors=len(r.get("errors") or [])))
keys = list(dict.fromkeys(k for row in rows for k in row))
with open(f"{out}/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (100*(c-h), 100*(c+h))
print(f"{'task':<24}{'seed':>5} {'result':<9}{'steps':>10}{'turns':>7}{'sec':>8}  instruction")
for x in rows:
    if "instruction" in x:
        print(f"{x['task']:<24}{x['seed']:>5} {x['result']:<9}{str(x['step'])+'/'+str(x['step_limit']):>10}{x['turns']:>7}{x['seconds']:>8}  {x['instruction']}")
    else:
        print(x["record"], x["result"])
print()
done = [x for x in rows if x.get("result") in ("success", "fail")]
for s in sorted({x["suite"] for x in done}) + [None]:
    g = [x for x in done if s is None or x["suite"] == s]; k = sum(x["result"] == "success" for x in g)
    lo, hi = wilson(k, len(g))
    print(f"{s or 'ALL':<22}{k:>3}/{len(g):<3} = {100*k/max(len(g),1):5.1f}%   95% CI {lo:4.1f}-{hi:4.1f}%")
keep = []
for x in rows:
    rec = x["record"]
    for f in ("result.json", "events.jsonl", "cells", "cells.jsonl", "transcript.json", "states.jsonl", "server.log"):
        if os.path.exists(os.path.join(out, rec, f)): keep.append(f"{rec}/{f}")
    keep += [f"{rec}/{f}" for f in ("pictures", "frames", "replay") if os.path.exists(os.path.join(out, rec, f))]
open(listfile, "w").write("\n".join(keep) + "\n")
print(f"errors (not counted): {sum(x.get('result') not in ('success','fail') for x in rows)}   summary.csv written")
PY
VLOG=$FR/logs/vllm_fp8_dflash.log; [[ -f $FR/logs/vllm_$RUN.log ]] && VLOG=$FR/logs/vllm_$RUN.log   # run_f3b.sh: one log per model
grep -h 'SpecDecoding metrics' "$VLOG" "${VLOG%.log}".*.old.log > specdecode_lines.log 2>/dev/null || true
ls MODEL.txt summary.csv progress.log specdecode_lines.log run_*.log 2>/dev/null >> "$LIST" || true
mkdir -p "$(dirname "$DEST")"
tar czf "$DEST" -T "$LIST"; rm -f "$LIST"
echo "packed: $DEST ($(du -h "$DEST" | cut -f1))"
