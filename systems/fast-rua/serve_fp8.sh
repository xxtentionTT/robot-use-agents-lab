#!/usr/bin/env bash
# Serve Fast-RUA-27B-RL on ONE RTX 4090 (48 GB) with vLLM 0.28.0 online FP8.
#   bash serve_fp8.sh                 # standard decoding (SPEC=none, default)
#   SPEC=dflash bash serve_fp8.sh     # + DFlash2 speculative decoding (draft model in ckpt/Qwen3.8-27B-DFlash2)
# Same flags as the official serving/serve_vllm.sh, except:
#   --quantization fp8      bf16 checkpoint -> per-tensor FP8 while loading (Fp8PerTensorOnlineLinearMethod: weights
#                           stay on the meta device until their layer loads, so the 55.7 GB bf16 never sits in VRAM)
#   TP=1, GPU_MEM_UTIL=0.75 one card shared with the SAM3 service (~3 GB) and LIBERO's EGL rendering
#   --max-num-seqs 4        we run one episode at a time (official default 48 is for batch evaluation)
set -euo pipefail
FR=${FR:-$HOME/agent_ws/stage5/fastrua}
PY=${PY:-$FR/work/envs/server/bin/python}
MODEL_PATH=${MODEL_PATH:-$FR/ckpt/Fast-RUA-27B-RL}
DRAFT_MODEL=${DRAFT_MODEL:-$FR/ckpt/Qwen3.8-27B-DFlash2}
SERVED_NAME=${SERVED_NAME:-fast-rua-qwen27b}
PORT=${PORT:-18080}
SPEC=${SPEC:-none}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.75}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
LOG=${LOG:-$FR/logs/vllm_fp8_${SPEC}.log}

[[ -x "$PY" ]] || { echo "server python not found: $PY (run scripts/install.sh server)"; exit 1; }
[[ -f "$MODEL_PATH/config.json" ]] || { echo "model not found: $MODEL_PATH"; exit 1; }
# CUDA toolkit for JIT builds (FlashInfer's sampler etc. compile on first use): the official installer puts nvcc and the
# CUDA headers/libs from pip wheels into the server env's site-packages/nvidia/cu13 and completes it with
# link_cuda_toolkit (scripts/install/common.sh); the official serve script assumes a system /usr/local/cuda instead.
TOOLKIT=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/nvidia/cu13
[[ -x "$TOOLKIT/bin/nvcc" ]] || { echo "nvcc not found in $TOOLKIT/bin (re-run scripts/install.sh server)"; exit 1; }
command -v g++ >/dev/null || { echo "g++ not found: sudo apt install build-essential"; exit 1; }
# ninja (FlashInfer drives its JIT builds with it) comes as the pip package ninja==1.13.2 in the server env's bin/,
# which is not on PATH because we call the env's python directly instead of activating the env
ENV_BIN=$(dirname "$PY")
[[ -x "$ENV_BIN/ninja" ]] || { echo "ninja not found in $ENV_BIN"; exit 1; }
export CUDA_HOME=$TOOLKIT PATH=$TOOLKIT/bin:$ENV_BIN:$PATH
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export NO_PROXY='*' no_proxy='*'

EXTRA=()
if [[ "$SPEC" == dflash ]]; then
  [[ -f "$DRAFT_MODEL/config.json" ]] || { echo "draft model not found: $DRAFT_MODEL"; exit 1; }
  # copied from the official serve_vllm.sh dflash branch
  EXTRA+=(--mamba-cache-mode align --block-size 128 --safetensors-load-strategy prefetch --enable-chunked-prefill
          --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,256,512,768,1024,1536,2048,3072,4096]}'
          --speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\",\"model\":\"$DRAFT_MODEL\"}")
elif [[ "$SPEC" != none ]]; then
  echo "SPEC must be none or dflash"; exit 1
fi

echo "[serve_fp8] $(date '+%F %T') model=$MODEL_PATH spec=$SPEC CUDA_HOME=$CUDA_HOME log=$LOG"
"$PY" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size 1 --dtype bfloat16 --quantization fp8 \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --limit-mm-per-prompt '{"image":100}' --skip-mm-profiling \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --generation-config vllm --override-generation-config '{"temperature":0.0,"top_p":1.0,"max_new_tokens":8192}' \
  "${EXTRA[@]}" "$@" 2>&1 | tee "$LOG"
