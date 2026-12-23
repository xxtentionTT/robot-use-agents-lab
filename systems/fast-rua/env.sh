# Machine paths for Fast-RUA's harness scripts (examples/eval/*.sh, harness/scripts/*.sh).
# Used as RUA_HARNESS_ENV=$HOME/agent_ws/stage5/fastrua/tools/env.sh (keeps the git checkout clean).
export RUA_HARNESS_PYTHON=$HOME/agent_ws/stage5/fastrua/envs/policy/bin/python
export SAM3_PYTHON=$HOME/agent_ws/stage5/fastrua/envs/policy/bin/python
export SAM3_CHECKPOINT_PATH=$HOME/agent_ws/stage5/fastrua/ckpt/sam3/sam3.pt
export RUA_HARNESS_LIBERO_PYTHON=$HOME/agent_ws/stage5/fastrua/Fast-RUA/harness/.venvs/bench-libero/bin/python
export RUA_HARNESS_LIBERO_ENV=$HOME/agent_ws/stage5/fastrua/Fast-RUA/harness/.bench-data/libero-pro/env.sh
export PYTHON_BIN=$HOME/agent_ws/stage5/fastrua/work/envs/server/bin/python
# local services (vLLM 18080, gateway 48710, SAM3 18300, simulator socket) must not go through a local proxy
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export NO_PROXY='*' no_proxy='*'
