#!/usr/bin/env bash
# =============================================================================
# BankChat AI - vLLM server (BAN-50 / BAN-51)
# Serves the model as an OpenAI-compatible API on the Vast.ai instance.
# Same command we ran by hand, but in the background: no tmux window is
# blocked, and Ctrl+C / Ctrl+Z in a terminal cannot stop or pause it.
#
# Usage (on the instance, from the repo root):
#   bash scripts/serve_vllm.sh            # start (waits until /health = 200)
#   bash scripts/serve_vllm.sh status     # running? healthy? which model?
#   bash scripts/serve_vllm.sh logs       # follow the log (Ctrl+C only closes the view)
#   bash scripts/serve_vllm.sh stop       # stop the server
#
# Before fine-tuning, test with the base model from Hugging Face:
#   MODEL=Qwen/Qwen2.5-3B-Instruct bash scripts/serve_vllm.sh
#
# From the laptop: ssh -p <port> root@<ip> -L 8001:localhost:8001
# then POST http://localhost:8001/v1/chat/completions with "model": "bankchat"
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# ---- Settings (override with VAR=value bash scripts/serve_vllm.sh) ----------
MODEL="${MODEL:-outputs/merged_model}"   # local folder or Hugging Face id
SERVED_NAME="${SERVED_NAME:-bankchat}"   # the "model" name clients send
HOST="${HOST:-127.0.0.1}"                # local only: reached through the SSH tunnel
PORT="${PORT:-8001}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"   # prompt + answer, in tokens
GPU_MEM="${GPU_MEM:-0.90}"               # share of the 24 GB vLLM may use
WAIT_SECONDS="${WAIT_SECONDS:-600}"      # first start: download + compile

VLLM=".venv-vllm/bin/vllm"
LOG_DIR="outputs/logs"
LOG="$LOG_DIR/vllm.log"
PID_FILE="$LOG_DIR/vllm.pid"
URL="http://127.0.0.1:$PORT"

# ---- Helpers ----------------------------------------------------------------
pid()        { [ -f "$PID_FILE" ] && cat "$PID_FILE" || true; }
is_running() { local p; p="$(pid)"; [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
is_paused()  { local p; p="$(pid)"; [ -n "$p" ] && [[ "$(ps -o stat= -p "$p" 2>/dev/null)" == T* ]]; }
healthy()    { curl -sf "$URL/health" >/dev/null 2>&1; }
port_busy()  { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }

# ---- start ------------------------------------------------------------------
start() {
  if is_running; then
    echo "Already running (pid $(pid)). See: bash $0 status"
    exit 0
  fi

  # 1. vLLM installed? (BAN-49)
  if [ ! -x "$VLLM" ]; then
    echo "ERROR: $VLLM not found -> run first: bash scripts/setup_vastai.sh"
    exit 1
  fi

  # 2. Model: local folder must be a complete model, otherwise it is a HF id
  if [ -d "$MODEL" ]; then
    if [ ! -f "$MODEL/config.json" ] || ! ls "$MODEL"/*.safetensors >/dev/null 2>&1; then
      echo "ERROR: $MODEL is not a complete model (no config.json / .safetensors)."
      echo "       Merge not done yet? Test with the base model:"
      echo "       MODEL=Qwen/Qwen2.5-3B-Instruct bash $0"
      exit 1
    fi
    echo "Model : $MODEL (local folder)"
  else
    echo "Model : $MODEL (Hugging Face id, downloaded on first use)"
  fi

  # 3. Port free? (otherwise: 'Address already in use')
  if port_busy; then
    echo "ERROR: port $PORT is already used. Another vLLM still running or paused?"
    echo "       Look for it : ps aux | grep 'vllm serve'"
    echo "       STAT 'T'    = paused with Ctrl+Z -> kill <pid>"
    exit 1
  fi

  # 4. Launch in the background, in its own process group
  mkdir -p "$LOG_DIR"
  setsid nohup "$VLLM" serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM" \
    --dtype bfloat16 \
    >"$LOG" 2>&1 </dev/null &
  echo $! >"$PID_FILE"
  echo "Started (pid $(pid)), log: $LOG"

  # 5. Wait for /health = 200
  echo -n "Waiting for /health "
  local waited=0
  until healthy; do
    if ! is_running; then
      echo; echo "ERROR: vLLM stopped during startup. Last lines of the log:"
      tail -n 25 "$LOG"
      rm -f "$PID_FILE"
      exit 1
    fi
    if [ "$waited" -ge "$WAIT_SECONDS" ]; then
      echo; echo "ERROR: not healthy after ${WAIT_SECONDS}s. Follow it: bash $0 logs"
      exit 1
    fi
    echo -n "."; sleep 5; waited=$((waited + 5))
  done
  echo " OK (${waited}s)"

  # 6. Show what is served + a ready-to-use test
  echo; echo "GET /v1/models:"
  curl -s "$URL/v1/models"; echo
  cat <<EOF

Test on the instance:
  curl $URL/v1/chat/completions -H "Content-Type: application/json" \\
    -d '{"model":"$SERVED_NAME","messages":[{"role":"user","content":"How do I activate my card?"}],"max_tokens":150}'

From the laptop: open the tunnel, then use http://localhost:$PORT in Postman.
EOF
}

# ---- status -----------------------------------------------------------------
status() {
  if ! is_running; then
    echo "vLLM : NOT running"
    port_busy && echo "WARNING: port $PORT is used by another process (ps aux | grep 'vllm serve')"
    exit 1
  fi
  echo "vLLM : running (pid $(pid))"
  if is_paused; then
    echo "WARNING: process is PAUSED (Ctrl+Z). Resume: kill -CONT -- -$(pid)"
  fi
  if healthy; then echo "Health: 200 OK"; else echo "Health: not ready (still starting? see: bash $0 logs)"; fi
  echo -n "Models: "; curl -s "$URL/v1/models" || true; echo
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
}

# ---- stop -------------------------------------------------------------------
stop() {
  if ! is_running; then
    echo "vLLM is not running."
    rm -f "$PID_FILE"
    return
  fi
  local p; p="$(pid)"
  echo -n "Stopping vLLM (pid $p) "
  kill -TERM -- "-$p" 2>/dev/null || true   # whole group: API server + EngineCore
  kill -CONT -- "-$p" 2>/dev/null || true   # a paused process must resume to exit
  for _ in $(seq 1 30); do
    is_running || break
    echo -n "."; sleep 1
  done
  if is_running; then kill -KILL -- "-$p" 2>/dev/null || true; fi
  rm -f "$PID_FILE"
  echo " stopped."
}

# ---- logs -------------------------------------------------------------------
logs() {
  [ -f "$LOG" ] || { echo "No log yet ($LOG)."; exit 1; }
  tail -n 50 -f "$LOG"
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; start ;;
  status)  status ;;
  logs)    logs ;;
  *) echo "Usage: bash $0 [start|stop|restart|status|logs]"; exit 1 ;;
esac
