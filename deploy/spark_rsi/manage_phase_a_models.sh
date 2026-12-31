#!/usr/bin/env bash
# ============================================================================
# Deterministic Phase A Dual-Model GGUF Pool Manager for DGX Spark (gx10-004d)
# Manages SVC_QWEN3_30B (:18081) and SVC_LFM25_24B (:18082) in dedicated setsid
# process groups with full OS unified memory reclamation verification on stop.
# ============================================================================
set -euo pipefail

ACTION="${1:-status}"
shift || true

ENV_FILE="${SPARK_RSI_ENV_FILE:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      ENV_FILE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 64
      ;;
  esac
done

if [[ -n "$ENV_FILE" ]]; then
  if [[ ! -f "$ENV_FILE" ]]; then
    echo "Environment file not found: $ENV_FILE" >&2
    exit 66
  fi
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

SPARK_RSI_HOME="${SPARK_RSI_HOME:-${FACTORY_HOME:-/tmp/spark_rsi_runtime/factory_home}}"
POOL_DIR="${SPARK_RSI_HOME}/phase_a_pool"
mkdir -p "$POOL_DIR"

STOCK_BUILD_DIR="${SPARK_RSI_STOCK_BUILD_DIR:-/home/user2/predemo-spark/build-stock-cuda121}"
LLAMA_SERVER="${STOCK_BUILD_DIR}/bin/llama-server"
MODELS_DIR="${SPARK_RSI_MODELS_DIR:-/home/user2/models/eval-suite}"
QWEN_GGUF="${SPARK_RSI_QWEN3_GGUF:-${MODELS_DIR}/qwen3-coder-30b-a3b/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf}"
LFM_GGUF="${SPARK_RSI_LFM25_GGUF:-${MODELS_DIR}/lfm2.5-24b-a2b/LFM2.5-24B-A2B-Q4_K_M.gguf}"

QWEN_PORT="${SPARK_RSI_QWEN3_PORT:-18081}"
LFM_PORT="${SPARK_RSI_LFM25_PORT:-18082}"
RESTORE_TIMEOUT_S="${SPARK_RSI_RESTORE_TIMEOUT_S:-120}"
MEM_CLEAR_MIN_GIB="${SPARK_RSI_MEM_AVAILABLE_MIN_GIB:-108.0}"

export LD_LIBRARY_PATH="${STOCK_BUILD_DIR}/bin:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

health_ok() {
  local port="$1"
  curl -fsS --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1
}

read_mem_available_gib() {
  python3 -c '
import pathlib
p = pathlib.Path("/proc/meminfo")
if not p.is_file():
    print("0.0")
else:
    for line in p.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            print(f"{float(line.split()[1]) / (1024.0 * 1024.0):.3f}")
            break
'
}

count_gpu_compute_procs() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "0"
    return
  fi
  local out
  out="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -z "$out" ]]; then
    echo "0"
  else
    echo "$out" | wc -l | tr -d '[:space:]'
  fi
}

OWN_PGID="$(ps -o pgid= -p $$ | tr -d '[:space:]')"

kill_pgid_clean() {
  local pgid="$1"
  if [[ -z "$pgid" || "$pgid" -le 1 || "$pgid" == "$OWN_PGID" ]]; then
    return 0
  fi
  if kill -0 -"$pgid" 2>/dev/null; then
    kill -TERM -"$pgid" 2>/dev/null || true
    for _ in $(seq 1 25); do
      if ! kill -0 -"$pgid" 2>/dev/null; then
        return 0
      fi
      sleep 0.2
    done
    kill -KILL -"$pgid" 2>/dev/null || true
    sleep 0.3
  fi
}

stop_pool() {
  local name pgid_file pid_file pgid port
  for name in qwen3 lfm25; do
    pgid_file="${POOL_DIR}/${name}.pgid"
    pid_file="${POOL_DIR}/${name}.pid"
    if [[ -f "$pgid_file" ]]; then
      pgid="$(tr -d '[:space:]' < "$pgid_file" || true)"
      kill_pgid_clean "$pgid"
    elif [[ -f "$pid_file" ]]; then
      pgid="$(tr -d '[:space:]' < "$pid_file" || true)"
      kill_pgid_clean "$pgid"
    fi
    rm -f "$pgid_file" "$pid_file"
  done

  # Reclaim any stray current-user llama-server bound specifically to our managed Phase A ports
  for port in "$QWEN_PORT" "$LFM_PORT"; do
    while read -r stray_pgid; do
      [[ -n "$stray_pgid" ]] && kill_pgid_clean "$stray_pgid"
    done < <(ps -u "$(id -u)" -o pgid=,comm=,args= | awk -v p="--port ${port}" '$2 == "llama-server" && index($0, p) {print $1}' | sort -u)
  done

  # Verify physical unified memory return & zero GPU compute procs
  local attempt mem_gib gpu_procs clear_ok="false"
  for attempt in 1 2 3 4; do
    mem_gib="$(read_mem_available_gib)"
    gpu_procs="$(count_gpu_compute_procs)"
    if python3 -c "import sys; sys.exit(0 if (int('${gpu_procs}') == 0 and float('${mem_gib}') >= float('${MEM_CLEAR_MIN_GIB}')) else 1)"; then
      clear_ok="true"
      break
    fi
    sleep 2
  done

  status_json
  if [[ "$clear_ok" != "true" ]]; then
    echo "ERROR: Phase B clear-out check failed after stopping Phase A models (gpu_procs=${gpu_procs}, mem_gib=${mem_gib} < ${MEM_CLEAR_MIN_GIB})" >&2
    exit 2
  fi
}

start_one() {
  local name="$1"
  local gguf="$2"
  local port="$3"
  local ctx="$4"
  local log_file="${POOL_DIR}/${name}.log"
  local pid_file="${POOL_DIR}/${name}.pid"
  local pgid_file="${POOL_DIR}/${name}.pgid"

  if [[ ! -x "$LLAMA_SERVER" ]]; then
    echo "Missing executable llama-server: $LLAMA_SERVER" >&2
    exit 66
  fi
  if [[ ! -f "$gguf" ]]; then
    echo "Missing GGUF weights: $gguf" >&2
    exit 66
  fi

  setsid "$LLAMA_SERVER" \
    -m "$gguf" \
    --host 127.0.0.1 \
    --port "$port" \
    -c "$ctx" \
    -ngl 99 \
    --parallel 1 \
    >"$log_file" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" > "$pid_file"
  echo "$pid" > "$pgid_file"
}

start_pool() {
  if health_ok "$QWEN_PORT" && health_ok "$LFM_PORT"; then
    status_json
    return 0
  fi

  # Clean partial state before fresh start (without asserting 108 GiB if partial)
  for name in qwen3 lfm25; do
    if [[ -f "${POOL_DIR}/${name}.pgid" ]]; then
      kill_pgid_clean "$(tr -d '[:space:]' < "${POOL_DIR}/${name}.pgid" || true)"
    fi
    rm -f "${POOL_DIR}/${name}.pgid" "${POOL_DIR}/${name}.pid"
  done
  for port in "$QWEN_PORT" "$LFM_PORT"; do
    while read -r stray_pgid; do
      [[ -n "$stray_pgid" ]] && kill_pgid_clean "$stray_pgid"
    done < <(ps -u "$(id -u)" -o pgid=,comm=,args= | awk -v p="--port ${port}" '$2 == "llama-server" && index($0, p) {print $1}' | sort -u)
  done

  start_one "qwen3" "$QWEN_GGUF" "$QWEN_PORT" "16384"
  start_one "lfm25" "$LFM_GGUF" "$LFM_PORT" "8192"

  local elapsed=0
  while (( elapsed < RESTORE_TIMEOUT_S )); do
    if health_ok "$QWEN_PORT" && health_ok "$LFM_PORT"; then
      status_json
      return 0
    fi
    for name in qwen3 lfm25; do
      local pid
      pid="$(cat "${POOL_DIR}/${name}.pid" 2>/dev/null || true)"
      if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
        echo "ERROR: Phase A model ${name} (pid=${pid}) exited prematurely. Tail of ${POOL_DIR}/${name}.log:" >&2
        tail -n 40 "${POOL_DIR}/${name}.log" >&2 || true
        exit 3
      fi
    done
    sleep 1
    elapsed=$(( elapsed + 1 ))
  done

  echo "ERROR: Phase A dual-model readiness timed out after ${RESTORE_TIMEOUT_S}s" >&2
  exit 4
}

status_json() {
  local q_ok="false" l_ok="false" q_pgid="null" l_pgid="null" mem_gib gpu_procs
  if health_ok "$QWEN_PORT"; then q_ok="true"; fi
  if health_ok "$LFM_PORT"; then l_ok="true"; fi
  if [[ -f "${POOL_DIR}/qwen3.pgid" ]]; then
    q_pgid="$(tr -d '[:space:]' < "${POOL_DIR}/qwen3.pgid" || echo null)"
  fi
  if [[ -f "${POOL_DIR}/lfm25.pgid" ]]; then
    l_pgid="$(tr -d '[:space:]' < "${POOL_DIR}/lfm25.pgid" || echo null)"
  fi
  mem_gib="$(read_mem_available_gib)"
  gpu_procs="$(count_gpu_compute_procs)"
  printf '{"qwen3_port":%s,"qwen3_healthy":%s,"qwen3_pgid":%s,"lfm25_port":%s,"lfm25_healthy":%s,"lfm25_pgid":%s,"active_gpu_procs":%s,"mem_available_gib":%s}\n' \
    "$QWEN_PORT" "$q_ok" "${q_pgid:-null}" "$LFM_PORT" "$l_ok" "${l_pgid:-null}" "$gpu_procs" "$mem_gib"
}

case "$ACTION" in
  start)
    start_pool
    ;;
  stop)
    stop_pool
    ;;
  restart)
    stop_pool
    start_pool
    ;;
  status)
    status_json
    ;;
  *)
    echo "Usage: $0 {start|stop|status|restart} [--env <file>]" >&2
    exit 64
    ;;
esac
