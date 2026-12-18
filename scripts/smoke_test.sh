#!/usr/bin/env bash
# Smoke test for the GPU stack on the target machine (Windows + WSL2 + RTX 4050).
#
# Checks, in order:
#   0. preflight: tools, NVIDIA driver, disk, free ports
#   1. GPU visible inside Docker
#   2. vLLM serving the generation model (and how much KV cache it got)
#   3. TEI serving the embedding model next to it
#   4. soak: mixed load on both for SOAK_MINUTES, logging latency + VRAM/clock/temp
#
# Every setting can be overridden with an environment variable, e.g.:
#   LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct GPU_UTIL=0.7 ./scripts/smoke_test.sh
# See docs/SMOKE_TEST.md.
set -uo pipefail

DEFAULT_VLLM_IMAGE=vllm/vllm-openai:v0.34.0   # CUDA 13 -> NVIDIA driver >= 580
FALLBACK_VLLM_IMAGE=vllm/vllm-openai:v0.11.0  # CUDA 12.8 -> NVIDIA driver >= 570
VLLM_IMAGE=${VLLM_IMAGE:-$DEFAULT_VLLM_IMAGE}
TEI_IMAGE=${TEI_IMAGE:-ghcr.io/huggingface/text-embeddings-inference:89-1.9.4}
CUDA_TEST_IMAGE=${CUDA_TEST_IMAGE:-nvidia/cuda:12.4.1-base-ubuntu22.04}
LLM_MODEL=${LLM_MODEL:-Qwen/Qwen2.5-3B-Instruct-AWQ}
EMBED_MODEL=${EMBED_MODEL:-BAAI/bge-small-en-v1.5}
GPU_UTIL=${GPU_UTIL:-0.6}            # share of total VRAM vLLM may reserve
MAX_LEN=${MAX_LEN:-4096}             # max context length per request
SOAK_MINUTES=${SOAK_MINUTES:-20}
EMBED_RATE=${EMBED_RATE:-10}         # embedding requests per second during soak
LEVELS=${LEVELS:-1,2,4,8}            # generation concurrency phases during soak
VLLM_PORT=${VLLM_PORT:-8000}
TEI_PORT=${TEI_PORT:-8080}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
TEI_CACHE=${TEI_CACHE:-$HOME/.cache/tei}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-1800}   # seconds to wait for model download + load
MIN_DRIVER_MAJOR=${MIN_DRIVER_MAJOR:-580}  # the default vLLM image is built on CUDA 13
KEEP=${KEEP:-0}                      # 1 = leave containers running at the end

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$ROOT/results/smoke/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"
ERRORS="$OUT/errors.txt"
ISSUES="$OUT/.issues"   # one issue per block, turned into errors.txt at exit
: > "$ISSUES"
VLLM_NAME=ts-smoke-vllm
TEI_NAME=ts-smoke-tei
CURRENT_STEP="startup"
FAIL_RECORDED=0

log()  { echo "$*" | tee -a "$SUMMARY"; }
step() { CURRENT_STEP="Step $1: $2"; log ""; log "== $CURRENT_STEP =="; }
ok()   { log "  OK: $*"; }
record_issue() {  # level message [hints...]
  local level=$1 msg=$2; shift 2
  {
    echo "[$level] $CURRENT_STEP"
    echo "  what: $msg"
    for hint in "$@"; do echo "  try:  $hint"; done
    echo
  } >> "$ISSUES"
}
warn() { log "  WARN: $1"; record_issue WARNING "$@"; }
fail() {
  log "  FAIL: $1"
  for hint in "${@:2}"; do log "    hint: $hint"; done
  record_issue ERROR "$@"
  FAIL_RECORDED=1
  exit 1
}

write_error_report() {  # exit_code
  local code=$1
  if [ "$code" -ne 0 ] && [ "$FAIL_RECORDED" = 0 ]; then
    record_issue ERROR "script stopped unexpectedly (exit code $code)" \
      "if you pressed Ctrl+C, just rerun; otherwise send this folder"
  fi
  {
    echo "Smoke test error report — $(date -Iseconds)"
    if [ "$code" -eq 0 ]; then echo "Result: PASSED"; else echo "Result: FAILED (stopped at: $CURRENT_STEP)"; fi
    echo "Folder: $OUT"
    echo
    echo "=================================================================="
    echo " 1. Problems found (errors and warnings, in order)"
    echo "=================================================================="
    if [ -s "$ISSUES" ]; then
      awk 'BEGIN{n=0} /^\[(ERROR|WARNING)\]/{n++; printf "%d. ", n} {print}' "$ISSUES"
    else
      echo "None."
    fi
    echo "=================================================================="
    echo " 2. Error lines from the logs (last 25 matches per file)"
    echo "=================================================================="
    local found=0 f
    for f in step0_docker_info.log step1_docker_gpu.log step2_pull_vllm.log step2_image_check.log step2_vllm_run.log vllm.log step2_chat_test.json \
             step3_pull_tei.log step3_tei_run.log tei.log; do
      [ -f "$OUT/$f" ] || continue
      local lines
      lines=$(grep -inE 'error|exception|traceback|out of memory|oom|failed|fatal|refus|denied|not found|cuda' \
              "$OUT/$f" 2>/dev/null | grep -viE 'no error|errors=0' | tail -25)
      if [ -n "$lines" ]; then
        found=1
        echo "--- $f ---"
        echo "$lines" | cut -c1-300
        echo
      fi
    done
    [ "$found" = 1 ] || echo "No error lines found in the logs."
    echo
    echo "=================================================================="
    echo " 3. Failed requests during the soak (grouped by error type)"
    echo "=================================================================="
    if [ -f "$OUT/requests.csv" ]; then
      python3 - "$OUT/requests.csv" <<'PY'
import csv, sys
from collections import Counter
rows = list(csv.DictReader(open(sys.argv[1])))
bad = [r for r in rows if r["ok"] == "0"]
print(f"{len(bad)} of {len(rows)} requests failed.")
for (kind, err), n in Counter((r["kind"], r["error"]) for r in bad).most_common(15):
    print(f"  {n:>6} x {kind:<5} {err[:200]}")
PY
    else
      echo "The soak did not run."
    fi
  } > "$ERRORS"
  rm -f "$ISSUES"
  echo
  if [ "$code" -ne 0 ] || grep -q '^\[' "$ERRORS" 2>/dev/null; then
    cat "$ERRORS"
  fi
  echo
  echo "Error report saved to: $ERRORS"
  if [ "$code" -ne 0 ]; then
    echo "Result: FAILED. Send the folder $OUT (errors.txt first)."
  fi
}

vram_used() {
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | head -1 | awk -F', *' '{print $1 " / " $2 " MiB"}'
}

on_exit() {
  local code=$?
  trap - EXIT INT TERM
  for c in "$VLLM_NAME" "$TEI_NAME"; do
    if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "$c"; then
      docker logs "$c" > "$OUT/${c#ts-smoke-}.log" 2>&1 || true
      [ "$KEEP" = 1 ] || docker rm -f "$c" >/dev/null 2>&1 || true
    fi
  done
  write_error_report "$code"
  exit "$code"
}
trap on_exit EXIT
trap 'log "  interrupted"; record_issue ERROR "interrupted (Ctrl+C or terminal closed)" "rerun when ready"; FAIL_RECORDED=1; exit 130' INT TERM

wait_healthy() {  # name url timeout
  local name=$1 url=$2 timeout=$3 start=$SECONDS
  while (( SECONDS - start < timeout )); do
    if curl -sf --noproxy '*' "$url" >/dev/null 2>&1; then return 0; fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then return 2; fi
    if (( (SECONDS - start) % 60 < 5 && SECONDS - start >= 5 )); then
      echo "    … $(( (SECONDS - start) / 60 )) min, still starting. Last log line:" \
           "$(docker logs --tail 1 "$name" 2>&1 | cut -c1-150)"
    fi
    sleep 5
  done
  return 1
}

pull_image() {  # image logfile
  if docker image inspect "$1" >/dev/null 2>&1; then ok "image already downloaded: $1"; return 0; fi
  log "  downloading $1 (first run only; progress below)"
  docker pull "$1" 2>&1 | tee "$2"
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail "could not download $1 (see $(basename "$2"))" \
    "check your internet connection and free disk space, then rerun (finished parts are kept)"
  ok "downloaded $1"
}

log "Thesis sandbox smoke test — $(date -Iseconds)"
log "Output: $OUT"
{
  echo "VLLM_IMAGE=$VLLM_IMAGE"; echo "TEI_IMAGE=$TEI_IMAGE"; echo "LLM_MODEL=$LLM_MODEL"
  echo "EMBED_MODEL=$EMBED_MODEL"; echo "GPU_UTIL=$GPU_UTIL"; echo "MAX_LEN=$MAX_LEN"
  echo "SOAK_MINUTES=$SOAK_MINUTES"; echo "EMBED_RATE=$EMBED_RATE"; echo "LEVELS=$LEVELS"
} > "$OUT/config.env"

# ---------------------------------------------------------------- step 0
step 0 "preflight"
if uname -r | grep -q -- '-Microsoft$'; then
  fail "this is WSL 1; the GPU and Docker need WSL 2" \
    "in PowerShell: wsl --update" \
    "in PowerShell: wsl --set-version <your distro name> 2   (name from: wsl -l -v)" \
    "then: wsl --set-default-version 2, and reopen the terminal"
fi
grep -qi microsoft /proc/version 2>/dev/null && ok "running inside WSL 2" || warn "not WSL (fine on native Linux)"
case "$ROOT" in /mnt/*) warn "repo is on the Windows filesystem ($ROOT); clone it inside WSL (~/...) for speed";; esac
for cmd in docker curl python3 nvidia-smi; do
  command -v "$cmd" >/dev/null || fail "'$cmd' not found" \
    "docker: install Docker Desktop and enable WSL integration for this distro" \
    "nvidia-smi: install the NVIDIA Windows driver (it provides nvidia-smi inside WSL)"
done
docker info > "$OUT/step0_docker_info.log" 2>&1 || fail "docker daemon not reachable (see step0_docker_info.log)" \
  "open Docker Desktop on Windows and wait for 'Engine running'" \
  "Docker Desktop > Settings > Resources > WSL integration: turn on your distro, Apply & restart, then reopen this terminal" \
  "if the log says 'permission denied': sudo usermod -aG docker \$USER, then reopen this terminal"
GPU_INFO=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1)
[ -n "$GPU_INFO" ] || fail "nvidia-smi returned no GPU" "update the NVIDIA Windows driver"
ok "GPU: $GPU_INFO"
DRIVER_MAJOR=$(echo "$GPU_INFO" | awk -F', *' '{print $2}' | cut -d. -f1)
if [ -n "$DRIVER_MAJOR" ] && [ "$DRIVER_MAJOR" -lt "$MIN_DRIVER_MAJOR" ]; then
  if [ "$VLLM_IMAGE" = "$DEFAULT_VLLM_IMAGE" ]; then
    fail "NVIDIA driver $DRIVER_MAJOR is too old for $VLLM_IMAGE (built on CUDA 13, needs driver >= $MIN_DRIVER_MAJOR)" \
      "recommended: update the NVIDIA driver on Windows (NVIDIA App, or nvidia.com drivers for your GPU), restart Windows, rerun" \
      "or use an older vLLM built on CUDA 12.8: VLLM_IMAGE=$FALLBACK_VLLM_IMAGE ./scripts/smoke_test.sh  (another ~10 GB download)"
  fi
  warn "driver $DRIVER_MAJOR < $MIN_DRIVER_MAJOR; using $VLLM_IMAGE, make sure its CUDA version matches your driver"
fi
ok "VRAM in use before anything starts (Windows display etc.): $(vram_used)"
FREE_GB=$(df -Pk "$HOME" | awk 'NR==2 {print int($4/1024/1024)}')
[ "${FREE_GB:-0}" -ge 30 ] && ok "free disk in \$HOME: ${FREE_GB} GB" \
  || warn "only ${FREE_GB} GB free in \$HOME; images + models need ~25 GB (Docker Desktop also stores images on its own disk)"
for p in "$VLLM_PORT" "$TEI_PORT"; do
  curl -s --noproxy '*' -o /dev/null "http://localhost:$p" && fail "port $p already in use" "stop whatever is using it, or set VLLM_PORT/TEI_PORT"
done
docker rm -f "$VLLM_NAME" "$TEI_NAME" >/dev/null 2>&1 || true
mkdir -p "$HF_CACHE" "$TEI_CACHE"
{ uname -a; echo; nvidia-smi; echo; docker version; } > "$OUT/environment.txt" 2>&1

# ---------------------------------------------------------------- step 1
step 1 "GPU inside Docker"
if docker run --rm --gpus all "$CUDA_TEST_IMAGE" nvidia-smi > "$OUT/step1_docker_gpu.log" 2>&1; then
  ok "containers can see the GPU"
else
  fail "a container with --gpus all could not run nvidia-smi (see step1_docker_gpu.log)" \
    "update Docker Desktop and the NVIDIA Windows driver; restart WSL with 'wsl --shutdown' from Windows"
fi

# ---------------------------------------------------------------- step 2
step 2 "vLLM ($LLM_MODEL, gpu-memory-utilization=$GPU_UTIL, max-model-len=$MAX_LEN)"
pull_image "$VLLM_IMAGE" "$OUT/step2_pull_vllm.log"
log "  checking that the image is intact (imports numpy, torch, vllm)…"
if docker run --rm --entrypoint python3 "$VLLM_IMAGE" -c \
     "import numpy, torch, vllm; print('numpy', numpy.__version__, 'torch', torch.__version__, 'vllm', vllm.__version__)" \
     > "$OUT/step2_image_check.log" 2>&1; then
  ok "image OK: $(tail -1 "$OUT/step2_image_check.log")"
else
  tail -5 "$OUT/step2_image_check.log" | sed 's/^/    | /' | tee -a "$SUMMARY"
  fail "the vLLM image is damaged: its own Python packages fail to import (see step2_image_check.log)" \
    "most likely its download/unpack was interrupted earlier (e.g. the disk filled up)" \
    "fix: docker rmi $VLLM_IMAGE   then rerun this script to download it again (~10 GB)" \
    "if a fresh download still fails, the release itself is broken: VLLM_IMAGE=vllm/vllm-openai:v0.33.0 ./scripts/smoke_test.sh"
fi
# newer images run "vllm serve <model>", older ones the api_server module, which needs --model
if docker image inspect --format '{{json .Config.Entrypoint}}' "$VLLM_IMAGE" 2>/dev/null | grep -q '"serve"'; then
  VLLM_MODEL_ARG="$LLM_MODEL"
else
  VLLM_MODEL_ARG="--model $LLM_MODEL"
fi
log "  starting vLLM (first run also downloads the model, ~2 GB)…"
docker run -d --name "$VLLM_NAME" --gpus all --ipc=host -p "$VLLM_PORT:8000" \
  -v "$HF_CACHE:/root/.cache/huggingface" ${HF_TOKEN:+-e HF_TOKEN="$HF_TOKEN"} \
  "$VLLM_IMAGE" $VLLM_MODEL_ARG --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MAX_LEN" \
  > "$OUT/step2_vllm_run.log" 2>&1 || fail "could not start the vLLM container (see step2_vllm_run.log)"
wait_healthy "$VLLM_NAME" "http://localhost:$VLLM_PORT/health" "$STARTUP_TIMEOUT"; rc=$?
docker logs "$VLLM_NAME" > "$OUT/vllm.log" 2>&1 || true
if [ $rc -ne 0 ]; then
  grep -iE "error|out of memory|cuda|memory" "$OUT/vllm.log" | tail -15 | sed 's/^/    | /' | tee -a "$SUMMARY"
  fail "vLLM did not become healthy (see vllm.log)" \
    "out of memory / no space for KV cache: try MAX_LEN=2048, or GPU_UTIL=0.7, or LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct-AWQ" \
    "CUDA/driver errors: update the NVIDIA driver, or try an older VLLM_IMAGE tag" \
    "fallback: Ollama for generation (tell Claude what failed)"
fi
ok "vLLM healthy; VRAM now $(vram_used)"
grep -iE "kv cache|gpu blocks|maximum concurrency" "$OUT/vllm.log" | tail -4 | sed 's/^/    | /' | tee -a "$SUMMARY"
RESP=$(curl -s --noproxy '*' "http://localhost:$VLLM_PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$LLM_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in five words.\"}],\"max_tokens\":20}")
echo "$RESP" > "$OUT/step2_chat_test.json"
echo "$RESP" | grep -q '"choices"' && ok "test completion works" || fail "test completion failed (see step2_chat_test.json)"

# ---------------------------------------------------------------- step 3
step 3 "TEI ($EMBED_MODEL) next to vLLM"
pull_image "$TEI_IMAGE" "$OUT/step3_pull_tei.log"
docker run -d --name "$TEI_NAME" --gpus all -p "$TEI_PORT:80" -v "$TEI_CACHE:/data" \
  ${HF_TOKEN:+-e HF_TOKEN="$HF_TOKEN"} "$TEI_IMAGE" --model-id "$EMBED_MODEL" \
  > "$OUT/step3_tei_run.log" 2>&1 || fail "could not start the TEI container (see step3_tei_run.log)"
wait_healthy "$TEI_NAME" "http://localhost:$TEI_PORT/health" "$STARTUP_TIMEOUT"; rc=$?
docker logs "$TEI_NAME" > "$OUT/tei.log" 2>&1 || true
if [ $rc -ne 0 ]; then
  grep -iE "error|memory|cuda" "$OUT/tei.log" | tail -10 | sed 's/^/    | /' | tee -a "$SUMMARY"
  fail "TEI did not become healthy (see tei.log)" \
    "no VRAM left: rerun with GPU_UTIL=0.5" \
    "or run embeddings on the CPU: TEI_IMAGE=ghcr.io/huggingface/text-embeddings-inference:cpu-1.9.4"
fi
ok "TEI healthy; VRAM now $(vram_used)"
RESP=$(curl -s --noproxy '*' "http://localhost:$TEI_PORT/embed" -H 'Content-Type: application/json' \
  -d '{"inputs":"what is the price of AAPL?"}')
DIM=$(echo "$RESP" | python3 -c "import sys,json; print(len(json.load(sys.stdin)[0]))" 2>/dev/null)
[ -n "$DIM" ] && ok "test embedding works (dimension $DIM)" || fail "test embedding failed: $RESP"

# ---------------------------------------------------------------- step 4
step 4 "soak: ${SOAK_MINUTES} min, generation concurrency $LEVELS + embeddings at ${EMBED_RATE}/s"
log "  keep the laptop plugged in; don't use the GPU for anything else meanwhile"
python3 "$ROOT/scripts/smoke_load.py" --model "$LLM_MODEL" \
  --vllm-url "http://localhost:$VLLM_PORT" --tei-url "http://localhost:$TEI_PORT" \
  --minutes "$SOAK_MINUTES" --levels "$LEVELS" --embed-rate "$EMBED_RATE" --out "$OUT" \
  2>&1 | tee -a "$SUMMARY"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "soak had too many failed requests (see requests.csv)"
docker ps --format '{{.Names}}' | grep -qx "$VLLM_NAME" || fail "vLLM died during the soak (see vllm.log)"
docker ps --format '{{.Names}}' | grep -qx "$TEI_NAME" || fail "TEI died during the soak (see tei.log)"

log ""
log "Result: PASSED. Send $OUT back (summary.txt + summary.json are the important ones)."
CURRENT_STEP="finished"
