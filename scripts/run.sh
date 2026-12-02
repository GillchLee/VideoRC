#!/usr/bin/env bash
# usage: scripts/run.sh <log> <python script> [args...]
# Re-runs the script when it dies from CUDA OOM (shared GPUs fluctuate), up to 8 attempts, 120 s apart.
LOG=$1; shift
cd "$(dirname "$0")/.."
for attempt in 1 2 3 4 5 6 7 8; do
  "${VRC_PYTHON:-python}" "$@" > "$LOG" 2>&1
  code=$?
  if [ $code -eq 0 ]; then echo "[run.sh] ok (attempt $attempt)"; exit 0; fi
  if grep -qE "out of memory|cudaErrorMemoryAllocation" "$LOG"; then
    echo "[run.sh] CUDA OOM on attempt $attempt; waiting 120 s"; sleep 120; continue
  fi
  echo "[run.sh] failed with exit $code (attempt $attempt)"; exit $code
done
exit 1
