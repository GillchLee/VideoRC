#!/usr/bin/env bash
# usage: scripts/gpu_job.sh <log> <python script> [args...]
# Runs one GPU job: one at a time (lock /tmp/vrc_gpu.lock), retried on CUDA OOM (scripts/run.sh).
# Optional, for shared machines (set in the environment or in scripts/local.env, which is not tracked by git):
#   VRC_MIN_RAM_GB=60      wait until the host has this much available RAM for 5 minutes (scripts/wait_mem.sh)
#   VRC_GPU_EXCLUSIVE=1    only use a GPU with no other process        VRC_GPU_EXCLUDE=1,3   never use these GPUs
#   VRC_GPU=<index>        force a GPU                                 VRC_GPU_TIMEOUT_S     max wait for a free GPU
cd "$(dirname "$0")/.."
[ -f scripts/local.env ] && { set -a; . scripts/local.env; set +a; }
[ -n "${VRC_MIN_RAM_GB-}" ] && scripts/wait_mem.sh "$VRC_MIN_RAM_GB" 10
exec flock /tmp/vrc_gpu.lock scripts/run.sh "$@"
