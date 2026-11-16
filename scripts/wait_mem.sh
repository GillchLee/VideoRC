#!/bin/bash
# usage: scripts/wait_mem.sh <MemAvailable GB> [sustain checks, 30 s apart; default 10 = 5 min]
# Blocks until the host has at least <GB> of available RAM for the whole sustain window (shared machine: do not start
# RAM-heavy jobs while other users need the memory). Logs waits to logs/wait_mem.log.
need=$1; n=${2:-10}; ok=0; waited=0
while [ $ok -lt $n ]; do
  avail=$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)
  if [ "$avail" -ge "$need" ]; then ok=$((ok+1)); else ok=0; fi
  if [ $ok -lt $n ]; then
    [ $((waited % 20)) -eq 0 ] && echo "$(date +%m-%d\ %H:%M) wait_mem: need ${need} GB, avail ${avail} GB (ok ${ok}/${n})" >> logs/wait_mem.log
    waited=$((waited+1)); sleep 30
  fi
done
echo "$(date +%m-%d\ %H:%M) wait_mem: start (need ${need} GB, avail ${avail} GB)" >> logs/wait_mem.log
