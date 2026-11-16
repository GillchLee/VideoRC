"""Pick a free GPU before importing torch, and wait if none is free."""
import os
import subprocess
import time


def query():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    rows = []
    for line in out.strip().splitlines():
        i, u, t, util = [x.strip() for x in line.split(",")]
        rows.append(dict(index=int(i), used_mb=int(u), total_mb=int(t),
                         free_mb=int(t) - int(u), util=int(util)))
    return rows


def busy_uuids():
    """UUIDs of GPUs that have at least one compute process (any user)."""
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
    return {line.strip() for line in out.splitlines() if line.strip()}


def pick(min_free_gb=30.0, max_util=5, exclusive=None):
    """exclusive (default: env VRC_GPU_EXCLUSIVE=1): only GPUs with NO other process at all — a resident but idle server
    (e.g. an sglang/vLLM instance) may start a benchmark at any time, and sharing the SMs would slow it down."""
    if exclusive is None:
        exclusive = os.environ.get("VRC_GPU_EXCLUSIVE", "0") == "1"
    rows = query()
    excl = {int(x) for x in os.environ.get("VRC_GPU_EXCLUDE", "").split(",") if x.strip()}   # GPU indices never to use (user request)
    rows = [r for r in rows if r["index"] not in excl]
    if exclusive:
        busy = busy_uuids()
        uu = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
        idx_busy = {int(l.split(",")[0]) for l in uu.strip().splitlines() if l.split(",")[1].strip() in busy}
        rows = [r for r in rows if r["index"] not in idx_busy]
    # a GPU with (almost) no memory in use is idle even if the utilization counter is stale (seen after a killed process)
    cands = [r for r in rows if r["free_mb"] >= min_free_gb * 1024 and (r["util"] <= max_util or r["used_mb"] < 1024)]
    if not cands:
        return None
    # prefer the emptiest GPU (most free memory, then lowest util)
    cands.sort(key=lambda r: (-r["free_mb"], r["util"]))
    return cands[0]


def select_gpu(min_free_gb=30.0, max_util=5, poll_s=60, timeout_s=None, log=print):
    """Set CUDA_VISIBLE_DEVICES to a free GPU. Must be called BEFORE `import torch`.
    Honors VRC_GPU=<index> to force a GPU, and keeps a CUDA_VISIBLE_DEVICES that is already set."""
    if timeout_s is None:  # VRC_GPU_TIMEOUT_S lets a gated queue wait days for an idle GPU (default 8 h)
        timeout_s = float(os.environ.get("VRC_GPU_TIMEOUT_S", 8 * 3600))
    forced = os.environ.get("VRC_GPU")
    if forced is None and os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" and os.environ.get("VRC_GPU_AUTO", "0") != "1":
        log(f"[gpu] using CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} as set")
        return None
    if forced is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = forced
        log(f"[gpu] forced CUDA_VISIBLE_DEVICES={forced}")
        return int(forced)
    t0 = time.time()
    waited = False
    while True:
        r = pick(min_free_gb, max_util)
        if r is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(r["index"])
            log(f"[gpu] using GPU {r['index']} (free {r['free_mb']/1024:.1f} GB, util {r['util']}%)"
                + (f" after waiting {(time.time()-t0)/60:.1f} min" if waited else ""))
            return r["index"]
        if time.time() - t0 > timeout_s:
            raise RuntimeError("no free GPU within timeout")
        if not waited:
            log(f"[gpu] no GPU with >= {min_free_gb} GB free and util <= {max_util}%"
                + (" and no other process (VRC_GPU_EXCLUSIVE=1)" if os.environ.get("VRC_GPU_EXCLUSIVE", "0") == "1" else "")
                + f"; polling every {poll_s}s")
            waited = True
        time.sleep(poll_s)
