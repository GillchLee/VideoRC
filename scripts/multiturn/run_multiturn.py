"""4-turn editing with stacked (overlay) region caches, plus two references per turn. Run from the repo root (see MULTITURN.md).

Per scene (configs/scenes_multiturn.json):
  t0       build the source video + full cache                      <OUT>/<sc>_t0/passA.mp4, <CACHES>/<sc>_t0/__all__.qpt
  turn t   mask   : GroundingDINO + SAM2 on the previous turn's video (object = the thing this turn replaces)
           chain  : caches = [rec_{t-1}, ..., rec_1, source] (first wins), mask dilated 2, cumulative prompt,
                    size-gated key_bias (stage s1); records its recomputed rows -> rec_t (not on the last turn);
                    --time_full 1 also generates `full` = the cumulative prompt from scratch     <OUT>/<sc>_t<t>/
           anchor : (t >= 2) source cache only, mask = union of masks 1..t, same prompt/gate     <OUT>/<sc>_t<t>_anc/
  metrics  scripts/multiturn/metrics.py while the lossless frames exist -> <OUT>/<sc>_metrics.json
  cleanup  keep mp4 + json; delete npz, masks, mask PNGs and this scene's caches
usage: python scripts/multiturn/run_multiturn.py [scenes ...] [--dry_run]
env:   VRC_OUTPUTS (videos), VRC_CACHES (caches), VRC_CACHE_ROOTS (optional comma list of disks for the caches),
       CUDA_VISIBLE_DEVICES (one GPU)
"""
import argparse, glob, json, os, shlex, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
OUT = os.environ.get("VRC_OUTPUTS") or os.path.join(ROOT, "outputs")
CACHES = os.environ.get("VRC_CACHES") or os.path.join(ROOT, "caches")


ROOTS = [r for r in (os.environ.get("VRC_CACHE_ROOTS") or "").split(",") if r]


def place(name, need_gb):
    """Put CACHES/<name> on the root (VRC_CACHE_ROOTS) with the most free space, as a symlink. No roots: plain CACHES/<name>."""
    link = os.path.join(CACHES, name)
    if not ROOTS or os.path.lexists(link):
        return None
    free = {r: shutil.disk_usage(r).free / 1e9 for r in ROOTS}
    fits = {r: f - need_gb for r, f in free.items() if f - need_gb >= 3}   # best fit: the root left with the least room
    if not fits:
        raise RuntimeError(f"no cache root with {need_gb:.0f} GB free: {free}")
    root = min(fits, key=fits.get)
    target = os.path.join(root, name); os.makedirs(target, exist_ok=True); os.symlink(target, link)
    return root


def _rm(path):
    if os.path.islink(path):
        tgt = os.path.realpath(path); os.unlink(path); shutil.rmtree(tgt, ignore_errors=True)
    else:
        shutil.rmtree(path, ignore_errors=True)


def say(msg):
    print(f"[multiturn {time.strftime('%m-%d %H:%M')}] {msg}", flush=True)


def gpu(log, argv):
    return ["scripts/gpu_job.sh", log, *argv]


def union_mask(paths, out):
    import torch
    ms = [torch.load(p, map_location="cpu") for p in paths]
    idx = torch.unique(torch.cat([m["indices"] for m in ms]))
    torch.save({"indices": idx, "grid": ms[0]["grid"], "region_name": os.path.basename(out),
                "source": "union of " + ",".join(os.path.basename(p) for p in paths)}, out)


def scene_plan(sc, meta, prof):
    """[(name, done_marker, kind, argv or callable)] in run order. kind: gpu | cpu | py."""
    fs = ["--frames", str(prof["frames"]), "--steps", str(prof["steps"])]
    t0 = f"{sc}_t0"; src_cache = os.path.join(CACHES, t0, "__all__.qpt")
    mdir = os.path.join(CACHES, "masks"); masks = []
    steps = [("build", src_cache, "gpu", gpu(f"logs/mt4_03_{t0}.log", [
        "scripts/03_build_cache.py", "--tag", t0, "--prompt", meta["prompt"], "--chunks", meta["chunks"], *fs,
        "--record_uncond", "1", "--cache_point", "block_out", "--save_quant", prof["quant"], "--online_quant", "1",
        "--save_fp16", "0", "--skip_pass_a", "1", "--min_free_gb", "30"]))]
    recs = []
    for t, turn in enumerate(meta["turns"], 1):
        prev_tag, prev_file = (t0, "passA") if t == 1 else (f"{sc}_t{t-1}", "reuse")
        mask = os.path.join(mdir, f"{sc}_t{t}.pt"); masks.append(mask)
        steps.append((f"t{t}/mask", mask, "cpu", [
            PY, "scripts/16_auto_mask.py", "--frames", os.path.join(OUT, prev_tag, prev_file + ".npz"), "--text", turn["object"],
            "--grid", prof["grid"], "--out", mask, "--prompt_frames", "0,mid,last", "--device", "cuda"]))
        tag = f"{sc}_t{t}"
        common = ["scripts/04_reuse.py", *fs, "--prompt", turn["prompt"], "--clip", "1", "--quant_gpu_gb", "0", "--min_free_gb", "30"]
        chain = common + ["--caches", ",".join(recs[::-1] + [src_cache]), "--exclude_near", f"{mask}:{prof['dilate']}:spatial",
                          "--tag", tag, "--ref_tag", prev_tag, "--ref_file", prev_file, "--time_full", "1", "@GATE@"]
        rec = f"{sc}_t{t}rec"
        if t < len(meta["turns"]):
            chain += ["--record_out", rec, "--record_scope", "active", "--record_resident", "@RESIDENT@", "--record_fp16", "0",
                      "--record_quant", prof["record_quant"]]
        steps.append((f"t{t}/chain", os.path.join(OUT, tag, "reuse_report.json"), "gpu", (gpu(f"logs/mt4_04_{tag}.log", chain), mask)))
        if t < len(meta["turns"]):
            recs.append(os.path.join(CACHES, rec, "__active__.qpt"))
        if t >= 2:
            umask = os.path.join(mdir, f"{sc}_u{t}.pt")
            steps.append((f"t{t}/union", umask, "py", (union_mask, list(masks), umask)))
            atag = f"{tag}_anc"
            aprev = f"{sc}_t1" if t == 2 else f"{sc}_t{t-1}_anc"
            anc = common + ["--caches", src_cache, "--exclude_near", f"{umask}:{prof['dilate']}:spatial", "--tag", atag,
                            "--ref_tag", aprev, "--ref_file", "reuse", "--time_full", "0", "@GATE@"]
            steps.append((f"t{t}/anchor", os.path.join(OUT, atag, "reuse_report.json"), "gpu", (gpu(f"logs/mt4_04_{atag}.log", anc), mask)))
    steps.append(("metrics", os.path.join(OUT, f"{sc}_metrics.json"), "cpu",
                  [PY, os.path.join(HERE, "metrics.py"), sc, "--out", os.path.join(OUT, f"{sc}_metrics.json")]))
    return steps


def record_resident(argv, mask, prof):
    """'ram' (pinned; released right after the record is saved, vrc/reuse.py) when this turn's record buffer (bf16,
    cond + uncond, active tokens) fits in MemAvailable with a 40 GB margin, else 'file' (on VRC_CACHES).
    'file' writes the buffer to disk inside the timed generation loop and inflated the latency 2-4x (11-24), so it is
    only the fallback."""
    if "@RESIDENT@" not in argv:
        return argv, None
    from vrc.cache_merge import near_mask
    grid = tuple(int(x) for x in prof["grid"].split(","))
    active = int(near_mask(f"{mask}:{prof['dilate']}:spatial", grid).sum())
    need = active * prof["steps"] * 30 * 1536 * 2 * 2                     # T x L x C x bf16 x (cond, uncond)
    mem = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    mode = "ram" if need < mem - 40e9 else "file"
    return [mode if a == "@RESIDENT@" else a for a in argv], dict(active=active, buffer_gb=round(need / 1e9, 1),
                                                                   mem_available_gb=round(mem / 1e9), resident=mode)


def gate_args(argv, mask, gate):
    """Fill @GATE@ from the size of THIS turn's object (stage s1 rule, vrc/adaptive.py)."""
    from vrc import adaptive
    area = adaptive.object_tokens_per_frame(mask)
    on = area >= gate["min_tokens"]
    out = []
    for a in argv:
        out += (list(gate["args"]) if on else []) if a == "@GATE@" else [a]
    return out, dict(object_tokens=round(area), key_bias=on)


def cleanup(sc):
    """Keep mp4 + json (reports, metrics); delete frames, masks, mask PNGs and the caches of this scene."""
    for d in glob.glob(os.path.join(OUT, f"{sc}_t*")):
        for f in glob.glob(os.path.join(d, "*.npz")) + glob.glob(os.path.join(d, "*.png")):
            os.remove(f)
    for d in glob.glob(os.path.join(CACHES, f"{sc}_t*")):
        _rm(d)
    for f in glob.glob(os.path.join(CACHES, "masks", f"{sc}_*")):
        os.remove(f)
    shutil.rmtree(os.path.join(CACHES, "_merged"), ignore_errors=True)


def run_scene(sc, meta, prof, dry):
    exists = lambda p: os.path.exists(p if os.path.isabs(p) else os.path.join(ROOT, p))
    for name, done, kind, spec in scene_plan(sc, meta, prof):
        if kind == "py":
            fn, *args = spec
            if dry:
                print(f"# {name}: {fn.__name__}{tuple(os.path.basename(str(a)) for a in args)}"); continue
            if not exists(done):
                fn(*args)
            continue
        argv, mask = spec if isinstance(spec, tuple) else (spec, None)
        if dry:
            print(("# done: " if exists(done) else "") + shlex.join(argv)); continue
        if exists(done):
            say(f"{sc}/{name}: exists, skipped"); continue
        if name == "build":
            root = place(f"{sc}_t0", 55)
            if root:
                say(f"{sc}/build: cache on {root}")
        if mask is not None:
            argv, info = gate_args(argv, mask, prof["gate"])
            argv, rinfo = record_resident(argv, mask, prof)
            if rinfo and "--record_out" in argv:
                rec = argv[argv.index("--record_out") + 1]
                root = place(rec, rinfo["active"] * 1.6e-3)              # int4 record ~1.49 MB / token (cond + uncond)
                rinfo["root"] = root
            say(f"{sc}/{name}: {info}" + (f" record {rinfo}" if rinfo else ""))
        say(f"{sc}/{name}: start")
        if kind == "gpu":
            rc = subprocess.run(argv, cwd=ROOT).returncode
        else:
            with open(os.path.join(ROOT, "logs", f"mt4_{sc}_{name.replace('/', '_')}.log"), "w") as f:
                rc = subprocess.run(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            say(f"{sc}/{name}: FAILED (exit {rc})")
            return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="*")
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "scenes_multiturn.json"))
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--keep", action="store_true", help="no cleanup (debugging)")
    a = p.parse_args()
    cfg = json.load(open(a.config))
    prof = cfg["profile"]
    os.environ.update(prof.get("env", {})); os.environ["VRC_PYTHON"] = PY
    os.makedirs(os.path.join(CACHES, "masks"), exist_ok=True); os.makedirs(OUT, exist_ok=True)
    ok = True
    for sc in a.scenes or list(cfg["scenes"]):
        say(f"scene {sc}: start")
        try:
            good = run_scene(sc, cfg["scenes"][sc], prof, a.dry_run)
        except RuntimeError as e:                       # e.g. no disk room for a cache: fail this scene, keep going
            say(f"scene {sc}: FAILED ({e})"); good = False
        ok &= good
        if not a.dry_run and not a.keep:
            cleanup(sc)
        if not a.dry_run:
            say(f"scene {sc}: {'done' if good else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
