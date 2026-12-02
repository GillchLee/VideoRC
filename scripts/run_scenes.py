"""Run the multi-turn editing pipeline for the scenes defined in configs/scenes.json.

Per scene:  build the source video + region cache  ->  object mask (GroundingDINO + SAM2, CPU)
            ->  one reuse run per variant  ->  delete the cache (unless --keep_cache)
Every step is skipped when its output already exists, so an interrupted run can simply be started again.
GPU steps go through scripts/gpu_job.sh (one job at a time, OOM retry, optional shared-machine policy).

usage:  .venv/bin/python scripts/run_scenes.py car161 horse161 --variants gd3,mag
        .venv/bin/python scripts/run_scenes.py car161 --dry_run          # print the commands only
long runs: setsid nohup .venv/bin/python scripts/run_scenes.py ... > logs/run_scenes.log 2>&1 < /dev/null &
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def load_local_env(path=None):
    """KEY=VALUE lines of scripts/local.env (machine-specific run policy, untracked) as environment defaults."""
    path = path or os.path.join(ROOT, "scripts", "local.env")
    if os.path.exists(path):
        for line in open(path):
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def load_config(path=None):
    with open(path or os.path.join(ROOT, "configs", "scenes.json")) as f:
        return json.load(f)


DIL, GATE = "@DILATE@", "@GATED_ARGS@"      # placeholders, resolved from the object mask once it exists


def resolve(argv, mask_path, var):
    """Fill the object-size placeholders of a variant ("dilate": "adaptive", "gate": {...}; see vrc/adaptive.py)."""
    if DIL not in " ".join(argv) and GATE not in argv:
        return argv, {}
    sys.path.insert(0, ROOT)
    from vrc import adaptive
    area = adaptive.object_tokens_per_frame(os.path.join(ROOT, mask_path))
    d = adaptive.dilation(area)
    gate = var.get("gate") or {}
    on = bool(gate) and area >= gate["min_tokens"]
    out = []
    for a in argv:
        if a == GATE:
            out += list(gate["args"]) if on else []
        else:
            out.append(a.replace(DIL, str(d)))
    return out, dict(object_tokens=round(area), dilate=d, gate_on=on)


def plan(tag, scene, prof, variants, mask_tag="gd3", dilate=2):
    """The commands of one scene as [(step name, output that marks it done, log, argv, uses_gpu)].
    A variant may set "dilate" (int, or "adaptive") and "gate" ({"min_tokens": n, "args": [...]}: extra args used only
    when the object has >= n tokens per latent frame); both are resolved from the mask by resolve() at run time."""
    fs = ["--frames", str(prof["frames"]), "--steps", str(prof["steps"])]
    mask = f"caches/masks/{tag}_{mask_tag}.pt"
    steps = [(
        "build", f"caches/{tag}/__all__.qpt", f"logs/03_{tag}.log",
        ["scripts/03_build_cache.py", "--tag", tag, "--prompt", scene["prompt"], "--chunks", scene["chunks"], *fs,
         "--record_uncond", "1", "--cache_point", "block_out", "--save_quant", prof["quant"], "--online_quant", "1",
         "--save_fp16", "0", *(["--skip_pass_a", "1"] if prof.get("skip_pass_a") else []),
         "--min_free_gb", str(prof["build_min_free_gb"])], True,
    ), (
        "mask", mask, f"logs/16_{tag}_{mask_tag}.log",
        ["scripts/16_auto_mask.py", "--frames", f"outputs/{tag}/passA.npz", "--text", scene["object"], "--grid", prof["grid"],
         "--out", mask, "--prompt_frames", "0,mid,last", "--device", prof.get("mask_device", "cpu")], False,
    )]
    for name, var in variants.items():
        run = f"mt_{tag}_{name}"
        d = var.get("dilate", dilate)
        d = DIL if d == "adaptive" else d
        steps.append((
            name, f"outputs/{run}/reuse_report.json", f"logs/04_{run}.log",
            ["scripts/04_reuse.py", *fs, "--caches", f"caches/{tag}/__all__.qpt",
             "--exclude_near", f"{mask}:{d}:spatial", "--prompt", scene["edit"], "--tag", run,
             "--ref_tag", tag, "--ref_file", "passA", "--clip", "1", *var["args"], *([GATE] if var.get("gate") else []),
             "--quant_gpu_gb", "0", "--min_free_gb", str(prof["reuse_min_free_gb"])], True,
        ))
    return steps


def command(log, argv, gpu):
    """Shell-level argv for one step."""
    return ["scripts/gpu_job.sh", log, *argv] if gpu else ["nice", "-n", "10", PY, *argv]


def build_done(tag):
    """A cache is complete only when the build log ends with [done] (a killed build leaves a partial .qpt)."""
    log = os.path.join(ROOT, "logs", f"03_{tag}.log")
    if not os.path.exists(os.path.join(ROOT, "caches", tag, "__all__.qpt")) or not os.path.exists(log):
        return False
    with open(log, errors="replace") as f:
        return any(line.startswith("[done]") for line in f)


def say(msg):
    print(f"[run_scenes {time.strftime('%m-%d %H:%M')}] {msg}", flush=True)


def run_scene(tag, scene, prof, variants, dry_run=False, keep_cache=False):
    steps = plan(tag, scene, prof, variants)
    reuse = [s for s in steps if s[0] not in ("build", "mask")]
    exists = lambda p: os.path.exists(os.path.join(ROOT, p))
    cache_dir = os.path.join(ROOT, "caches", tag)
    all_done = all(exists(s[1]) for s in reuse)
    if all_done:
        (print if dry_run else say)(f"# {tag}: all reuse runs exist, nothing to run")
    mask = next(s[1] for s in steps if s[0] == "mask")
    for name, out, log, argv, gpu in ([] if all_done else steps):
        done = build_done(tag) if name == "build" else exists(out)
        if name in variants and exists(mask):                   # object-size placeholders need the mask
            argv, info = resolve(argv, mask, variants[name])
            if info and not dry_run and not done:
                say(f"{tag}/{name}: {info}")
        cmd = command(log, argv, gpu)
        if dry_run:
            print(("# done: " if done else "") + shlex.join(cmd) + ("" if gpu else f" > {log} 2>&1"))
            continue
        if done:
            say(f"{tag}/{name}: exists, skipped"); continue
        if name == "build":
            shutil.rmtree(cache_dir, ignore_errors=True)        # partial cache from an interrupted build
        if not gpu and os.environ.get("VRC_MIN_RAM_GB"):        # optional host-RAM gate (see scripts/gpu_job.sh)
            subprocess.run(["scripts/wait_mem.sh", os.environ["VRC_MIN_RAM_GB"], "10"], cwd=ROOT, check=True)
        say(f"{tag}/{name}: start")
        if gpu:                                                  # gpu_job.sh writes the log itself
            rc = subprocess.run(cmd, cwd=ROOT).returncode
        else:
            with open(os.path.join(ROOT, log), "w") as f:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            say(f"{tag}/{name}: FAILED (exit {rc}), see {log}")
            if name in ("build", "mask"):                        # nothing downstream can run; do not keep ~100 GB around
                if not keep_cache:
                    shutil.rmtree(cache_dir, ignore_errors=True)
                return False
    if dry_run:
        print(f"# then: {'keep' if keep_cache else 'rm -rf'} caches/{tag}")
        return True
    ok = all(exists(s[1]) for s in reuse)
    if not keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
    say(f"scene {tag} {'done' if ok else 'INCOMPLETE'}")
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", nargs="+", help="scene tags from configs/scenes.json")
    p.add_argument("--profile", default="long161")
    p.add_argument("--variants", default="gd3,mag", help="comma-separated variant names (configs/scenes.json)")
    p.add_argument("--config", default=None)
    p.add_argument("--dry_run", action="store_true", help="print the commands and what would be skipped")
    p.add_argument("--keep_cache", action="store_true", help="do not delete the scene cache at the end")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    prof = cfg["profiles"][a.profile]
    unknown = [s for s in a.scenes if s not in cfg["scenes"]] + [v for v in a.variants.split(",") if v not in cfg["variants"]]
    if unknown:
        p.error(f"not in the config: {', '.join(unknown)}")
    variants = {v: cfg["variants"][v] for v in a.variants.split(",")}
    load_local_env()
    os.environ["VRC_PYTHON"] = PY
    os.environ.update(prof.get("env", {}))
    ok = True
    for tag in a.scenes:
        ok &= run_scene(tag, cfg["scenes"][tag], prof, variants, a.dry_run, a.keep_cache)
    if not a.dry_run:
        subprocess.run([PY, "scripts/track_results.py"], cwd=ROOT, stdout=subprocess.DEVNULL)     # refresh the results table
        say("all done" if ok else "finished with failures")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
