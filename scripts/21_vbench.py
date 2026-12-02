"""VBench / VBench-2.0 on the pipeline's videos: passA (source), full (edit from scratch), reuse (edit with the cache).

Three steps; the main env and the VBench envs exchange only mp4 + JSON (see VBENCH.md for the envs):
  stage  (main env, CPU)   collect outputs/<scene>/passA.mp4, outputs/mt_<scene>_<v>/{full,reuse}.mp4 into
                           <stage>/videos/<key>.mp4 + manifest.json + prompts.json
  run    (VBench env, GPU) VBench custom_input on <stage>/videos -> <stage>/<suite>/*_eval_results.json
  table  (any env, CPU)    merge -> <stage>/table.md, table.json (scene x variant x {passA, full, reuse})

usage:
  python scripts/21_vbench.py stage --scenes horse161 car161 surf161 --variants gd3,kb2e,mag --stage outputs/vbench/v1
  CUDA_VISIBLE_DEVICES=0 <envs>/vbench/bin/python scripts/21_vbench.py run --suite vbench --stage outputs/vbench/v1 \
      --vbench_root <ext>/VBench
  CUDA_VISIBLE_DEVICES=0 <envs>/vbench2/bin/python scripts/21_vbench.py run --suite vbench2 --stage outputs/vbench/v1 \
      --vbench_root <ext>/VBench/VBench-2.0
  python scripts/21_vbench.py table --stage outputs/vbench/v1
The GPU is chosen as in the other scripts (vrc/gpu.py: an explicit CUDA_VISIBLE_DEVICES is kept as set).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vrc import vbench_io as vio  # noqa: E402   (stdlib only)


def cmd_stage(a):
    with open(a.config or os.path.join(ROOT, "configs", "scenes.json")) as f:
        cfg = json.load(f)
    unknown = []
    for s in a.scenes:
        try:
            vio.scene_meta(cfg, s)
        except KeyError:
            unknown.append(s)
    if unknown:
        sys.exit(f"not in the config: {unknown}")
    entries, missing = vio.collect(os.path.join(ROOT, "outputs"), a.scenes, a.variants.split(","), cfg)
    man = vio.stage(entries, missing, a.stage, copy=a.copy)
    print(f"[stage] {len(man['entries'])} videos -> {os.path.join(a.stage, 'videos')}")
    for m in missing:
        print(f"[stage] missing: {m['key']} ({m['src']})")
    return 0


# VBench-2.0 functions whose `score / count` raises ZeroDivisionError when no video is applicable (all -1):
# multi_view_consistency.py and human_identity.py (VBench@fd18b3d).
AGGREGATES = {"multi_view_consistency", "compute_multi_view_consistency", "evaluate_id_consistency",
              "compute_human_identity", "compute_human_anatomy", "compute_human_clothes"}


def _free_port():
    s = socket.socket(); s.bind(("localhost", 0)); port = s.getsockname()[1]; s.close()
    return str(port)


def _write(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def cmd_run(a):
    if a.dims is None or len(a.dims) > 1:
        # One process per dimension, as VBench's evaluate.sh does: dimension modules set process-wide state on import
        # (e.g. VBench-2.0 multi_view_consistency.py / human_identity.py call decord.bridge.set_bridge('torch'), after
        # which human_clothes.py fails with "'Tensor' object has no attribute 'asnumpy'").
        dims = a.dims or (vio.VBENCH_DIMS if a.suite == "vbench" else vio.VBENCH2_RUN)
        rc = 0
        for d in dims:
            argv = [sys.executable, os.path.abspath(__file__), "run", "--suite", a.suite, "--stage", a.stage,
                    "--vbench_root", a.vbench_root, "--dims", d, "--imaging_quality_preprocessing_mode",
                    a.imaging_quality_preprocessing_mode, "--min_free_gb", str(a.min_free_gb), "--max_util", str(a.max_util)]
            argv += ["--local"] * a.local + ["--force"] * a.force
            print(f"[run] --- {a.suite} {d} (own process) ---", flush=True)
            rc |= subprocess.run(argv).returncode
        return 1 if rc else 0
    from vrc import gpu                              # before torch: keeps an explicit CUDA_VISIBLE_DEVICES
    gpu.select_gpu(a.min_free_gb, a.max_util)
    root = os.path.abspath(a.vbench_root)
    stage = os.path.abspath(a.stage)
    man = vio.load_manifest(stage)
    with open(os.path.join(stage, "prompts.json")) as f:
        prompts = json.load(f)
    out = os.path.join(stage, a.suite)
    os.makedirs(out, exist_ok=True)
    dims = a.dims
    os.environ.setdefault("MASTER_PORT", _free_port())
    # VBench-2.0 downloads weights with `huggingface-cli` via subprocess: use this env's bin/ as an activated env would
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    sys.path.insert(0, root)
    if a.suite == "vbench2":
        os.chdir(root)                               # VBench-2.0 resolves 'vbench2/third_party/...' from the cwd
    import torch
    if a.suite == "vbench":
        from vbench import VBench as Bench
        from vbench.distributed import dist_init
        info = os.path.join(root, "vbench", "VBench_full_info.json")
    else:
        from vbench2 import VBench2 as Bench
        from vbench2.distributed import dist_init
        info = os.path.join(root, "vbench2", "VBench2_full_info.json")
    dist_init()
    bench = Bench(torch.device("cuda"), info, out)
    kw = dict(imaging_quality_preprocessing_mode=a.imaging_quality_preprocessing_mode)
    keys = [e["key"] for e in man["entries"]]
    failed = 0
    log = dict(suite=a.suite, root=root, dims=dims, started=time.strftime("%Y-%m-%d %H:%M:%S"), runs=[])
    for dim in dims:
        # VBench (v1): one call per dimension over the whole folder. VBench-2.0: one call per video, because its
        # aggregate divides by the number of applicable videos and raises ZeroDivisionError when there are none.
        jobs = [(dim, os.path.join(stage, "videos"), keys)] if a.suite == "vbench" else [
            (f"{dim}__{k}", None, [k]) for k in keys]
        for name, vdir, ks in jobs:
            if os.path.exists(os.path.join(out, f"{name}_eval_results.json")) and not a.force:
                print(f"[run] {name}: exists, skipped"); continue
            if vdir is None:                         # VBench-2.0 custom_input lists a folder: one video per folder
                vdir = os.path.join(out, "_one", ks[0]); os.makedirs(vdir, exist_ok=True)
                dst = os.path.join(vdir, ks[0] + ".mp4")
                if not os.path.lexists(dst):
                    os.symlink(os.path.join(stage, "videos", ks[0] + ".mp4"), dst)
            pl = {os.path.join(vdir, k + ".mp4"): prompts[os.path.join(stage, "videos", k + ".mp4")] for k in ks}
            t0 = time.time()
            try:
                bench.evaluate(videos_path=vdir, name=name, prompt_list=pl, dimension_list=[dim], local=a.local,
                               read_frame=False, mode="custom_input", **kw)
                status = "ok"
                ep = os.path.join(out, f"{name}_error.json")
                if os.path.exists(ep):
                    os.remove(ep)
            except ZeroDivisionError as e:          # VBench-2.0: every video -1 (nothing to score) ...
                tb = traceback.extract_tb(e.__traceback__)
                where = f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} {tb[-1].name}: {tb[-1].line}"
                agg = a.suite == "vbench2" and tb[-1].name in AGGREGATES and "/" in (tb[-1].line or "")
                status = "invalid" if agg else "error"   # ... only when raised by the official aggregate
                failed += 0 if agg else 1
                _write(os.path.join(out, f"{name}_error.json"), dict(
                    dimension=dim, keys=ks, kind=status, where=where, traceback=traceback.format_exc(),
                    error=f"ZeroDivisionError: {e}" + (" (official aggregate: no applicable video, every per-video "
                                                       "value is -1)" if agg else "")))
            except Exception as e:                   # noqa: BLE001 — keep going with the other dimensions
                status = "error"; failed += 1
                _write(os.path.join(out, f"{name}_error.json"), dict(dimension=dim, keys=ks, kind="error",
                       error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()))
                traceback.print_exc()
            dt = time.time() - t0
            log["runs"].append(dict(name=name, dimension=dim, keys=ks, status=status, seconds=round(dt, 1)))
            print(f"[run] {name}: {status} in {dt:.0f} s", flush=True)
            torch.cuda.empty_cache()
    log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write(os.path.join(out, f"run_log_{time.strftime('%Y%m%d_%H%M%S')}.json"), log)
    return 1 if failed else 0


def cmd_table(a):
    man = vio.load_manifest(a.stage)
    md, js = [], {}
    for suite, dims in (("vbench", vio.VBENCH_DIMS), ("vbench2", vio.VBENCH2_CUSTOM)):
        d = os.path.join(a.stage, suite)
        if not os.path.isdir(d):
            continue
        scores = vio.load_scores(d)
        dims = [x for x in dims if x in scores]
        if not dims:
            continue
        rows = vio.table(man, scores, dims)
        js[suite] = dict(dims=dims, rows=rows, scores=scores)
        md += [f"## {suite}", "", vio.markdown(rows, dims), ""]
        md += [f"### {suite}: next to the existing metrics (reuse / full (passA))", "",
               vio.combined_markdown(rows, dims, os.path.join(ROOT, "outputs")), ""]
    md += ["notes:", "- imaging_quality is MUSIQ on a 0-100 scale (as VBench stores it); the other VBench dimensions are 0-1.",
           "- temporal_flickering is computed on every video, without VBench's static_filter.py (the official protocol "
           "scores static-camera prompts only), so camera / object motion lowers it.",
           "- VBench-2.0 'n/a': the official code returned -1 (dimension not applicable to the video)."]
    md += [f"- {d}: {n}" for d, n in vio.VBENCH2_NOTES.items() if "vbench2" in js and d in js["vbench2"]["dims"]]
    md += [""]
    if man.get("missing"):
        md += ["missing videos: " + ", ".join(m["key"] for m in man["missing"]), ""]
    text = "\n".join(md)
    with open(os.path.join(a.stage, "table.md"), "w") as f:
        f.write(text)
    _write(os.path.join(a.stage, "table.json"), js)
    print(text)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--scenes", nargs="+", required=True)
    s.add_argument("--variants", default="gd3,kb2e,mag")
    s.add_argument("--stage", default=os.path.join(ROOT, "outputs", "vbench", "default"))
    s.add_argument("--config", default=None)
    s.add_argument("--copy", action="store_true", help="copy the mp4s instead of symlinking them")
    r = sub.add_parser("run")
    r.add_argument("--suite", choices=["vbench", "vbench2"], required=True)
    r.add_argument("--stage", default=os.path.join(ROOT, "outputs", "vbench", "default"))
    r.add_argument("--vbench_root", required=True, help="VBench clone (vbench) or its VBench-2.0 folder (vbench2)")
    r.add_argument("--dims", nargs="+", default=None)
    r.add_argument("--local", action="store_true", help="VBench --load_ckpt_from_local")
    r.add_argument("--imaging_quality_preprocessing_mode", default="longer", help="as in VBench's evaluate.py")
    r.add_argument("--force", action="store_true", help="re-run dimensions that already have results")
    r.add_argument("--min_free_gb", type=float, default=20.0)
    r.add_argument("--max_util", type=int, default=5)
    t = sub.add_parser("table")
    t.add_argument("--stage", default=os.path.join(ROOT, "outputs", "vbench", "default"))
    a = p.parse_args(argv)
    return dict(stage=cmd_stage, run=cmd_run, table=cmd_table)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
