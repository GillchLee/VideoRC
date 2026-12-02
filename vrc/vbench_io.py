"""VBench / VBench-2.0 glue: stage the pipeline's videos as VBench `custom_input` and merge the result JSONs.

Standard library only: imported by the main env (staging, tables) and by the separate VBench envs (running),
which exchange nothing but mp4 files and JSON.

Per scene the staged set is
    <scene>__passA.mp4          source video                     outputs/<scene>/passA.mp4
    <scene>__full.mp4           edit generated from scratch      outputs/mt_<scene>_<v>/full.mp4 (the variant run with --time_full 1)
    <scene>__<variant>__reuse.mp4   edit with the region cache   outputs/mt_<scene>_<variant>/reuse.mp4
passA and full do not depend on the variant (same seed / prompt), so each scene has one of each.
"""
import glob
import json
import os
import shutil

KINDS = ("passA", "full", "reuse")

# VBench (v1) dimensions computed from the video alone (custom_input, no prompt needed).
VBENCH_DIMS = ["subject_consistency", "background_consistency", "temporal_flickering", "motion_smoothness",
               "dynamic_degree", "aesthetic_quality", "imaging_quality"]
VBENCH_EXCLUDED = {
    "object_class": "needs the object class from the official prompt suite (VBench_full_info.json auxiliary_info); "
                    "VBench.check_dimension_requires_extra_info rejects it for custom_input",
    "multiple_objects": "needs the object pair from the official prompt suite; rejected for custom_input",
    "color": "needs the target colour from the official prompt suite; rejected for custom_input",
    "spatial_relationship": "needs the object pair + relation from the official prompt suite; rejected for custom_input",
    "scene": "needs the scene label from the official prompt suite; rejected for custom_input",
    "appearance_style": "needs the style label from the official prompt suite; rejected for custom_input",
    "human_action": "accepted by custom_input, but scores whether the Kinetics-400 action named in the prompt is "
                    "recognized; our prompts are not Kinetics action phrases, so the score is not meaningful (out of scope)",
    "temporal_style": "accepted by custom_input, but a ViCLIP text-video score against the prompt's camera/temporal "
                      "style phrase from the official suite; prompt-dependent (out of scope)",
    "overall_consistency": "accepted by custom_input, but a ViCLIP text-video score against the prompt; "
                           "prompt-dependent and close to the existing CLIP score (out of scope)",
}

# VBench-2.0: the official custom_input list is Human_Anatomy, Human_Identity, Human_Clothes, Diversity,
# Multi-View_Consistency (README; VBench2.check_dimension_requires_extra_info rejects the other 13).
VBENCH2_CUSTOM = ["Human_Anatomy", "Human_Identity", "Human_Clothes", "Diversity", "Multi-View_Consistency"]
VBENCH2_EXCLUDED = {d: "rejected for custom_input by VBench2.check_dimension_requires_extra_info: scored against "
                       "the official prompt suite (VBench2_full_info.json auxiliary info / per-prompt questions)"
                    for d in ["Composition", "Dynamic_Attribute", "Dynamic_Spatial_Relationship", "Instance_Preservation",
                              "Complex_Plot", "Complex_Landscape", "Motion_Rationality", "Motion_Order_Understanding",
                              "Mechanics", "Thermotics", "Material", "Camera_Motion", "Human_Interaction"]}
VBENCH2_EXCLUDED["Diversity"] = ("custom_input but needs >= 20 videos of one prompt named <prompt>-0..19.mp4; each "
                                 "method here has one video per prompt")
# The VBench-2.0 dimensions run here (all custom_input dimensions but Diversity), with how to read them on these scenes.
VBENCH2_RUN = ["Multi-View_Consistency", "Human_Identity", "Human_Clothes", "Human_Anatomy"]
VBENCH2_NOTES = {
    "Multi-View_Consistency": "scored only when CoTracker classifies the camera as orbiting; otherwise -1 (n/a)",
    "Human_Identity": "scored only when RetinaFace finds exactly one face in frame 0 and >= 20 valid frames; otherwise n/a",
    "Human_Clothes": "LLaVA-Video yes/no (one person? same person? same clothes?) -> 1 / 0, -1 if not one person. Not "
                     "reliable without people: a synthetic red-ball clip was answered 'one person' and scored 1",
    "Human_Anatomy": "1 - abnormal / detected people (YOLO-World + ViT anomaly classifiers); 1.0 also when no person is "
                     "detected, so 1.0 on a scene without people means 'nothing to judge', not 'perfect anatomy'",
}
INVALID = -1          # VBench-2.0 per-video value for "not applicable" (no face / no orbit camera ...)


def _rel(path, root):
    return os.path.relpath(path, root)


def scene_meta(config, sc):
    """(source scene, prompt, edit) of a scene name. '<scene>e2' is the second edit ('edit2') of <scene>: same source
    video and cache, runs mt_<scene>e2_<variant> (configs/scenes_creative.json chameleon161)."""
    if sc in config["scenes"]:
        m = config["scenes"][sc]
        return sc, m["prompt"], m["edit"]
    base = sc[:-2] if sc.endswith("e2") else None
    if base in config["scenes"] and "edit2" in config["scenes"][base]:
        m = config["scenes"][base]
        return base, m["prompt"], m["edit2"]
    raise KeyError(f"scene {sc!r} is not in the config")


def collect(outputs_root, scenes, variants, config):
    """Videos to evaluate -> (entries, missing). entries: dicts key/scene/variant/kind/src/prompt.
    config: configs/scenes*.json content (source prompt for passA, edit prompt for full / reuse)."""
    entries, missing = [], []
    for sc in scenes:
        source, prompt, edit = scene_meta(config, sc)
        meta = dict(prompt=prompt, edit=edit)
        src = os.path.join(outputs_root, source, "passA.mp4")
        (entries if os.path.exists(src) else missing).append(
            dict(key=f"{sc}__passA", scene=sc, variant=None, kind="passA", src=src, prompt=meta["prompt"]))
        fulls = [(v, os.path.join(outputs_root, f"mt_{sc}_{v}", "full.mp4")) for v in variants]
        fulls = [(v, p) for v, p in fulls if os.path.exists(p)]
        if fulls:
            entries.append(dict(key=f"{sc}__full", scene=sc, variant=None, kind="full", src=fulls[0][1],
                                prompt=meta["edit"], from_variant=fulls[0][0]))
        else:
            missing.append(dict(key=f"{sc}__full", scene=sc, variant=None, kind="full",
                                src=os.path.join(outputs_root, f"mt_{sc}_<variant with --time_full 1>", "full.mp4")))
        for v in variants:
            p = os.path.join(outputs_root, f"mt_{sc}_{v}", "reuse.mp4")
            (entries if os.path.exists(p) else missing).append(
                dict(key=f"{sc}__{v}__reuse", scene=sc, variant=v, kind="reuse", src=p, prompt=meta["edit"]))
    return entries, missing


def _place(src, dst, copy=False):
    """Symlink dst -> src (relative), or copy when asked / when the filesystem has no symlinks (sshfs)."""
    if os.path.lexists(dst):
        os.remove(dst)
    if not copy:
        try:
            os.symlink(os.path.relpath(src, os.path.dirname(dst)), dst)
            if os.path.exists(dst):
                return "symlink"
            os.remove(dst)
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def stage(entries, missing, stage_dir, copy=False):
    """Write stage_dir/videos/<key>.mp4, stage_dir/prompts.json ({abs video path: prompt}, the --prompt_file
    format of VBench's evaluate.py) and stage_dir/manifest.json. Returns the manifest."""
    vdir = os.path.join(stage_dir, "videos")
    os.makedirs(vdir, exist_ok=True)
    for f in os.listdir(vdir):                       # a re-stage must not keep videos that are gone now
        if f.endswith(".mp4") and f[:-4] not in {e["key"] for e in entries}:
            os.remove(os.path.join(vdir, f))
    out = []
    for e in entries:
        dst = os.path.join(vdir, e["key"] + ".mp4")
        out.append(dict(e, video=_rel(dst, stage_dir), placed=_place(e["src"], dst, copy)))
    man = dict(entries=out, missing=missing)
    with open(os.path.join(stage_dir, "manifest.json"), "w") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    with open(os.path.join(stage_dir, "prompts.json"), "w") as f:
        json.dump({os.path.abspath(os.path.join(stage_dir, e["video"])): e["prompt"] for e in out}, f, indent=2,
                  ensure_ascii=False)
    return man


def load_manifest(stage_dir):
    with open(os.path.join(stage_dir, "manifest.json")) as f:
        return json.load(f)


def video_key(video_path):
    return os.path.splitext(os.path.basename(video_path))[0]


def _num(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return None if v == INVALID else float(v)
    return None


def load_scores(results_dir):
    """Merge every *_eval_results.json under results_dir ({dim: [mean, [{video_path, video_results}, ...]]}, the
    format VBench and VBench-2.0 write) and *_error.json (written by scripts/21_vbench.py) into {dim: {key: value}}.
    value: float, or 'n/a' (VBench-2.0 returned -1 / found nothing to score in this video) or 'error'."""
    scores = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "**", "*_eval_results.json"), recursive=True)):
        with open(p) as f:
            res = json.load(f)
        for dim, val in res.items():
            per = val[1] if isinstance(val, (list, tuple)) and len(val) > 1 else []
            for item in per:
                if isinstance(item, dict) and "video_path" in item:
                    x = _num(item.get("video_results"))
                    scores.setdefault(dim, {})[video_key(item["video_path"])] = "n/a" if x is None else x
    for p in sorted(glob.glob(os.path.join(results_dir, "**", "*_error.json"), recursive=True)):
        with open(p) as f:
            err = json.load(f)
        for k in err.get("keys", []):
            scores.setdefault(err["dimension"], {}).setdefault(k, "n/a" if err.get("kind") == "invalid" else "error")
    return scores


def table(manifest, scores, dims):
    """Rows scene x variant: {scene, variant, dims: {dim: {passA, full, reuse, delta}}} (delta = reuse - full)."""
    ent = manifest["entries"] + manifest.get("missing", [])
    scenes = list(dict.fromkeys(e["scene"] for e in ent))
    rows = []
    for sc in scenes:
        variants = list(dict.fromkeys(e["variant"] for e in ent if e["scene"] == sc and e["kind"] == "reuse"))
        for v in variants:
            row = dict(scene=sc, variant=v, dims={})
            for d in dims:
                s = scores.get(d, {})
                c = dict(passA=s.get(f"{sc}__passA"), full=s.get(f"{sc}__full"), reuse=s.get(f"{sc}__{v}__reuse"))
                c["delta"] = (c["reuse"] - c["full"]) if all(isinstance(c[k], float) for k in ("reuse", "full")) else None
                row["dims"][d] = c
            rows.append(row)
    return rows


def fmt(x, d=4):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    return f"{x:.{d}f}"


def markdown(rows, dims):
    """One line per scene x variant x dimension: passA | full | reuse | reuse - full."""
    out = ["| scene | variant | dimension | passA | full | reuse | reuse − full |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        for d in dims:
            c = r["dims"][d]
            dl = "—" if c["delta"] is None else f"{round(c['delta'], 4) + 0.0:+.4f}"     # + 0.0: no '-0.0000'
            out.append(f"| {r['scene']} | {r['variant']} | {d} | {fmt(c['passA'])} | {fmt(c['full'])} | {fmt(c['reuse'])} | {dl} |")
    return "\n".join(out)


def report_fields(outputs_root, scene, variant):
    """Existing pipeline metrics of one reuse run (reuse_report.json), for showing next to VBench."""
    p = os.path.join(outputs_root, f"mt_{scene}_{variant}", "reuse_report.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        r = json.load(f)
    clip = r.get("clip") or {}
    first = lambda x: x[0] if isinstance(x, (list, tuple)) and x else None
    return dict(frozen_pct=r.get("frozen_pct"), psnr_preserved=(r.get("reuse_vs_ref") or {}).get("psnr_in_region"),
                clip_reuse=first(clip.get("reuse")), clip_full=first(clip.get("full")))


def combined_markdown(rows, dims, outputs_root):
    """scene x variant: existing PSNR / CLIP columns, then each VBench dimension as 'reuse / full'."""
    short = {d: d.replace("_consistency", "_cons").replace("_quality", "_q") for d in dims}
    head = "| scene | variant | frozen % | preserved PSNR dB | CLIP reuse / full | " + " | ".join(
        f"{short[d]} reuse / full (passA)" for d in dims) + " |"
    out = [head, "|" + "---|" * (5 + len(dims))]
    full_clip = {}
    for r in rows:                                # CLIP of the from-scratch edit is only in the --time_full 1 run
        f = report_fields(outputs_root, r["scene"], r["variant"])
        if f.get("clip_full") is not None:
            full_clip[r["scene"]] = f["clip_full"]
    for r in rows:
        f = report_fields(outputs_root, r["scene"], r["variant"])
        cf = f.get("clip_full", None) if f.get("clip_full") is not None else full_clip.get(r["scene"])
        cells = [f"{fmt(r['dims'][d]['reuse'], 3)} / {fmt(r['dims'][d]['full'], 3)} ({fmt(r['dims'][d]['passA'], 3)})"
                 for d in dims]
        out.append(f"| {r['scene']} | {r['variant']} | {fmt(f.get('frozen_pct'), 1)} | {fmt(f.get('psnr_preserved'), 1)} | "
                   f"{fmt(f.get('clip_reuse'), 2)} / {fmt(cf, 2)} | " + " | ".join(cells) + " |")
    return "\n".join(out)
