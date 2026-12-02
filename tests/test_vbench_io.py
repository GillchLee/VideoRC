"""VBench glue (vrc/vbench_io.py, scripts/21_vbench.py stage/table): staging names, prompt file, result merging.
No VBench install, no GPU, no video decoding: the 'videos' are placeholder files."""
import importlib.util
import json
import os

from vrc import vbench_io as vio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "configs", "scenes.json")))
spec = importlib.util.spec_from_file_location("vb21", os.path.join(ROOT, "scripts", "21_vbench.py"))
vb = importlib.util.module_from_spec(spec); spec.loader.exec_module(vb)


def fake_outputs(root, scene="car161", variants=("gd3", "mag"), full_in="gd3", clip=True):
    def touch(p, text="x"):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(text)
    touch(os.path.join(root, scene, "passA.mp4"), "A")
    for v in variants:
        d = os.path.join(root, f"mt_{scene}_{v}")
        touch(os.path.join(d, "reuse.mp4"), "R" + v)
        rep = dict(frozen_pct=60.4, reuse_vs_ref=dict(psnr_in_region=45.8, psnr_out_region=20.1),
                   clip=dict(reuse=[31.0, 0.99], full=([32.5, 0.98] if v == full_in else None)) if clip else None)
        if v == full_in:
            touch(os.path.join(d, "full.mp4"), "F")
        touch(os.path.join(d, "reuse_report.json"), json.dumps(rep))


def test_dimension_lists_cover_the_official_ones():
    v1 = ['subject_consistency', 'background_consistency', 'temporal_flickering', 'motion_smoothness', 'dynamic_degree',
          'aesthetic_quality', 'imaging_quality', 'object_class', 'multiple_objects', 'human_action', 'color',
          'spatial_relationship', 'scene', 'temporal_style', 'appearance_style', 'overall_consistency']
    assert set(vio.VBENCH_DIMS) | set(vio.VBENCH_EXCLUDED) == set(v1)
    assert not set(vio.VBENCH_DIMS) & set(vio.VBENCH_EXCLUDED)
    v2 = ["Human_Anatomy", "Human_Identity", "Human_Clothes", "Diversity", "Composition", "Dynamic_Spatial_Relationship",
          "Dynamic_Attribute", "Motion_Order_Understanding", "Human_Interaction", "Complex_Landscape", "Complex_Plot",
          "Camera_Motion", "Motion_Rationality", "Instance_Preservation", "Mechanics", "Thermotics", "Material",
          "Multi-View_Consistency"]
    assert set(vio.VBENCH2_CUSTOM) | set(vio.VBENCH2_EXCLUDED) == set(v2) and len(v2) == 18
    assert set(vio.VBENCH2_CUSTOM) & set(vio.VBENCH2_EXCLUDED) == {"Diversity"}   # custom, but not usable here


def test_collect_and_stage(tmp_path):
    out = tmp_path / "outputs"
    fake_outputs(str(out), variants=("gd3", "mag"))
    entries, missing = vio.collect(str(out), ["car161", "horse161"], ["gd3", "kb2e", "mag"], CFG)
    keys = [e["key"] for e in entries]
    assert keys == ["car161__passA", "car161__full", "car161__gd3__reuse", "car161__mag__reuse"]
    assert {m["key"] for m in missing} == {"car161__kb2e__reuse", "horse161__passA", "horse161__full",
                                           "horse161__gd3__reuse", "horse161__kb2e__reuse", "horse161__mag__reuse"}
    e = {x["key"]: x for x in entries}
    assert e["car161__full"]["from_variant"] == "gd3"
    assert e["car161__passA"]["prompt"] == CFG["scenes"]["car161"]["prompt"]
    assert e["car161__mag__reuse"]["prompt"] == CFG["scenes"]["car161"]["edit"] == e["car161__full"]["prompt"]

    st = tmp_path / "stage"
    man = vio.stage(entries, missing, str(st))
    vids = sorted(os.listdir(st / "videos"))
    assert vids == sorted(k + ".mp4" for k in keys)
    assert open(st / "videos" / "car161__full.mp4").read() == "F"          # the link / copy points at full.mp4
    assert open(st / "videos" / "car161__mag__reuse.mp4").read() == "Rmag"
    prompts = json.load(open(st / "prompts.json"))                           # VBench --prompt_file format
    assert set(prompts) == {str(st / "videos" / v) for v in vids}
    assert vio.load_manifest(str(st)) == man

    man2 = vio.stage(entries[:2], missing, str(st), copy=True)             # re-stage drops stale videos
    assert sorted(os.listdir(st / "videos")) == ["car161__full.mp4", "car161__passA.mp4"]
    assert all(x["placed"] == "copy" for x in man2["entries"])
    assert not os.path.islink(st / "videos" / "car161__full.mp4")


def write_results(d, name, dim, per):
    os.makedirs(d, exist_ok=True)
    vals = [v for v in per.values() if isinstance(v, (int, float))]
    json.dump({dim: [sum(vals) / max(len(vals), 1), [{"video_path": f"/x/videos/{k}.mp4", "video_results": v}
                                                     for k, v in per.items()]]},
              open(os.path.join(d, f"{name}_eval_results.json"), "w"))


def test_scores_table_and_markdown(tmp_path):
    out = tmp_path / "outputs"
    fake_outputs(str(out))
    entries, missing = vio.collect(str(out), ["car161"], ["gd3", "mag"], CFG)
    st = tmp_path / "stage"
    man = vio.stage(entries, missing, str(st))
    v1 = st / "vbench"
    write_results(str(v1), "subject_consistency", "subject_consistency",
                  {"car161__passA": 0.95, "car161__full": 0.94, "car161__gd3__reuse": 0.93, "car161__mag__reuse": 0.90})
    write_results(str(v1), "dynamic_degree", "dynamic_degree",          # VBench writes a bool per video here
                  {"car161__passA": True, "car161__full": True, "car161__gd3__reuse": False, "car161__mag__reuse": True})
    s = vio.load_scores(str(v1))
    assert s["dynamic_degree"]["car161__gd3__reuse"] == 0.0 and s["dynamic_degree"]["car161__full"] == 1.0
    rows = vio.table(man, s, ["subject_consistency", "dynamic_degree"])
    assert [(r["scene"], r["variant"]) for r in rows] == [("car161", "gd3"), ("car161", "mag")]
    c = rows[1]["dims"]["subject_consistency"]
    assert (c["passA"], c["full"], c["reuse"]) == (0.95, 0.94, 0.90) and abs(c["delta"] - (-0.04)) < 1e-9
    md = vio.markdown(rows, ["subject_consistency"])
    assert "| car161 | mag | subject_consistency | 0.9500 | 0.9400 | 0.9000 | -0.0400 |" in md
    cm = vio.combined_markdown(rows, ["subject_consistency"], str(out))
    assert "| car161 | mag | 60.4 | 45.8 | 31.00 / 32.50 | 0.900 / 0.940 (0.950) |" in cm   # scratch CLIP from gd3


def test_vbench2_invalid_and_errors(tmp_path):
    d = tmp_path / "vbench2"
    write_results(str(d), "Human_Identity__car161__passA", "Human_Identity", {"car161__passA": 0.8})
    write_results(str(d), "Human_Identity__car161__full", "Human_Identity", {"car161__full": -1})   # not applicable
    os.makedirs(d, exist_ok=True)
    json.dump(dict(dimension="Multi-View_Consistency", keys=["car161__passA"], kind="invalid", error="ZeroDivisionError"),
              open(d / "Multi-View_Consistency__car161__passA_error.json", "w"))
    json.dump(dict(dimension="Multi-View_Consistency", keys=["car161__full"], kind="error", error="RuntimeError"),
              open(d / "Multi-View_Consistency__car161__full_error.json", "w"))
    s = vio.load_scores(str(d))
    assert s["Human_Identity"] == {"car161__passA": 0.8, "car161__full": "n/a"}
    assert s["Multi-View_Consistency"] == {"car161__passA": "n/a", "car161__full": "error"}


def test_script_stage_and_table(tmp_path, monkeypatch, capsys):
    out = tmp_path / "outputs"
    fake_outputs(str(out))
    monkeypatch.setattr(vb, "ROOT", str(tmp_path))                       # outputs/ is read relative to ROOT
    st = tmp_path / "stage"
    assert vb.main(["stage", "--scenes", "car161", "--variants", "gd3,mag", "--stage", str(st),
                    "--config", os.path.join(ROOT, "configs", "scenes.json")]) == 0
    write_results(str(st / "vbench"), "imaging_quality", "imaging_quality",
                  {"car161__passA": 0.6, "car161__full": 0.62, "car161__gd3__reuse": 0.61, "car161__mag__reuse": 0.55})
    assert vb.main(["table", "--stage", str(st)]) == 0
    t = json.load(open(st / "table.json"))
    assert t["vbench"]["dims"] == ["imaging_quality"]
    assert "| car161 | gd3 | imaging_quality | 0.6000 | 0.6200 | 0.6100 | -0.0100 |" in open(st / "table.md").read()


def test_second_edit_uses_the_source_video(tmp_path):
    cfg = json.load(open(os.path.join(ROOT, "configs", "scenes_creative.json")))
    out = tmp_path / "outputs"
    fake_outputs(str(out), scene="chameleon161", variants=("gd3",))
    fake_outputs(str(out), scene="chameleon161e2", variants=("gd3",))
    os.remove(out / "chameleon161e2" / "passA.mp4")                       # the e2 runs have no source of their own
    entries, missing = vio.collect(str(out), ["chameleon161e2"], ["gd3"], cfg)
    e = {x["key"]: x for x in entries}
    assert not missing and e["chameleon161e2__passA"]["src"] == str(out / "chameleon161" / "passA.mp4")
    assert e["chameleon161e2__gd3__reuse"]["prompt"] == cfg["scenes"]["chameleon161"]["edit2"]
    assert e["chameleon161e2__passA"]["prompt"] == cfg["scenes"]["chameleon161"]["prompt"]
    try:
        vio.scene_meta(cfg, "moon161e2"); assert False
    except KeyError:
        pass


def test_summarize_long_vbench_flag(tmp_path):
    import subprocess, sys
    st = tmp_path / "stage"
    ents = [dict(key=f"zz161__{k}", scene="zz161", variant=v, kind=kind, src="", prompt="p")
            for k, v, kind in (("passA", None, "passA"), ("full", None, "full"), ("gd3__reuse", "gd3", "reuse"))]
    os.makedirs(st)
    json.dump(dict(entries=ents, missing=[]), open(st / "manifest.json", "w"))
    write_results(str(st / "vbench"), "aesthetic_quality", "aesthetic_quality",
                  {"zz161__passA": 0.5, "zz161__full": 0.52, "zz161__gd3__reuse": 0.51})
    run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "summarize_long.py"), *a],
                                    capture_output=True, text=True, check=True).stdout
    plain = run("zz161")
    both = run("zz161", "--vbench", str(st))
    assert both.startswith(plain) and "aesthetic_q reuse / full (passA)" in both
    assert "| zz161 | gd3 | — | — | — / — | 0.510 / 0.520 (0.500) |" in both


def test_compare_layout():
    spec = importlib.util.spec_from_file_location("cmp22", os.path.join(ROOT, "scripts", "22_compare.py"))
    cmp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cmp)
    import numpy as np
    a = np.zeros((5, 16, 20, 3), np.uint8); b = np.full((4, 16, 20, 3), 100, np.uint8)
    sbs = cmp.side_by_side([a, b, b], ["a", "b", "c"], gap=2)
    assert sbs.shape == (4, 16 + 32, 3 * 20 + 2 * 2, 3) and sbs.dtype == np.uint8   # shortest length, labels, gaps
    assert (sbs[:, 32:, 22:42] == 100).all() and (sbs[:, :, 20:22] == 255).all()
    st = cmp.strip([a, b], ["a", "b"], sel=(0, 3, 160), scale=1)
    assert st.shape == (2 * (16 + 32), 3 * 20, 3)
    st = cmp.strip([a, b], ["a", "b"], sel=(0, 3), scale=2)              # downscaled frames, full-size label bar
    assert st.shape == (2 * (8 + 32), 2 * 10, 3)
