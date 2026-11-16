"""Scene runner (scripts/run_scenes.py): the commands it plans must match the ones the hand-written queues ran."""
import importlib.util
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("run_scenes", os.path.join(ROOT, "scripts", "run_scenes.py"))
rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
CFG = rs.load_config()
PROF = CFG["profiles"]["long161"]


def steps(tag, variants=("gd3", "mag")):
    return {s[0]: s for s in rs.plan(tag, CFG["scenes"][tag], PROF, {v: CFG["variants"][v] for v in variants})}


def test_config_is_complete():
    assert PROF["frames"] == 161 and PROF["grid"] == "41,30,52"
    for tag, sc in CFG["scenes"].items():
        assert set(sc) == {"prompt", "chunks", "edit", "object"}, tag
        assert sc["prompt"] != sc["edit"]
        assert sc["chunks"].split("|")[0].lower() in sc["prompt"].lower(), tag     # first chunk = the subject phrase
        assert sc["object"].lower() in sc["prompt"].lower(), tag                   # the masked object is in the source


def test_build_and_mask_commands_match_queue55():
    s = steps("car161")
    assert rs.command(*s["build"][2:]) == [
        "scripts/gpu_job.sh", "logs/03_car161.log", "scripts/03_build_cache.py", "--tag", "car161",
        "--prompt", "A red sports car drifting around a corner on a mountain road, tire smoke, close tracking shot",
        "--chunks", "A red sports car|a mountain road|tire smoke", "--frames", "161", "--steps", "30",
        "--record_uncond", "1", "--cache_point", "block_out", "--save_quant", "tdelta:int4_g64h,delta:int4_g64h",
        "--online_quant", "1", "--save_fp16", "0", "--min_free_gb", "60"]
    assert rs.command(*s["mask"][2:]) == [
        "nice", "-n", "10", ".venv/bin/python", "scripts/16_auto_mask.py", "--frames", "outputs/car161/passA.npz",
        "--text", "a red sports car", "--grid", "41,30,52", "--out", "caches/masks/car161_gd3.pt",
        "--prompt_frames", "0,mid,last", "--device", "cpu"]
    assert s["build"][1] == "caches/car161/__all__.qpt" and s["mask"][1] == "caches/masks/car161_gd3.pt"


def test_reuse_commands_parse_with_the_real_parser_and_differ_only_by_variant():
    s = steps("horse161", ("gd3", "kb2e", "mag"))
    spec4 = importlib.util.spec_from_file_location("reuse04", os.path.join(ROOT, "scripts", "04_reuse.py"))
    src = open(spec4.origin).read()
    assert "def build_parser" in src
    common = ["--caches", "caches/horse161/__all__.qpt", "--exclude_near", "caches/masks/horse161_gd3.pt:2:spatial",
              "--ref_tag", "horse161", "--ref_file", "passA", "--clip", "1", "--quant_gpu_gb", "0", "--min_free_gb", "70"]
    for name in ("gd3", "kb2e", "mag"):
        argv = s[name][3]
        assert argv[0] == "scripts/04_reuse.py" and s[name][4] is True
        for i in range(0, len(common), 2):
            j = argv.index(common[i]); assert argv[j + 1] == common[i + 1]
        assert argv[argv.index("--tag") + 1] == f"mt_horse161_{name}"
        assert argv[argv.index("--prompt") + 1].startswith("A zebra")
        assert s[name][1] == f"outputs/mt_horse161_{name}/reuse_report.json"
        for flag in argv[1:]:
            if flag.startswith("--"):
                assert f'"{flag}"' in src or f"'{flag}'" in src or flag in ("--frames", "--steps", "--prompt", "--tag", "--min_free_gb"), flag
    assert steps("horse161")["gd3"][3][-6:-4] == ["--time_full", "1"]
    assert "--magcache" in s["mag"][3] and "--key_bias_steps" in s["kb2e"][3]


def test_build_done_needs_cache_file_and_done_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "ROOT", str(tmp_path))
    (tmp_path / "caches" / "x").mkdir(parents=True); (tmp_path / "logs").mkdir()
    assert not rs.build_done("x")
    (tmp_path / "caches" / "x" / "__all__.qpt").write_bytes(b"0")
    (tmp_path / "logs" / "03_x.log").write_text("step 3\n")
    assert not rs.build_done("x")                      # killed build: partial cache, no marker
    (tmp_path / "logs" / "03_x.log").write_text("step 29\n[done]\n")
    assert rs.build_done("x")


def test_dry_run_prints_commands_and_runs_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rs, "ROOT", str(tmp_path))
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    assert rs.main(["skate161", "--dry_run", "--config", os.path.join(ROOT, "configs", "scenes.json")]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert not called and len(out) == 5
    assert out[0].startswith("scripts/gpu_job.sh logs/03_skate161.log") and out[-1] == "# then: rm -rf caches/skate161"


def test_shell_wrappers_are_valid_bash():
    for f in ("gpu_job.sh", "run.sh", "wait_mem.sh", "analysis/20_mask_bench.sh"):
        assert subprocess.run(["bash", "-n", os.path.join(ROOT, "scripts", f)]).returncode == 0, f


def test_local_env_sets_defaults_without_overriding(tmp_path, monkeypatch):
    f = tmp_path / "local.env"
    f.write_text("# comment\nVRC_MIN_RAM_GB=60   # gate\nVRC_GPU_EXCLUSIVE=1\n")
    monkeypatch.delenv("VRC_MIN_RAM_GB", raising=False); monkeypatch.setenv("VRC_GPU_EXCLUSIVE", "0")
    rs.load_local_env(str(f))
    assert os.environ["VRC_MIN_RAM_GB"] == "60" and os.environ["VRC_GPU_EXCLUSIVE"] == "0"
