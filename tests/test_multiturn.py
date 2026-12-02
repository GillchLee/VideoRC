"""Multi-turn driver (scripts/multiturn/run_multiturn.py): the per-turn cache stacks, references and placement. CPU only."""
import importlib.util
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(monkeypatch, tmp_path, roots=""):
    monkeypatch.setenv("VRC_OUTPUTS", str(tmp_path / "out")); monkeypatch.setenv("VRC_CACHES", str(tmp_path / "caches"))
    monkeypatch.setenv("VRC_CACHE_ROOTS", roots)
    spec = importlib.util.spec_from_file_location("mt", os.path.join(ROOT, "scripts", "multiturn", "run_multiturn.py"))
    mt = importlib.util.module_from_spec(spec); spec.loader.exec_module(mt)
    return mt


def _arg(argv, flag):
    return argv[argv.index(flag) + 1]


def test_config_turns_are_cumulative():
    cfg = json.load(open(os.path.join(ROOT, "configs", "scenes_multiturn.json")))
    assert len(cfg["scenes"]) == 15
    for sc, m in cfg["scenes"].items():
        prev = m["prompt"]
        assert len(m["turns"]) == 4, sc
        for t in m["turns"]:
            assert t["object"] in prev.lower(), (sc, t["object"])          # the replaced object is in the previous prompt
            assert t["target"] in t["prompt"].lower() and t["prompt"] != prev
            prev = t["prompt"]


def test_stacks_references_and_records(monkeypatch, tmp_path):
    mt = _load(monkeypatch, tmp_path)
    cfg = json.load(open(os.path.join(ROOT, "configs", "scenes_multiturn.json")))
    sc = "m1_wizard"
    steps = {n: spec for n, _, _, spec in mt.scene_plan(sc, cfg["scenes"][sc], cfg["profile"])}
    build = steps["build"]
    assert _arg(build, "--skip_pass_a") == "1" and _arg(build, "--tag") == f"{sc}_t0"
    src = os.path.join(mt.CACHES, f"{sc}_t0", "__all__.qpt")
    rec = lambda t: os.path.join(mt.CACHES, f"{sc}_t{t}rec", "__active__.qpt")
    for t in range(1, 5):
        argv, mask = steps[f"t{t}/chain"]
        assert _arg(argv, "--caches").split(",") == [rec(k) for k in range(t - 1, 0, -1)] + [src]    # newest first, source last
        assert _arg(argv, "--ref_tag") == (f"{sc}_t0" if t == 1 else f"{sc}_t{t - 1}")
        assert _arg(argv, "--ref_file") == ("passA" if t == 1 else "reuse")
        assert _arg(argv, "--prompt") == cfg["scenes"][sc]["turns"][t - 1]["prompt"]
        assert ("--record_out" in argv) == (t < 4)                                    # the last turn records nothing
        if t < 4:
            assert _arg(argv, "--record_scope") == "active" and _arg(argv, "--record_resident") == "@RESIDENT@"
        if t >= 2:
            anc, _ = steps[f"t{t}/anchor"]
            assert _arg(anc, "--caches") == src and _arg(anc, "--exclude_near").startswith(os.path.join(mt.CACHES, "masks", f"{sc}_u{t}.pt"))
        else:
            assert "t1/anchor" not in steps                                            # turn-1 anchor == chain


def test_best_fit_placement(monkeypatch, tmp_path):
    a, b = tmp_path / "diskA", tmp_path / "diskB"; a.mkdir(); b.mkdir()
    mt = _load(monkeypatch, tmp_path, f"{a},{b}")
    os.makedirs(mt.CACHES)
    free = {str(a): 40e9, str(b): 30e9}
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": free[p]})())
    assert mt.place("x_t1rec", 25) == str(b)                       # best fit: B is left with 5 GB, A would keep 15 GB
    assert os.path.islink(os.path.join(mt.CACHES, "x_t1rec"))
    try:
        mt.place("x_t2rec", 39)                                     # fits nowhere with the 3 GB margin
        assert False
    except RuntimeError:
        pass
