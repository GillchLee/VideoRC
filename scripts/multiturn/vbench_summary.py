"""VBench (v1) means for the multi-turn stage: source, and chain / anchor / full per turn and over turns 2-4.
usage (run-copy root): python scripts/multiturn/vbench_summary.py [--stage_dir multi_outputs/vbench]"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from vrc import vbench_io as vio  # noqa: E402
st = sys.argv[sys.argv.index("--stage_dir") + 1] if "--stage_dir" in sys.argv else os.path.join(ROOT, "multi_outputs", "vbench")
sc = vio.load_scores(os.path.join(st, "vbench"))
dims = [d for d in vio.VBENCH_DIMS if d in sc]
scenes = sorted({k.split("__")[0] for d in dims for k in sc[d]})
short = {"subject_consistency": "subject", "background_consistency": "background", "temporal_flickering": "flicker",
         "motion_smoothness": "smooth", "dynamic_degree": "dynamic", "aesthetic_quality": "aesthetic", "imaging_quality": "imaging"}
def mean(d, keys):
    v = [sc[d][k] for k in keys if isinstance(sc[d].get(k), float)]
    return (sum(v) / len(v), len(v)) if v else (None, 0)
cols = [("source", lambda s: [f"{s}__passA"])] + [(f"t{t} {v}", (lambda t, v: lambda s: [f"{s}__t{t}{v}__reuse"])(t, v))
        for t in range(1, 5) for v in ("chain", "anchor", "full") if not (t == 1 and v == "anchor")]
cols += [(f"t2-4 {v}", (lambda v: lambda s: [f"{s}__t{t}{v}__reuse" for t in (2, 3, 4)])(v)) for v in ("chain", "anchor", "full")]
print(f"scenes: {len(scenes)}\n")
print("| column | " + " | ".join(short[d] for d in dims) + " |"); print("|---|" + "---|" * len(dims))
for name, keyf in cols:
    vals = []
    for d in dims:
        m, n = mean(d, [k for s in scenes for k in keyf(s)])
        vals.append("—" if m is None else (f"{m:.2f}" if d == "imaging_quality" else f"{m:.4f}"))
    print(f"| {name} | " + " | ".join(vals) + " |")
