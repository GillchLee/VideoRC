"""Stage the multi-turn videos for scripts/21_vbench.py (main env, run-copy root).
Keys: <scene>__passA (source), <scene>__t<t>chain__reuse, <scene>__t<t>anchor__reuse (t >= 2), <scene>__t<t>full__reuse.
Each turn's videos are scored against that turn's cumulative prompt.
usage: python scripts/multiturn/vbench_stage.py --stage_dir <dir>"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from vrc import vbench_io as vio  # noqa: E402

OUT = os.environ.get("VRC_OUTPUTS") or os.path.join(ROOT, "multi_outputs")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--stage_dir", required=True)
    a = p.parse_args()
    cfg = json.load(open(os.path.join(ROOT, "configs", "scenes_multiturn.json")))["scenes"]
    entries, missing = [], []
    for sc, meta in cfg.items():
        cand = [dict(key=f"{sc}__passA", scene=sc, variant=None, kind="passA", src=f"{OUT}/{sc}_t0/passA.mp4", prompt=meta["prompt"])]
        for t, turn in enumerate(meta["turns"], 1):
            for v, src in ((f"t{t}chain", f"{OUT}/{sc}_t{t}/reuse.mp4"), (f"t{t}full", f"{OUT}/{sc}_t{t}/full.mp4"),
                           *(((f"t{t}anchor", f"{OUT}/{sc}_t{t}_anc/reuse.mp4"),) if t >= 2 else ())):
                cand.append(dict(key=f"{sc}__{v}__reuse", scene=sc, variant=v, kind="reuse", src=src, prompt=turn["prompt"]))
        for e in cand:
            (entries if os.path.exists(e["src"]) else missing).append(e)
    man = vio.stage(entries, missing, a.stage_dir)
    print(f"staged {len(man['entries'])} videos, missing {len(missing)}")
    for m in missing:
        print("  missing", m["key"])


if __name__ == "__main__":
    main()
