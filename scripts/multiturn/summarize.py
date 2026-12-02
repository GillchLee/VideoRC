"""Summary tables over the <scene>_metrics.json files that exist (run-copy root, VRC_OUTPUTS = multi_outputs).
usage: python scripts/multiturn/summarize.py [--per_scene]"""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get("VRC_OUTPUTS") or os.path.join(ROOT, "multi_outputs")
ms = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*_metrics.json")))]


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else None


def f(x, d=2, sign=False):
    return "—" if x is None else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


print(f"scenes: {len(ms)} ({', '.join(m['scene'] for m in ms)})\n")
print("## per turn (mean over scenes)\n")
print("| turn | variant | n | edit CLIP before → after (Δ) | keep PSNR vs prev turn | drift PSNR vs source | earlier edits PSNR | earlier edits CLIP | reuse s | speedup vs full |")
print("|---|---|---|---|---|---|---|---|---|---|")
for t in range(1, 5):
    for var in ("chain", "anchor", "full"):
        rows = [r for m in ms for r in m["turns"] if r["t"] == t]
        if var == "anchor" and t == 1:
            continue
        if var == "full":
            d = [r["full"] for r in rows]
            print(f"| t{t} | full | {len(d)} | — | — | {f(mean([x['drift_src_psnr'] for x in d]), 1)} | — | — | {f(mean([x['gen_s'] for x in d]), 0)} | 1.00× |")
            continue
        d = [(r, r.get(var)) for r in rows if r.get(var)]
        b, a = mean([x["edit_clip_before"] for _, x in d]), mean([x["edit_clip_after"] for _, x in d])
        pp = mean([mean([p["psnr_vs_turn_k"] for p in x["prior"].values()]) for _, x in d if x["prior"]])
        pc = mean([mean([p["clip_target_k"] for p in x["prior"].values()]) for _, x in d if x["prior"]])
        sp = mean([r["full"]["gen_s"] / x["reuse_s"] for r, x in d if x["reuse_s"]])
        print(f"| t{t} | {var} | {len(d)} | {f(b)} → {f(a)} ({f(a - b if a and b else None, 2, True)}) | {f(mean([x['keep_turn_psnr'] for _, x in d]), 1)} | "
              f"{f(mean([x['drift_src_psnr'] for _, x in d]), 1)} | {f(pp, 1)} | {f(pc)} | {f(mean([x['reuse_s'] for _, x in d]), 0)} | {f(sp)}× |")
print("\n## 4 turns total per scene (generation seconds; chain vs anchor vs full)\n")
print("| scene | axis | chain s | anchor s | full s | chain vs full | record GB (t1-3) |")
print("|---|---|---|---|---|---|---|")
for m in ms:
    ch = sum(r["chain"]["reuse_s"] for r in m["turns"])
    an = m["turns"][0]["chain"]["reuse_s"] + sum(r["anchor"]["reuse_s"] for r in m["turns"][1:] if r.get("anchor"))
    fu = sum(r["full"]["gen_s"] for r in m["turns"])
    rg = sum((r["chain"].get("record") or {}).get("qsize_gb") or 0 for r in m["turns"])
    print(f"| {m['scene']} | {m['axis'][0]} | {ch:.0f} | {an:.0f} | {fu:.0f} | {100 * (1 - ch / fu):.0f}% faster | {rg:.1f} |")
if "--per_scene" in sys.argv:
    print("\n## per scene x turn (chain)\n")
    print("| scene | t | edit | CLIP before → after | keep PSNR | drift PSNR | earlier PSNR | reuse s |")
    print("|---|---|---|---|---|---|---|---|")
    for m in ms:
        for r in m["turns"]:
            c = r["chain"]
            pp = mean([p["psnr_vs_turn_k"] for p in c["prior"].values()]) if c["prior"] else None
            print(f"| {m['scene']} | {r['t']} | {r['object']} → {r['target']} | {f(c['edit_clip_before'])} → {f(c['edit_clip_after'])} | "
                  f"{f(c['keep_turn_psnr'], 1)} | {f(c['drift_src_psnr'], 1)} | {f(pp, 1)} | {f(c['reuse_s'], 0)} |")
