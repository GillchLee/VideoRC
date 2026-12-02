"""Summarize reuse runs as a markdown table with a pass/fail verdict.
Criteria: preserved-region PSNR >= 40 dB, CLIP gap to the from-scratch edit >= -2, flicker <= 1.3x the source video.
usage: .venv/bin/python scripts/summarize_long.py <scene> [scene ...]   (variants gd3 / kb2e / mag; missing runs are listed)
       ... [--vbench <stage dir of scripts/21_vbench.py>]   also print the VBench scores next to PSNR / CLIP"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scenes = sys.argv[1:]
vbench_stage = None
if "--vbench" in scenes:                 # optional; without it the output is unchanged
    i = scenes.index("--vbench"); vbench_stage = scenes[i + 1]; del scenes[i:i + 2]
if not scenes:
    sys.exit(__doc__)
VAR = [("gd3", "base"), ("kb2e", "+key_bias β2 @0–5"), ("mag", "+MagCache 0.06")]
print("| scene | variant | frozen % | reuse s | scratch s | speedup | attn1 s | preserved PSNR dB | edited PSNR dB | flicker reuse/scratch/source | CLIP reuse / scratch | gap | VRAM GB | verdict |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for sc in scenes:
    full = None
    var = VAR if ":" not in sc else [(sc.split(":")[1], sc.split(":")[1])]; sc = sc.split(":")[0]   # "beach121:otsu" = one explicit variant
    for v, name in var:
        p = os.path.join(ROOT, "outputs", f"mt_{sc}_{v}", "reuse_report.json")
        if not os.path.exists(p):
            print(f"| {sc} | {name} | — | — | — | — | — | — | — | — | — | — | — | not run |"); continue
        r = json.load(open(p))
        if r.get("full"): full = r
        fg = (full or {}).get("full", {}).get("gen_time_s"); fclip = ((full or {}).get("clip") or {}).get("full")
        ru = r["reuse"]; vr = r.get("reuse_vs_ref", {}); fl = r.get("flicker", {}); cl = r.get("clip", {})
        cr = cl.get("reuse", [None])[0]; cf = fclip[0] if fclip else None
        gap = (cr - cf) if (cr is not None and cf is not None) else None
        sp = fg / ru["gen_time_s"] if fg else None
        fr = fl.get("reuse"); ff = (full or {}).get("flicker", {}).get("full") if full else None; fref = fl.get("ref")
        ok = []
        ok.append(("PSNR>=40", vr.get("psnr_in_region", 0) >= 40))
        ok.append(("gap>=-2", gap is None or gap >= -2.0))
        ok.append(("flicker<=1.3x", fref is None or fr is None or fr <= 1.3 * fref))
        verdict = "**pass**" if all(o[1] for o in ok) else "fail: " + ", ".join(n for n, b in ok if not b)
        f = lambda x, d=1: "—" if x is None else f"{x:.{d}f}"
        print(f"| {sc} | {name} | {r['frozen_pct']:.1f} | {ru['gen_time_s']:.0f} | {f(fg, 0)} | {f(sp, 2)}× | {ru['attn1_ms']/1000:.0f} | {vr.get('psnr_in_region', float('nan')):.1f} | {vr.get('psnr_out_region', float('nan')):.1f} | {f(fr, 2)} / {f(ff, 2)} / {f(fref, 2)} | {f(cr, 2)} / {f(cf, 2)} | {f(gap, 2)} | {ru['peak_vram_gb']:.1f} | {verdict} |")

if vbench_stage:
    sys.path.insert(0, ROOT)
    from vrc import vbench_io as vio
    man = vio.load_manifest(vbench_stage)
    want = {sc.split(":")[0] for sc in scenes}
    man = dict(man, entries=[e for e in man["entries"] if e["scene"] in want],
               missing=[e for e in man.get("missing", []) if e["scene"] in want])
    for suite, dims in (("vbench", vio.VBENCH_DIMS), ("vbench2", vio.VBENCH2_CUSTOM)):
        d = os.path.join(vbench_stage, suite)
        if not os.path.isdir(d):
            continue
        sc_ = vio.load_scores(d)
        dims = [x for x in dims if x in sc_]
        if dims:
            print(f"\n{suite}: reuse / full (passA)\n")
            print(vio.combined_markdown(vio.table(man, sc_, dims), dims, os.path.join(ROOT, "outputs")))
