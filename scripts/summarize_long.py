"""Summarize reuse runs as a markdown table with a pass/fail verdict.
Criteria: preserved-region PSNR >= 40 dB, CLIP gap to the from-scratch edit >= -2, flicker <= 1.3x the source video.
usage: .venv/bin/python scripts/summarize_long.py <scene> [scene ...]   (variants gd3 / kb2e / mag; missing runs are listed)"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scenes = sys.argv[1:]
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
