"""Markdown table of the multi-turn edit benchmark (outputs/<tag>/reuse_report.json)."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tags = sys.argv[1:] or ["mt_bo_otsu_d1s", "mt_q_d1s", "mt_qf_d1s", "mt_cat_s1", "mt_cat_s2", "mt_car_bus_d1s", "mt_woman_man", "mt_horse_cow", "mt_ramen_fruit", "mt_t3_marble", "mt_t3_marble_q", "mt_t3_qf"]
print("| tag | prompt (turn k+1) | seed | frozen % | frozen-region PSNR | CLIP reuse / full | flicker reuse / full / ref | time reuse / full (s) | speedup | cache |")
print("|---|---|---|---|---|---|---|---|---|---|")
for t in tags:
    p = os.path.join(ROOT, "outputs", t, "reuse_report.json")
    if not os.path.exists(p):
        print(f"| {t} | (missing) |"); continue
    r = json.load(open(p))
    full = r.get("full", {}).get("gen_time_s"); ft = f"{full:.1f}" if full else "–"
    clipf = r.get("clip", {}).get("full"); clipr = r.get("clip", {}).get("reuse")
    fl = r["flicker"]; q = r.get("quant_info") or {}
    cache = (f"{q.get('gb', 0):.1f} GB q-file" if q.get("file") else (f"q {r.get('quant')}" if r.get("quant") not in (None, "none") else f"{r['reuse'].get('cache_kind')}"))
    sp = f"{full / r['reuse']['gen_time_s']:.2f}×" if full else "–"
    print(f"| {t} | {r['prompt'][:48]} | {r['cfg']['seed']} | {r['frozen_pct']:.1f} | {r['reuse_vs_ref']['psnr_in_region']:.1f} | {clipr[0] if clipr else float('nan'):.2f} / {clipf[0] if clipf else float('nan'):.2f} | {fl['reuse']:.2f} / {fl['full'] if fl['full'] else float('nan'):.2f} / {fl['ref']:.2f} | {r['reuse']['gen_time_s']:.1f} / {ft} | {sp} | {cache} |")
