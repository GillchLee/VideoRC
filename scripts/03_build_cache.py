"""T2+T3: two-pass region cache construction (RegionCache pipeline ported to Wan).
pass A: generate with cross-attn capture -> noun-chunk regions (+ PNG overlays)
pass B: regenerate (same seed) recording attn1 hidden of region tokens for all steps x blocks -> caches/<tag>/<chunk>.pt
"""
import os
import time
from _common import base_parser, setup, ROOT, CACHES

p = base_parser("build region caches")
p.add_argument("--xattn_blocks", default="10,15,20")
p.add_argument("--xattn_steps", default="third,last", help="comma list of ints or 'third'/'mid'/'last'")
p.add_argument("--region_block", type=int, default=15)
p.add_argument("--region_step", default="last")
p.add_argument("--score_ratio", type=float, default=0.2)
p.add_argument("--min_patches", type=int, default=64)
p.add_argument("--chunks", default=None, help="override noun chunks, '|' separated")
p.add_argument("--background", type=int, default=1, help="also save the complement of all chunk regions")
p.add_argument("--skip_pass_b", type=int, default=0)
p.add_argument("--skip_pass_a", type=int, default=0, help="1: no pass A (no cross-attn regions / PNGs / passA_xattn.pt); record every token in one generation and save its video as passA. Needs --background 1 and --save_quant (with background the union is every token anyway)")
p.add_argument("--record_uncond", type=int, default=0, help="also record the uncond branch (per-branch cache, 2x storage)")
p.add_argument("--save_quant", default=None, help="<cond_mode>,<uncond_mode>: also save the union quantized as caches/<tag>/__all__.qpt (built on the GPU)")
p.add_argument("--online_quant", type=int, default=0, help="1: quantize on the GPU during pass B (needs --save_quant; no fp16 cache is written)")
p.add_argument("--save_fp16", type=int, default=1, help="0 = skip the per-region fp16 .pt files (quantized only)")
p.add_argument("--cache_point", default="attn1", help="attn1 (RegionCache point) | block_out (block output; frozen rows skip attn2+FFN at reuse)")
args = p.parse_args()
if args.skip_pass_a:
    assert args.background and args.save_quant and not args.save_fp16 and not args.skip_pass_b, \
        "--skip_pass_a needs --background 1, --save_quant, --save_fp16 0 and no --skip_pass_b"
cfg, out_dir = setup(args)

import torch  # noqa: E402
import numpy as np  # noqa: E402
from vrc.model import load_pipe, encode_prompts, generate_latents, decode_latents, vram_peak_gb  # noqa: E402
from vrc.video_io import save_video, save_json  # noqa: E402
from vrc.metrics import psnr  # noqa: E402
from vrc import hooks, region  # noqa: E402
from vrc.cache_io import save_region_cache, file_backed_buffer, BufferFlusher  # noqa: E402


def parse_steps(s, T):
    out = set()
    for tok in s.split(","):
        tok = tok.strip()
        out.add({"third": T // 3, "mid": T // 2, "last": T - 1}.get(tok, None) if not tok.isdigit() else int(tok))
    out.discard(None)
    return out


T = cfg.steps
xblocks = {int(x) for x in args.xattn_blocks.split(",")}
xsteps = parse_steps(args.xattn_steps, T)
rstep = sorted(parse_steps(args.region_step, T))[0]
assert args.region_block in xblocks and rstep in xsteps, "region source must be among captured (block, step)"

pipe = load_pipe(cfg)
pe, ne = encode_prompts(pipe, args.prompt, cfg.negative)
state = hooks.RCState(); state.do_cfg = cfg.guidance > 1.0
hooks.install(pipe, state)

grid = cfg.grid
N = cfg.num_tokens
latA = frA = None

# ---------------- pass A: cross-attn capture ----------------
if args.skip_pass_a:
    regions = {"__all__": torch.arange(N)}
    print("[passA] skipped: one generation records every token")
else:
    state.mode = "off"; state.reset_counters()
    state.xattn_blocks, state.xattn_steps = xblocks, xsteps
    latA, dtA = generate_latents(pipe, cfg, pe, ne)
    frA = decode_latents(pipe, latA)
    save_video(frA, os.path.join(out_dir, "passA.mp4"))
    print(f"[passA] {dtA:.1f}s, captured {len(state.xattn_sink)} cross-attn maps")

    chunks = args.chunks.split("|") if args.chunks else None
    mapping, n_valid = region.chunk_token_indices(pipe.tokenizer, args.prompt, chunks)
    print("[chunks]", mapping, "valid_text_tokens", n_valid)
    region_info = {}
    regions = {}
    for ch, toks in mapping.items():
        region_info[ch] = {"tokens": toks, "sizes": {}}
        for (s, b), probs in sorted(state.xattn_sink.items()):
            sc = region.patch_scores(probs, toks)
            idx = region.select_region(sc, args.score_ratio, args.min_patches)
            region_info[ch]["sizes"][f"step{s}_block{b}"] = [int(idx.numel()), round(100 * idx.numel() / N, 2)]
            m3 = region.indices_to_mask3d(idx, grid)
            pm = region.mask3d_to_pixel(m3, cfg.num_frames, cfg.height, cfg.width)
            safe = ch.replace(" ", "_")
            region.overlay_strip(frA, pm, os.path.join(out_dir, f"mask_{safe}_s{s}_b{b}.png"))
            if (s, b) == (rstep, args.region_block):
                regions[ch] = idx
                # per-latent-frame coverage (how consistent the region is across time)
                region_info[ch]["frame_coverage_pct"] = [round(100 * float(m3[f].float().mean()), 1) for f in range(grid[0])]
    print("[regions]", {k: v["sizes"] for k, v in region_info.items()})

    if args.background:
        used = torch.zeros(N, dtype=torch.bool)
        for idx in regions.values():
            used[idx] = True
        regions["__background__"] = (~used).nonzero(as_tuple=False).squeeze(1)
        region_info["__background__"] = {"size": int(regions["__background__"].numel())}

    torch.save({"xattn": state.xattn_sink, "mapping": mapping, "regions": regions, "cfg": cfg.to_dict(),
                "prompt": args.prompt}, os.path.join(out_dir, "passA_xattn.pt"))
    save_json({"prompt": args.prompt, "cfg": cfg.to_dict(), "mapping": mapping, "region_info": region_info,
               "region_source": {"block": args.region_block, "step": rstep}}, os.path.join(out_dir, "regions.json"))
    state.xattn_sink = {}; state.xattn_blocks = set(); state.xattn_steps = set()
if args.skip_pass_b:
    raise SystemExit(0)

# ---------------- pass B: record region hidden ----------------
union = torch.unique(torch.cat(list(regions.values())))
L = len(pipe.transformer.blocks)
C = pipe.transformer.config.num_attention_heads * pipe.transformer.config.attention_head_dim
cache_dir = os.path.join(CACHES, args.tag)
buf_path = os.path.join(cache_dir, "_union_buffer.bin")
state.mode = "record"; state.reset_counters(); state.cache_point = args.cache_point
state.record_indices = union.to("cuda")
full = full_u = None; onq = None
if args.online_quant:
    assert args.save_quant, "--online_quant needs --save_quant <cond>,<uncond>"
    from vrc.quant import OnlineQuantizer
    args.save_fp16 = 0
    cm, um = args.save_quant.split(",")
    onq = OnlineQuantizer(L, int(union.numel()), C, T, cm, um, spill_dir=os.path.join(cache_dir, "__all__.qpt.steps"), uncond=bool(args.record_uncond))
    state.record_online = onq
    if args.record_uncond:
        state.record_branches = {"cond", "uncond"}
else:
    full = file_backed_buffer(buf_path, (T, L, int(union.numel()), C))   # [T, L, K_union, C] bf16 on disk/page cache
    os.unlink(buf_path)   # mapping stays alive; file is reclaimed automatically even if we crash
    state.record_buffer = full
    if args.record_uncond:
        state.record_branches = {"cond", "uncond"}
        full_u = file_backed_buffer(buf_path + ".uncond", (T, L, int(union.numel()), C))
        os.unlink(buf_path + ".uncond")
        state.record_buffer_uncond = full_u
    state.on_step = BufferFlusher([full, full_u])   # write back + drop each step's record pages (bounded dirty memory)
state.record_blocks = None; state.record_steps = None
torch.cuda.reset_peak_memory_stats()
latB, dtB = generate_latents(pipe, cfg, pe, ne)
state.check_calls(T, state.do_cfg, cfg.cfg_step_set())
if state.on_step is not None:
    state.on_step.finish(); state.on_step = None
frB = decode_latents(pipe, latB)
if args.skip_pass_a:
    save_video(frB, os.path.join(out_dir, "passA.mp4"))      # the source video (and passA.npz) come from this one pass
same = dict(**({} if args.skip_pass_a else dict(psnr_A_vs_B=psnr(frA, frB), lat_max_abs=float((latA.float() - latB.float()).abs().max()))),
            skip_pass_a=bool(args.skip_pass_a), gen_time_s=dtB, peak_vram_gb=vram_peak_gb(), union_tokens=int(union.numel()), sink_entries=len(state.sink))
print("[passB]", same)

pos = {int(t): i for i, t in enumerate(union.tolist())}
sizes = {}
meta = dict(cfg=cfg.to_dict(), region_source={"block": args.region_block, "step": rstep},
            score_ratio=args.score_ratio, min_patches=args.min_patches, model=cfg.model,
            cache_point=args.cache_point, branch=("cond+uncond" if args.record_uncond else "cond"))
if args.save_quant:
    from vrc.quant import build_quant_pair, save_qcache
    t_q = time.time()
    cm, um = args.save_quant.split(",")
    qpath = os.path.join(cache_dir, "__all__.qpt")
    if onq is not None:
        qc, qcu = onq.finish(); state.record_online = None
        same["online_quant_s"] = onq.quant_s
    else:
        qc, qcu = build_quant_pair(full, full_u, cm, um, device="cuda", spill_dir=qpath + ".steps")
    sizes["__all__.qpt"] = save_qcache(qpath, args.prompt, "__all__", qc, qcu, union, meta) / 1e9
    print(f"[quant] saved {qpath}: {sizes['__all__.qpt']:.2f} GB in {time.time() - t_q:.0f} s ({args.save_quant}; online={onq is not None}, in-loop quant {same.get('online_quant_s', 0):.0f} s)")
    del qc, qcu
for ch, idx in (regions.items() if args.save_fp16 else []):
    sel = torch.tensor([pos[int(t)] for t in idx.tolist()])
    hs = full[:, :, sel, :].contiguous()
    path = os.path.join(cache_dir, ch.replace(" ", "_").replace("/", "_") + ".pt")
    sizes[ch] = save_region_cache(path, args.prompt, ch, hs, idx, meta) / 1e9
    del hs
    if full_u is not None:
        hs_u = full_u[:, :, sel, :].contiguous()
        torch.save({"hidden_state_uncond": hs_u.reshape(T * L, -1, C).contiguous()}, path + ".uncond")
        sizes[ch] += os.path.getsize(path + ".uncond") / 1e9
        del hs_u
        hs = None
    print(f"[cache] {ch}: K={int(idx.numel())} -> {path} ({sizes[ch]:.2f} GB, uncond={full_u is not None})")
del full; state.record_buffer = None
if full_u is not None:
    del full_u; state.record_buffer_uncond = None
save_json(dict(same, cache_gb=sizes), os.path.join(out_dir, "build_cache.json"))
hooks.uninstall(pipe)
print("[done]")
