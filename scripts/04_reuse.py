"""Reuse turn: generate an edited video while reusing region caches of a previous turn, and compare to references.

Frozen tokens (the union of the given caches, minus --exclude_near) take their hidden states from the cache; only the
remaining active tokens are recomputed. Writes outputs/<tag>/{reuse.mp4, reuse_mask.png, reuse_report.json}
(+ full.mp4 with --time_full 1) and optionally records this turn's own cache for the next turn (--record_out).
"""
import os

from _common import ROOT, CACHES, OUTPUTS, base_parser, setup


def build_parser():
    p = base_parser("reuse region caches")
    p.add_argument("--caches", required=True, help="comma list of cache .pt paths")
    p.add_argument("--ref_tag", default=None, help="outputs/<tag>/baseline.npz of a full generation for the SAME prompt/seed")
    p.add_argument("--apply_to_uncond", type=int, default=1)
    p.add_argument("--reuse_steps", default="all", help="'all' or 'a-b' (inclusive) step range")
    p.add_argument("--reuse_blocks", default="all")
    p.add_argument("--time_full", type=int, default=1, help="also time a full run (hooks on, mode off) for attn1 ms")
    p.add_argument("--clip", type=int, default=0)
    p.add_argument("--exclude_near", default=None, help="<cache.pt>:<dilate> drop frozen tokens within <dilate> patches (3D, incl. time) of that cache's region")
    p.add_argument("--quant", default="none", help="none|int8_token|int8_channel|int6_g64|int4_g64|tdelta:<mode> (storage quantization of the cond cache; tdelta = chained step deltas)")
    p.add_argument("--quant_uncond", default="same", help="same | delta:<mode>  (uncond cache quantized directly like --quant, or as a delta from cond)")
    p.add_argument("--cache_resident", default="auto", help="auto|gpu|ram|mmap  (mmap = stream per step from the file; single cache, no exclude)")
    p.add_argument("--use_uncond_cache", type=int, default=1, help="use the per-branch uncond cache if the file has one")
    p.add_argument("--lpips", type=int, default=0)
    p.add_argument("--ref_file", default="baseline", help="outputs/<ref_tag>/<ref_file>.npz (e.g. 'reuse' = previous turn's output)")
    p.add_argument("--record_out", default=None, help="caches/<tag>: also record this turn's block outputs (both branches if the input cache has uncond) -> cache for the next turn")
    p.add_argument("--record_resident", default="file", help="file: file-backed buffer flushed per step (disk-write bound during generation) | ram: pinned RAM, written to disk after generation")
    x = p.add_argument_group("experimental", "research knobs studied during development; all off by default")
    x.add_argument("--frozen_pool", type=int, default=0, help="p>1: active queries attend to frozen K/V average-pooled p x p spatially (coarse frozen context)")
    x.add_argument("--frozen_pool_pre", type=int, default=0, help="1: pool frozen keys before rotary embedding (RoPE-consistent); 0: pool rotated keys")
    x.add_argument("--attn_diag", default=None, help="'a-b' steps: record attention-mass locality of active queries (cond branch, all blocks) to outputs/<tag>/attn_locality.json")
    x.add_argument("--key_scale", type=float, default=None, help="multiply frozen-token keys by this for active queries (pull-back damping, e.g. 0.7)")
    x.add_argument("--key_scale_steps", default=None, help="'a-b': apply --key_scale only in these steps (default all)")
    p.add_argument("--key_bias", type=float, default=None, help="subtract this from the attention logits of frozen keys for active queries (frozen mass x e^-beta; pull-back damping that keeps the distribution shape)")
    p.add_argument("--key_bias_steps", default=None, help="'a-b': apply --key_bias only in these steps (default all)")
    x.add_argument("--decouple_steps", default=None, help="'a-b': during these steps active queries attend only to active keys in attn1 (early-step decoupling against pull-back)")
    x.add_argument("--negative_extra", default="", help="text appended to the negative prompt (pull-back suppression, e.g. 'a cat, whiskers')")
    p.add_argument("--record_quant", default=None, help="<cond_mode>,<uncond_mode> e.g. tdelta:int6_g64,delta:int6_g64 -> also save the recorded cache quantized (.qpt, built on the GPU)")
    p.add_argument("--record_fp16", type=int, default=1, help="save the recorded cache as fp16 .pt (0 = quantized only)")
    p.add_argument("--quant_gpu_gb", type=float, default=16.0, help="keep a .qpt cache on the GPU when its size is <= this many GB (else mmap + read-ahead)")
    x.add_argument("--fused_dequant", type=int, default=0, help="torch.compile the int6 dequantization (fused kernel)")
    p.add_argument("--async_dequant", type=int, default=0, help="quant caches: dequantize step t+1 on a side stream while step t computes")
    x.add_argument("--interp_steps", default=None, help="odd | a-b: serve these steps' cache as the mean of steps t-1 and t+1 (tests step-subsampled storage)")
    p.add_argument("--magcache", type=float, default=0.0, help="compose with MagCache step skipping during the reuse turn (threshold, e.g. 0.12; 0 = off; Wan2.1-1.3B ratios)")
    p.add_argument("--magcache_K", type=int, default=4, help="MagCache max consecutive skipped steps")
    p.add_argument("--record_scope", default="all", help="all: every token (self-contained cache, frozen rows = copy) | active: only the recomputed rows (incremental overlay; next turn lists it FIRST in --caches, before the previous caches)")
    return p


def main():
    args = build_parser().parse_args()
    cfg, out_dir = setup(args)          # selects the GPU; torch must not be imported before this

    import torch
    from vrc import hooks
    from vrc.cache_merge import load_and_merge
    from vrc.model import decode_latents, encode_prompts, generate_latents, load_pipe, vram_peak_gb
    from vrc.reuse import TurnRecorder, attach_cache, configure_state, enable_magcache, evaluate, run_full, warm_up_fused_dequant
    from vrc.video_io import save_json, save_video
    import time

    pipe = load_pipe(cfg)
    L = len(pipe.transformer.blocks)
    C = pipe.transformer.config.num_attention_heads * pipe.transformer.config.attention_head_dim
    N = cfg.num_tokens

    # ---- caches -> one merged cache (rows in ascending token order) ----
    merged = load_and_merge(args.caches, cfg, L, C, exclude_near=args.exclude_near, quant=args.quant, resident=args.cache_resident,
                            use_uncond=args.use_uncond_cache, merged_dir=os.path.join(CACHES, "_merged"), tag=args.tag)
    ridx, K, has_uncond = merged.indices, merged.K, merged.has_uncond

    negative = (cfg.negative + ", " + args.negative_extra) if args.negative_extra else cfg.negative
    pe, ne = encode_prompts(pipe, args.prompt, negative)
    state = hooks.RCState(); state.do_cfg = cfg.guidance > 1.0
    state.cache_point = merged.cache_point
    print(f"[reuse] cache_point = {state.cache_point}")
    hooks.install(pipe, state)
    report = dict(prompt=args.prompt, caches=merged.names, frozen_pct=100 * K / N, cfg=cfg.to_dict(), uncond_cache=has_uncond,
                  cache_point=state.cache_point, apply_to_uncond=args.apply_to_uncond, reuse_steps=args.reuse_steps, reuse_blocks=args.reuse_blocks)

    # ---- scratch reference (no reuse) ----
    frames_full = None
    if args.time_full:
        frames_full, report["full"] = run_full(pipe, cfg, state, pe, ne, out_dir)
        print("[full]", report["full"])

    # ---- reuse turn ----
    configure_state(state, cfg, args)
    if args.fused_dequant:
        warm_up_fused_dequant()
    quant_info = attach_cache(state, merged, cfg, quant=args.quant, quant_uncond=args.quant_uncond,
                              quant_gpu_gb=args.quant_gpu_gb, resident=args.cache_resident)
    recorder = None
    if args.record_out:
        recorder = TurnRecorder(state, os.path.join(CACHES, args.record_out), (cfg.steps, L, C), N,
                                scope=args.record_scope, resident=args.record_resident, uncond=has_uncond)
    if args.magcache > 0:
        enable_magcache(pipe, cfg, args.magcache, args.magcache_K)
    torch.cuda.reset_peak_memory_stats()
    latents, gen_s = generate_latents(pipe, cfg, pe, ne)
    if args.magcache > 0:
        pipe.transformer.disable_cache()
    state.check_calls(cfg.steps, state.do_cfg, cfg.cfg_step_set())

    # Save this turn's record BEFORE decoding: a large pinned record buffer left in RAM during the VAE decode slowed the
    # decode to tens of minutes on a loaded host (2026-11-29). The timed generation (gen_s) is already done here.
    if recorder is not None:
        recorder.stop()
        tokens = int(recorder.indices.numel())
        check = {}
        if args.quant == "none" and not merged.any_quant and args.record_scope == "all":
            check = recorder.frozen_copy_check(merged.cache, merged.cache_uncond, ridx, (0, cfg.steps - 1))
        meta = dict(cfg=cfg.to_dict(), model=cfg.model, cache_point=state.cache_point, branch=("cond+uncond" if has_uncond else "cond"),
                    source="04_reuse record_out", record_scope=args.record_scope, source_caches=merged.names, frozen_pct=100 * K / N,
                    exclude_near=args.exclude_near)
        report["record_out"] = dict(scope=args.record_scope, resident=args.record_resident, tokens=tokens, check=check)
        report["record_out"].update(recorder.save(args.prompt, meta, fp16=bool(args.record_fp16), quant=args.record_quant))
        print("[record]", report["record_out"])
    t_d = time.time(); frames = decode_latents(pipe, latents); dec_s = time.time() - t_d

    report["ridx"] = ridx.tolist()
    providers = [state.cache] + ([state.cache_uncond] if state.cache_uncond else [])
    report["reuse"] = dict(gen_time_s=gen_s, attn1_ms=state.collect_time(), peak_vram_gb=vram_peak_gb(), times_ms=dict(state.times_ms), decode_s=dec_s,
                           magcache=(dict(threshold=args.magcache, K=args.magcache_K) if args.magcache > 0 else None),
                           cache_kind=state.cache.kind, async_dequant=args.async_dequant, fused_dequant=args.fused_dequant,
                           async_hits=state.cache.stats.get("async_hits", 0), h2d_wait_ms=sum(p.stats["h2d_wait_ms"] for p in providers))
    report.update(ref=(f"{args.ref_tag}/{args.ref_file}" if args.ref_tag else None), negative_extra=args.negative_extra,
                  decouple_steps=args.decouple_steps, key_scale=args.key_scale, frozen_pool=args.frozen_pool, frozen_pool_pre=args.frozen_pool_pre,
                  key_scale_steps=args.key_scale_steps, key_bias=args.key_bias, key_bias_steps=args.key_bias_steps,
                  interp_steps=args.interp_steps, cfg_steps=cfg.cfg_steps, ext_from=cfg.ext_from,
                  quant=args.quant, quant_uncond=args.quant_uncond, quant_info=quant_info, exclude_near=args.exclude_near,
                  cache_resident=args.cache_resident)
    if state.attn_diag is not None:
        save_json({f"{k[0]}_{k[1]}": v for k, v in state.attn_diag["acc"].items()}, os.path.join(out_dir, "attn_locality.json"))
    save_video(frames, os.path.join(out_dir, "reuse.mp4"))
    print("[reuse]", report["reuse"])

    # ---- evaluation ----
    ref_path = os.path.join(OUTPUTS, args.ref_tag, args.ref_file + ".npz") if args.ref_tag else None
    report.update(evaluate(frames, frames_full, ridx, cfg, out_dir, prompt=args.prompt, ref_path=ref_path,
                           lpips=bool(args.lpips), clip=bool(args.clip)))
    save_json(report, os.path.join(out_dir, "reuse_report.json"))
    for k in ("reuse_vs_ref", "full_vs_ref", "reuse_vs_full", "flicker", "clip"):
        if k in report:
            print(f"[{k}]", report[k])
    hooks.uninstall(pipe)
    print("[done]", out_dir)


if __name__ == "__main__":
    main()
