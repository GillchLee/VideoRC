"""Building blocks of a reuse turn (scripts/04_reuse.py): hook-state configuration, cache placement, recording the
turn's own cache for the next turn, MagCache composition and evaluation against the reference videos."""
import os
import time

import numpy as np
import torch

from . import metrics, region
from .cache_io import BufferFlusher, file_backed_buffer, save_region_cache
from .model import decode_latents, generate_latents, vram_peak_gb
from .video_io import load_frames, save_video


def parse_range(s):
    """'all' -> None (no restriction); 'a-b' -> {a, ..., b} (inclusive)."""
    if s == "all":
        return None
    a, b = s.split("-")
    return set(range(int(a), int(b) + 1))


def _opt_range(s):
    return parse_range(s) if s else None


def interp_step_set(spec, num_steps):
    """'odd' | 'mod<k>' | 'a-b': steps whose cache slice is interpolated from the neighbouring stored steps."""
    if spec == "odd":
        return set(range(1, num_steps - 1, 2))
    if spec.startswith("mod"):
        return set(t for t in range(1, num_steps - 1) if t % int(spec[3:]) != 0)
    return parse_range(spec)


# ---------------------------------------------------------------------------------------------------------------
# full (scratch) reference run
# ---------------------------------------------------------------------------------------------------------------
def run_full(pipe, cfg, state, prompt_embeds, negative_embeds, out_dir):
    """Generate without reuse (hooks installed, mode off) for timing and as the scratch reference -> (frames, report)."""
    state.mode = "off"; state.time_attn = True; state.reset_counters()
    torch.cuda.reset_peak_memory_stats()
    lat, dt = generate_latents(pipe, cfg, prompt_embeds, negative_embeds)
    t_d = time.time(); frames = decode_latents(pipe, lat); dec_s = time.time() - t_d
    rep = dict(gen_time_s=dt, attn1_ms=state.collect_time(), peak_vram_gb=vram_peak_gb(), times_ms=dict(state.times_ms), decode_s=dec_s)
    save_video(frames, os.path.join(out_dir, "full.mp4"))
    return frames, rep


# ---------------------------------------------------------------------------------------------------------------
# hook state
# ---------------------------------------------------------------------------------------------------------------
def configure_state(state, cfg, args):
    """Put the hook state into reuse mode with the interventions selected on the command line (04_reuse options)."""
    state.mode = "reuse"; state.time_attn = True; state.reset_counters()
    state.apply_to_uncond = bool(args.apply_to_uncond)
    state.reuse_steps, state.reuse_blocks = parse_range(args.reuse_steps), parse_range(args.reuse_blocks)
    state.decouple_steps = _opt_range(args.decouple_steps)
    state.grid = tuple(cfg.grid)
    state.frozen_pool = args.frozen_pool if args.frozen_pool > 1 else None
    state.frozen_pool_pre = bool(args.frozen_pool_pre)
    state.attn_diag = (dict(steps=parse_range(args.attn_diag), grid=tuple(cfg.grid), nq=256, acc={}, frozen_mask=None)
                       if args.attn_diag else None)
    state.key_scale, state.key_scale_steps = args.key_scale, _opt_range(args.key_scale_steps)
    state.key_bias, state.key_bias_steps = args.key_bias, _opt_range(args.key_bias_steps)
    state.async_dequant = bool(args.async_dequant)
    state.cfg_steps = cfg.cfg_step_set()
    state.interp_steps = interp_step_set(args.interp_steps, cfg.steps) if args.interp_steps else None


def warm_up_fused_dequant():
    """Compile the fused int6 dequantization kernel outside the timed generation (dynamic shapes)."""
    from . import quant
    quant.FUSED_DQ = True
    t_c = time.time()
    q = torch.randint(-128, 127, (30, 256, 1536 * 3 // 4), dtype=torch.int8, device="cuda")
    s = torch.rand(30, 256, 1536 // 64, dtype=torch.float16, device="cuda")
    cs = torch.rand(30, 1, 1536, dtype=torch.float16, device="cuda")
    quant.dq_int6(q, s, cs, 64, torch.bfloat16); torch.cuda.synchronize()
    print(f"[reuse] fused dequant compiled in {time.time() - t_c:.1f} s")


# ---------------------------------------------------------------------------------------------------------------
# cache placement
# ---------------------------------------------------------------------------------------------------------------
def _mem_available_gb():
    return int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1e6


def attach_cache(state, merged, cfg, *, quant="none", quant_uncond="same", quant_gpu_gb=16.0, resident="auto"):
    """Hand the merged cache to the hooks (state.set_reuse). Returns quant_info for the report (None for fp16).

      .qpt sources     : GPU-resident if <= quant_gpu_gb, else mmap + read-ahead
      quant != 'none'  : quantize the fp16 cache now (load-time quantization), then as above with a 16 GB limit
      otherwise        : fp16 cache as is (gpu / pinned / mmap chosen by StepProvider from `resident`)
    """
    from .quant import DeltaQuantCache, QuantCache, TemporalDeltaCache
    cache, cache_u, N = merged.cache, merged.cache_uncond, cfg.num_tokens
    if merged.any_quant:
        gb = (cache.nbytes() + (cache_u.nbytes() if cache_u is not None else 0)) / 1e9
        # Above the limit the cache stays mmap'ed with a read-ahead thread. Pinning tens of GB on a shared box thrashes
        # (others hold ~60 GB shmem); the 118 GB mmap'ed 81f cache ran with 1.6 ms of H2D wait, so pinning buys nothing.
        dev = "cuda" if gb <= quant_gpu_gb else "cpu"
        print(f"[reuse] quantized cache {gb:.1f} GB -> {'GPU' if dev == 'cuda' else 'mmap'} (MemAvailable {_mem_available_gb():.0f} GB)")
        cache.to(dev, pin=False)
        if cache_u is not None:
            cache_u.to(dev, pin=False)
        state.set_reuse(cache, merged.indices, N, "cuda", cache_uncond=cache_u)
        return dict(mode=cache.mode, file=True, gb=gb, resident=("cuda" if dev == "cuda" else "mmap"), load_time_s=merged.load_time_s)
    if quant != "none":
        t_q = time.time()
        probe = (0, cfg.steps // 2, cfg.steps - 1)
        qc = TemporalDeltaCache(cache, quant.split(":", 1)[1]) if quant.startswith("tdelta:") else QuantCache(cache, quant)
        info = dict(mode=quant, bytes_ratio=cache.numel() * 2 / qc.nbytes(), recon=qc.recon_error(cache, probe), quant_time_s=time.time() - t_q)
        qcu = None
        if cache_u is not None:
            if quant_uncond.startswith("delta:"):
                qcu = DeltaQuantCache(qc, cache_u, cache, quant_uncond.split(":", 1)[1])
                info["uncond"] = dict(mode=qcu.mode, bytes_ratio=cache_u.numel() * 2 / qcu.nbytes(), recon=qcu.recon_error(cache_u, probe))
            else:
                qcu = QuantCache(cache_u, quant)
                info["uncond"] = dict(mode=quant, bytes_ratio=cache_u.numel() * 2 / qcu.nbytes())
        merged.cache = merged.cache_uncond = None; del cache, cache_u      # release the fp16 cache
        gb = (qc.nbytes() + (qcu.nbytes() if qcu is not None else 0)) / 1e9
        dev = "cuda" if gb <= 16 else "cpu"
        qc.to(dev, pin=True)
        if qcu is not None:
            qcu.to(dev, pin=True)
        print(f"[quant] {info}")
        state.set_reuse(qc, merged.indices, N, "cuda", cache_uncond=qcu)
        return info
    state.set_reuse(cache, merged.indices, N, "cuda", cache_uncond=cache_u, resident=resident)
    return None


# ---------------------------------------------------------------------------------------------------------------
# recording this turn's block outputs -> cache for the next turn
# ---------------------------------------------------------------------------------------------------------------
class TurnRecorder:
    """Records the reuse turn's own hidden states (frozen rows are a copy of the input cache) into caches/<name>/.

    scope 'all'    : every token -> self-contained cache `__all__`
    scope 'active' : only the recomputed rows -> incremental overlay `__active__` (listed FIRST in the next turn's --caches)
    resident 'file': file-backed buffers flushed once per step | 'ram': pinned RAM, written after generation
    """

    def __init__(self, state, cache_dir, shape_tlc, num_tokens, *, scope="all", resident="file", uncond=False):
        T, L, C = shape_tlc
        os.makedirs(cache_dir, exist_ok=True)
        self.state, self.dir, self.scope, self.resident = state, cache_dir, scope, resident
        self.indices = torch.arange(num_tokens) if scope == "all" else state.active_indices.cpu()   # active = sorted ascending
        shape = (T, L, int(self.indices.numel()), C)
        buf_path = os.path.join(cache_dir, "_all_buffer.bin")

        def alloc(path):
            if resident == "ram":
                return torch.empty(*shape, dtype=torch.bfloat16, pin_memory=True)
            buf = file_backed_buffer(path, shape); os.unlink(path)
            return buf
        self.buf = alloc(buf_path)
        self.buf_uncond = alloc(buf_path + ".uncond") if uncond else None
        state.record_buffer, state.record_blocks, state.record_steps = self.buf, None, None
        state.record_indices = None if scope == "all" else self.indices.to("cuda")
        state.record_branches = {"cond", "uncond"} if uncond else {"cond"}
        if uncond:
            state.record_buffer_uncond = self.buf_uncond
        state.record_in_reuse = True
        state.on_step = BufferFlusher([self.buf, self.buf_uncond]) if resident == "file" else None
        print(f"[record] recording {scope}: {shape[2]}/{num_tokens} tokens ({'cond+uncond' if uncond else 'cond'}) into {cache_dir}")

    def stop(self):
        self.state.record_in_reuse = False
        if self.state.on_step is not None:
            self.state.on_step.finish(); self.state.on_step = None

    def frozen_copy_check(self, cache, cache_uncond, frozen_indices, steps):
        """Frozen rows of the new cache must equal the input cache rows bit for bit (fp16 input cache, scope 'all')."""
        chk = {}
        for t in steps:
            chk[f"frozen_maxdiff_t{t}"] = float((self.buf[t][:, frozen_indices, :].float() - cache[t].float()).abs().max())
            if cache_uncond is not None:
                chk[f"frozen_maxdiff_uncond_t{t}"] = float((self.buf_uncond[t][:, frozen_indices, :].float() - cache_uncond[t].float()).abs().max())
        return chk

    def save(self, prompt, meta, *, fp16=True, quant=None):
        """Write `<name>.pt` (fp16) and/or `<name>.qpt` (quant = '<cond_mode>,<uncond_mode>'). Returns report fields."""
        from .quant import build_quant_pair, save_qcache
        name = "__all__" if self.scope == "all" else "__active__"
        path = os.path.join(self.dir, name + ".pt")
        out = {}
        t_s = time.time()
        if fp16:
            gb = save_region_cache(path, prompt, name, self.buf, self.indices, meta, hidden_uncond_tlkc=self.buf_uncond) / 1e9
            out.update(path=path, size_gb=gb, save_time_s=time.time() - t_s)
        if quant:
            t_q = time.time()
            cm, um = quant.split(",")
            qpath = os.path.join(self.dir, name + ".qpt")
            qc, qcu = build_quant_pair(self.buf, self.buf_uncond, cm, um, device="cuda", spill_dir=qpath + ".steps")
            qgb = save_qcache(qpath, prompt, name, qc, qcu, self.indices, meta) / 1e9
            out.update(qpath=qpath, quant=quant, qsize_gb=qgb, quant_save_time_s=time.time() - t_q)
        self.buf = self.buf_uncond = None
        # Release the record buffers now: the state still referenced them, and pinned ('ram') buffers stay pinned in
        # the caching host allocator until freed explicitly (a 100+ GB pinned block left the process crawling afterwards).
        self.state.record_buffer = self.state.record_buffer_uncond = None
        if self.resident == "ram":
            import gc
            gc.collect()
            torch._C._host_emptyCache()
        return out


# ---------------------------------------------------------------------------------------------------------------
# MagCache composition
# ---------------------------------------------------------------------------------------------------------------
def enable_magcache(pipe, cfg, threshold, max_skip):
    """Compose with MagCache step skipping. Call AFTER hooks.install: the MagCache hook wraps our block forwards, so a
    skipped step is a residual extrapolation for all rows."""
    from diffusers.hooks import MagCacheConfig
    from .model import WAN21_1_3B_MAG_RATIOS
    assert cfg.model == "wan21_1.3b", "MagCache ratios are calibrated for Wan2.1-1.3B only"
    conf = MagCacheConfig(threshold=threshold, max_skip_steps=max_skip, retention_ratio=0.2, num_inference_steps=cfg.steps,
                          mag_ratios=WAN21_1_3B_MAG_RATIOS)
    pipe.transformer.enable_cache(conf)
    print("[reuse] MagCache composed:", conf)


# ---------------------------------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------------------------------
def compare(a, b, frozen_pixels, lpips=False):
    """Video a vs b: overall, inside the frozen (preserved) region, outside it."""
    return dict(psnr=metrics.psnr(a, b), psnr_in_region=metrics.psnr(a, b, frozen_pixels), psnr_out_region=metrics.psnr(a, b, ~frozen_pixels),
                ssim=metrics.ssim(a, b), lpips=(metrics.lpips_dist(a, b) if lpips else None))


def evaluate(frames, frames_full, frozen_indices, cfg, out_dir, *, prompt, ref_path=None, lpips=False, clip=False):
    """Metrics of the reuse video against the reference (previous turn / source video) and the scratch run.
    frames_full: scratch video or None. Also writes reuse_mask.png (frozen region overlay). Returns report fields."""
    m3 = region.indices_to_mask3d(frozen_indices, cfg.grid)
    pm = region.mask3d_to_pixel(m3, cfg.num_frames, cfg.height, cfg.width).numpy()
    region.overlay_strip(frames, torch.from_numpy(pm), os.path.join(out_dir, "reuse_mask.png"))
    rep, ref = {}, None
    if ref_path:
        ref = load_frames(ref_path)
        n = len(ref)
        if n < len(frames):     # temporal extension: the reference clip is the prefix
            rep["ext_prefix"] = dict(ref_frames=n, maxdiff=int(np.abs(frames[:n].astype(np.int16) - ref.astype(np.int16)).max()),
                                     psnr=metrics.psnr(ref, frames[:n]))
        rep["reuse_vs_ref"] = compare(ref, frames[:n], pm[:n], lpips)
        if frames_full is not None:
            rep["full_vs_ref"] = compare(ref, frames_full[:n], pm[:n], lpips)
    if frames_full is not None:
        rep["reuse_vs_full"] = compare(frames_full, frames, pm, lpips)
    rep["flicker"] = dict(reuse=metrics.flicker(frames), full=(metrics.flicker(frames_full) if frames_full is not None else None),
                          ref=(metrics.flicker(ref) if ref is not None else None))
    if clip:
        rep["clip"] = dict(reuse=metrics.clip_score(frames, prompt),
                           full=(metrics.clip_score(frames_full, prompt) if frames_full is not None else None))
    return rep
