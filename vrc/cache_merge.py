"""Load the region caches of a reuse turn and merge them into ONE step-indexable cache.

A reuse turn may be given several caches (noun-chunk regions, overlays from earlier turns, fp16 `.pt` or quantized
`.qpt`). They are merged into a single cache whose rows are in ASCENDING token order, because the hooks address
cache rows by position (`RCState.set_reuse` requires sorted unique indices).

    plan  = plan_merge(indices_per_cache, num_tokens, near)     # which rows survive, and where each one goes
    cache = merged view / tensor with shape [T, L, K, C]        # materialize(): five storage strategies

`load_and_merge` is the single entry point used by scripts/04_reuse.py.
"""
import os
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import region
from .cache_io import LazyMerge, drop_file_pages, file_backed_buffer, flush_buffer, load_region_cache, unmap_pages
from .quant import QuantMergeView, load_qcache


def is_quantized(src):
    """True for quantized step sources (QuantCache / TemporalDeltaCache / DeltaQuantCache / QuantMergeView)."""
    return hasattr(src, "dequant_step")


# ---------------------------------------------------------------------------------------------------------------
# 1. load
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class LoadedCaches:
    """Parallel lists, one entry per cache file (in the order given on the command line: the first cache wins a token)."""
    hs: list              # cond sources: [T, L, K_i, C] mmap tensors or quantized caches
    hs_uncond: list       # uncond sources or None (empty list for the K=0 control)
    indices: list         # LongTensor [K_i] token indices
    names: list           # region names
    paths: list           # source files (for page-cache drops while streaming)
    cache_point: str      # "attn1" | "block_out"
    t_start: float        # time.time() when loading began

    @property
    def any_quant(self):
        return any(is_quantized(h) for h in self.hs)


def load_caches(spec, cfg, num_layers, hidden_dim):
    """spec: comma list of cache paths; '' or 'none' = K=0 control (every token recomputed, nothing overwritten).
    Each cache must match the run (steps, token grid, flow shift, hidden size); for a temporal extension
    (cfg.ext_from) the cached clip may be a frame prefix of the run."""
    empty = spec in ("", "none")
    hs_list, idx_list, names, hsu_list, points = [], [], [], [], set()
    if empty:
        hs_list = [torch.empty(cfg.steps, num_layers, 0, hidden_dim, dtype=torch.bfloat16)]
        idx_list, names = [torch.empty(0, dtype=torch.long)], ["<empty>"]
    t_start = time.time()
    paths = [] if empty else [p.strip() for p in spec.split(",")]
    for path in paths:
        if path.endswith(".qpt"):           # quantized cache file: no load-time quantization, merged on the device per step
            hs, hsu_q, idx, d = load_qcache(path)
            d["hidden_uncond"] = hsu_q
        else:
            hs, idx, d = load_region_cache(path, num_layers)
        m = d["meta"]
        cg = tuple(m["cfg"]["grid"])
        grid_ok = cg == cfg.grid or (cfg.ext_from is not None and cg[1:] == cfg.grid[1:] and cg[0] <= cfg.grid[0]
                                     and m["cfg"]["num_frames"] == cfg.ext_from)   # cached frames are a prefix (row-major f,h,w)
        assert (m["cfg"]["steps"] == cfg.steps and grid_ok and m["cfg"]["flow_shift"] == cfg.flow_shift
                and m["hidden_dim"] == hidden_dim), (m["cfg"], cfg.to_dict())
        hs_list.append(hs); idx_list.append(idx); names.append(d["region_name"]); hsu_list.append(d.get("hidden_uncond"))
        point = m.get("cache_point", "attn1")
        points.add({"attn1_residual_out": "attn1"}.get(point, point))
        print(f"[cache] {d['region_name']} from '{d['prompt']}': {tuple(hs.shape)} uncond={d.get('hidden_uncond') is not None}"
              + (f" quant={m.get('quant')}" if path.endswith(".qpt") else ""))
    assert len(points) <= 1, f"caches recorded at different points: {points}"
    return LoadedCaches(hs_list, hsu_list, idx_list, names, paths, points.pop() if points else "attn1", t_start)


# ---------------------------------------------------------------------------------------------------------------
# 2. plan
# ---------------------------------------------------------------------------------------------------------------
def near_mask(spec, grid):
    """spec '<mask.pt>:<dilate>[:spatial]' -> bool [N]: tokens within <dilate> patches of the mask's region
    (3D dilation incl. time, or per-frame with ':spatial'). These tokens are never frozen."""
    parts = spec.split(":")
    path, dil = parts[0], int(parts[1])
    spatial_only = len(parts) > 2 and parts[2] == "spatial"
    protected = torch.load(path, map_location="cpu", mmap=True)["indices"]
    m3 = region.indices_to_mask3d(protected, grid).float()[None, None]
    if dil > 0:
        kt = 1 if spatial_only else 2 * dil + 1
        m3 = F.max_pool3d(m3, kernel_size=(kt, 2 * dil + 1, 2 * dil + 1), stride=1, padding=(0 if spatial_only else dil, dil, dil))
    return m3.flatten().bool()


@dataclass
class MergePlan:
    masks: list                    # per cache: bool [K_i], rows that go into the merged cache
    dropped: int                   # rows dropped because an earlier cache already owns the token
    excluded: int                  # rows dropped because the token is near the protected region
    K: int                         # rows in the merged cache
    indices: torch.Tensor = None   # [K] merged token indices, ascending  (None when sort=False)
    dest: torch.Tensor = None      # [K] dest[j] = merged row of the j-th kept row in concatenation order

    def slices(self):
        """Per cache: positions (into the merged cache) of its kept rows."""
        out, o = [], 0
        for m in self.masks:
            k = int(m.sum()); out.append(self.dest[o:o + k]); o += k
        return out


def plan_merge(indices_list, num_tokens, near=None, sort=True):
    """Chunk regions may overlap (RegionCache selects them independently): the FIRST cache wins a token.
    The merged rows are laid out in ascending token order; a merge-order layout would silently scramble rows
    (frozen region turns to noise)."""
    seen = torch.zeros(num_tokens, dtype=torch.bool)
    masks, dropped, excluded = [], 0, 0
    for idx in indices_list:
        m = ~seen[idx]; dropped += int((~m).sum())
        if near is not None:
            ex = m & near[idx]; excluded += int(ex.sum()); m &= ~near[idx]
        masks.append(m); seen[idx[m]] = True
    plan = MergePlan(masks, dropped, excluded, int(sum(int(m.sum()) for m in masks)))
    if sort:
        cat = torch.cat([idx[m] for idx, m in zip(indices_list, masks)])
        plan.indices, order = torch.sort(cat)
        assert bool((plan.indices[1:] > plan.indices[:-1]).all()), "merged indices must be unique"
        plan.dest = torch.empty_like(order); plan.dest[order] = torch.arange(plan.K)
    return plan


# ---------------------------------------------------------------------------------------------------------------
# 3. materialize
# ---------------------------------------------------------------------------------------------------------------
def _copy_merged(loaded, plan, cache, cache_u, has_uncond, streaming, src_paths):
    """Fill a preallocated merged cache step by step (keeps the mmap working set small)."""
    T = cache.shape[0]
    for hs, hsu, m, pos in zip(loaded.hs, loaded.hs_uncond, plan.masks, plan.slices()):
        for t in range(T):
            cache[t].index_copy_(1, pos, hs[t][:, m, :])
            if has_uncond:
                cache_u[t].index_copy_(1, pos, hsu[t][:, m, :])
            if streaming and t % 2 == 1:   # bound dirty pages + RSS (shared-RAM OOM kills)
                flush_buffer(cache); unmap_pages(hs)
                if has_uncond:
                    flush_buffer(cache_u); unmap_pages(hsu)
                for path in src_paths:
                    drop_file_pages(path)


def materialize(loaded, plan, has_uncond, lazy, resident, merged_dir, tag):
    """Build the merged cache. Returns (cache, cache_uncond, load_time_s); load_time_s only for quantized sources.

      quantized sources  -> QuantMergeView  (device-side step-wise merge; fp16 mmaps may be mixed in)
      lazy               -> LazyMerge       (step-wise view; the caller quantizes it step by step)
      resident == "mmap" -> unlinked file-backed buffer (merged cache larger than RAM, streamed per step)
      otherwise          -> one pinned allocation at the final size
    """
    T, L, _, C = loaded.hs[0].shape
    src_paths = list(loaded.paths) + [p + ".uncond" for p in loaded.paths if os.path.exists(p + ".uncond")]
    if loaded.any_quant:
        pos = plan.slices()
        cache = QuantMergeView(list(zip(loaded.hs, plan.masks, pos)), plan.K, L, C)
        cache_u = QuantMergeView(list(zip(loaded.hs_uncond, plan.masks, pos)), plan.K, L, C) if has_uncond else None
        load_time_s = time.time() - loaded.t_start
        print(f"[reuse] quantized merge view: {cache.mode}; {cache.nbytes()/1e9:.2f} GB cond"
              + (f" + {cache_u.nbytes()/1e9:.2f} GB uncond" if cache_u else "") + f"; load {load_time_s:.1f} s")
        return cache, cache_u, load_time_s
    if lazy:
        cache = LazyMerge(loaded.hs, plan.masks, plan.dest, src_paths)
        cache_u = LazyMerge(loaded.hs_uncond, plan.masks, plan.dest, src_paths) if has_uncond else None
        print("[reuse] merged cache is a lazy step-wise view (quantized directly from the source mmaps)")
        return cache, cache_u, None
    if resident == "mmap":
        os.makedirs(merged_dir, exist_ok=True)
        def unlinked(name):
            path = os.path.join(merged_dir, name)
            buf = file_backed_buffer(path, (T, L, plan.K, C)); os.unlink(path)
            return buf
        cache = unlinked(f"{tag}.bin")
        cache_u = unlinked(f"{tag}.u.bin") if has_uncond else None
        print("[reuse] merged cache kept in an unlinked file-backed buffer (mmap, streamed per step)")
    else:   # one pinned allocation at the final size (no re-pin, no intermediate copies)
        cache = torch.empty(T, L, plan.K, C, dtype=loaded.hs[0].dtype, pin_memory=True)
        cache_u = torch.empty_like(cache, pin_memory=True) if has_uncond else None
    _copy_merged(loaded, plan, cache, cache_u, has_uncond, resident == "mmap", src_paths)
    return cache, cache_u, None


# ---------------------------------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class MergedCache:
    cache: object            # [T, L, K, C]: tensor (pinned / mmap), LazyMerge or QuantMergeView
    cache_uncond: object     # same kind, or None (cond cache is applied to the uncond branch)
    indices: torch.Tensor    # [K] frozen token indices, ascending
    names: list
    cache_point: str
    any_quant: bool          # sources are .qpt files (already quantized)
    lazy: bool               # cache is a LazyMerge that the caller must quantize step-wise (--quant tdelta:*)
    has_uncond: bool         # a per-branch uncond cache is used
    load_time_s: float = None

    @property
    def K(self):
        return int(self.indices.numel())


def load_and_merge(spec, cfg, num_layers, hidden_dim, *, exclude_near=None, quant="none", resident="auto",
                   use_uncond=True, merged_dir="caches/_merged", tag="run"):
    loaded = load_caches(spec, cfg, num_layers, hidden_dim)
    assert not (loaded.any_quant and quant != "none"), "--quant is for fp16 caches; .qpt caches are already quantized"
    # single fp16 cache streamed straight from its file: no merge, no copy
    direct = resident == "mmap" and len(loaded.hs) == 1 and not exclude_near and quant == "none"
    near = near_mask(exclude_near, cfg.grid) if exclude_near else None
    plan = plan_merge(loaded.indices, cfg.num_tokens, near, sort=not direct)
    if near is not None:
        print(f"[reuse] exclude_near: dropping {plan.excluded} frozen tokens near '{os.path.basename(exclude_near)}'")
    has_uncond = bool(use_uncond) and len(loaded.hs_uncond) > 0 and all(h is not None for h in loaded.hs_uncond)
    lazy = quant.startswith("tdelta:") and not direct   # step-wise quantizers: never materialize the merged fp16 cache
    if direct:
        cache, cache_u, indices, load_time_s = loaded.hs[0], (loaded.hs_uncond[0] if has_uncond else None), loaded.indices[0], None
        print("[reuse] cache kept as file-backed mmap tensor (streamed per step)")
    else:
        cache, cache_u, load_time_s = materialize(loaded, plan, has_uncond, lazy, resident, merged_dir, tag)
        indices = plan.indices
    print(f"[reuse] dropped {plan.dropped} overlapping tokens; per-branch uncond cache: {has_uncond}")
    K, N = indices.numel(), cfg.num_tokens
    print(f"[reuse] K={K}/{N} ({100*K/N:.1f}% frozen), cache {cache.numel()*2/1e9:.2f} GB")
    return MergedCache(cache, cache_u, indices, loaded.names, loaded.cache_point, loaded.any_quant, lazy, has_uncond, load_time_s)
