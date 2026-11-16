"""RegionCache-style hooks for diffusers' WanTransformer3DModel.

Modes (RCState.mode)
  off     identical to the stock block forward (used to verify that the hooks are transparent)
  record  store hidden states at the cache point: after the attn1 residual (cache_point="attn1", as in RegionCache) or at
          the block output ("block_out"); optionally store head-averaged cross-attention probabilities of attn2
  reuse   frozen token rows are overwritten with cache[step, block]; only the ACTIVE rows are computed
            attn1      : active rows go through sparse-query attn1, all rows through attn2 + FFN
            block_out  : active rows go through attn1, attn2 and FFN; frozen rows skip the whole block

Layout: StepProvider (cache -> device, per step) lives in vrc.provider, the attention primitives in vrc.attn.
RCState is one flat object on purpose: scripts set its fields directly (state.key_bias = 2.0), and the block forwards read
them on every call. Fields are grouped below by what they control.
"""
import contextlib

import torch

from .attn import sparse_query_attn1, xattn_probs
from .provider import StepProvider

__all__ = ["RCState", "StepProvider", "install", "uninstall", "make_block_forward"]


def _on(steps, step):
    """Step gate: None means every step."""
    return steps is None or step in steps


class RCState:
    def __init__(self):
        self.mode = "off"            # off | record | reuse
        self.do_cfg = True
        self.cache_point = "attn1"   # "attn1" (RegionCache) | "block_out" (frozen rows skip attn2 + FFN too)
        self.cfg_steps = None        # set[int] of steps that run the uncond branch (guidance interval), None = all
        self.on_step = None          # callable invoked when the step index advances (before the first block)

        # --- record -------------------------------------------------------------------------------------------------
        self.record_indices = None           # LongTensor on device, or None = all tokens
        self.record_blocks = None            # set[int] or None = all blocks
        self.record_steps = None             # set[int] or None = all steps
        self.record_branches = {"cond"}      # RegionCache records cond only; add "uncond" for a per-branch cache
        self.sink = {}                       # (step, block[, "uncond"]) -> CPU tensor [K, C]   (when no buffer is given)
        self.record_buffer = None            # optional preallocated CPU tensor [T, L, K, C] (file-backed ok)
        self.record_buffer_uncond = None     # same for the uncond branch
        self.record_online = None            # vrc.quant.OnlineQuantizer: per-step GPU buffers quantized at each step change
        self.record_in_reuse = False         # also record during reuse (turn k output -> cache for turn k+1)
        self.xattn_blocks = set()            # cross-attention capture: blocks ...
        self.xattn_steps = set()             # ... and steps
        self.xattn_sink = {}                 # (step, block) -> CPU fp16 [N, L_text]

        # --- reuse --------------------------------------------------------------------------------------------------
        self.cache = None                    # StepProvider (cond branch), set by set_reuse
        self.cache_uncond = None             # StepProvider for the uncond branch (None -> cond cache applied to uncond)
        self.region_indices = None           # LongTensor [K]: frozen token rows (sorted)
        self.active_indices = None           # LongTensor [N-K]
        self.frozen_mask = None              # BoolTensor [N]
        self.num_tokens = None
        self.device = None
        self.apply_to_uncond = True          # False: the uncond branch runs dense
        self.align_active = 8                # pad the active-query count to a multiple of this (0 = off)
        self.reuse_steps = None              # set[int] or None = all
        self.reuse_blocks = None             # set[int] or None = all
        self.interp_steps = None             # set[int]: steps served by linear interpolation between stored neighbours
        self.async_dequant = False           # quant caches: dequantize step t+1 on a side stream during step t

        # --- frozen-key operators applied to the active queries (reuse; all optional) -------------------------------
        self.grid = None                     # (F, H, W) latent token grid (needed by frozen_pool / attn_diag)
        self.frozen_pool = None              # int p > 1: frozen K/V spatially average-pooled p x p
        self.frozen_pool_pre = False         # True: pool the keys BEFORE the rotary embedding (RoPE-consistent)
        self.key_scale = None                # float: multiply frozen keys by this
        self.key_scale_steps = None          # set[int] or None = all steps
        self.key_bias = None                 # float beta: subtract beta from the attention logits of frozen keys
        self.key_bias_steps = None           # set[int] or None = all steps
        self.decouple_steps = None           # set[int]: steps where active queries attend only to active keys
        self.attn_diag = None                # dict: attention-mass locality statistics of active queries
        self.attn_diag_q = 256

        # --- timing / debug -----------------------------------------------------------------------------------------
        self.time_attn = False               # bracket attn1 / forward / cache fetch with CUDA events
        self.attn1_ms = 0.0
        self.times_ms = {}
        self.debug = False                   # capture every block output (GPU clones)
        self.debug_out = {}
        self.reset_counters()

    # ---- step / branch bookkeeping ----------------------------------------------------------------------------------
    def reset_counters(self):
        self.calls, self.step, self.branch = 0, 0, "cond"
        self._last_step = -1
        self._events, self.attn1_ms = [], 0.0
        self._tev = {"fwd": [], "cache": []}; self.times_ms = {}
        self._ctx = None
        self._step_cache, self._step_cache_idx = {}, {}
        self._interp_hist = {}

    def set_context(self, name, step_index):
        """Called from the pipeline's cache_context("cond"/"uncond", step_index=i): authoritative step/branch."""
        self._ctx = (name, step_index)

    def on_forward(self):
        """Called once per transformer forward, before the first block."""
        if self._ctx is not None and self._ctx[1] is not None:
            self.branch, self.step = self._ctx[0], int(self._ctx[1])
        elif self.do_cfg:   # fallback: count calls (direct transformer calls without cache_context)
            self.step, self.branch = self.calls // 2, ("cond" if self.calls % 2 == 0 else "uncond")
        else:
            self.step, self.branch = self.calls, "cond"
        self.calls += 1
        if self.step != self._last_step:
            prev, self._last_step = self._last_step, self.step
            if self.record_online is not None and prev >= 0 and self.mode == "record":
                self.record_online.step(prev)      # previous step's buffers are complete (cond, then uncond)
            if self.on_step is not None and self.step > 0:
                self.on_step()     # e.g. flush the previous step's record pages (BufferFlusher)
        if self.mode == "reuse" and self.cache is not None:
            self.step_cache()      # fetch/prefetch outside the attn1 timing bracket
            # overlap: once the last branch of this step has its slice, dequantize step+1 on the side stream
            last_branch = (self.branch == "uncond") or (self.cache_uncond is None) or (not self.apply_to_uncond) \
                or (self.cfg_steps is not None and self.step not in self.cfg_steps)      # no uncond pass this step
            if self.async_dequant and last_branch and self.step + 1 < self.cache.nsteps:
                self.cache.issue_async(self.step + 1)
                if self.cache_uncond is not None:
                    self.cache_uncond.issue_async(self.step + 1)

    def check_calls(self, num_steps, do_cfg=True, cfg_steps=None):
        exp = num_steps + (len(cfg_steps) if cfg_steps is not None else (num_steps if do_cfg else 0))
        assert self.calls == exp, f"transformer called {self.calls} times, expected {exp}"

    # ---- record -----------------------------------------------------------------------------------------------------
    def wants_record(self, idx):
        return ((self.mode == "record" or (self.mode == "reuse" and self.record_in_reuse))
                and self.branch in self.record_branches
                and _on(self.record_blocks, idx) and _on(self.record_steps, self.step))

    def record(self, idx, hs):
        """Store batch row 0 of `hs` [B, N, C] for (step, block idx) into the online quantizer, the buffer or the sink."""
        if not self.wants_record(idx):
            return
        val = hs[0] if self.record_indices is None else hs[0][self.record_indices]
        if self.record_online is not None:
            self.record_online.buf[self.branch][idx].copy_(val.detach())
            return
        buf = self.record_buffer if self.branch == "cond" else self.record_buffer_uncond
        if buf is not None:
            buf[self.step, idx].copy_(val.detach(), non_blocking=False)
        else:
            key = (self.step, idx) if self.branch == "cond" else (self.step, idx, "uncond")
            self.sink[key] = val.detach().cpu()

    def wants_xattn(self, idx):
        return (self.branch == "cond" and idx in self.xattn_blocks and self.step in self.xattn_steps
                and self.mode in ("record", "off"))

    # ---- reuse ------------------------------------------------------------------------------------------------------
    def set_reuse(self, cache, region_indices, num_tokens, device, max_gpu_gb=16.0, cache_uncond=None, resident="auto"):
        """cache / cache_uncond: [T, L, K, C] tensor (gpu / cpu / pinned / mmap) or vrc.quant.QuantCache."""
        self.cache = StepProvider(cache, device, resident, max_gpu_gb)
        self.cache_uncond = StepProvider(cache_uncond, device, resident, max_gpu_gb) if cache_uncond is not None else None
        ri = region_indices.to(device).long()
        assert ri.numel() == 0 or bool((ri[1:] > ri[:-1]).all()), \
            "region_indices must be sorted and unique: cache rows are addressed by position (merge-order layout would be scrambled)"
        self.region_indices = ri
        self.num_tokens = num_tokens
        mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        mask[self.region_indices] = False
        self.active_indices = torch.arange(num_tokens, device=device)[mask]
        self.frozen_mask = ~mask
        if self.attn_diag is not None:
            self.attn_diag["frozen_mask"] = self.frozen_mask
        self.device = device
        self._step_cache, self._step_cache_idx = {}, {}

    def wants_reuse(self, idx):
        return (self.mode == "reuse" and self.cache is not None
                and (self.branch == "cond" or self.apply_to_uncond)
                and _on(self.reuse_steps, self.step) and _on(self.reuse_blocks, idx))

    def step_cache(self):
        """[L, K, C] cache slice for the current step and branch (on device), fetched once per (step, branch)."""
        key = "uncond" if (self.branch == "uncond" and self.cache_uncond is not None) else "cond"
        if self._step_cache_idx.get(key) != self.step:
            prov = self.cache_uncond if key == "uncond" else self.cache
            e0 = self._tic()
            self._step_cache[key] = self._fetch(key, prov)
            if e0 is not None:
                self._tev["cache"].append((e0, self._tic()))
            self._step_cache_idx[key] = self.step
        return self._step_cache[key]

    def _fetch(self, key, prov):
        if self.interp_steps is None:
            return prov.get(self.step)
        hist = self._interp_hist
        if self.step in self.interp_steps and 0 < self.step < prov.nsteps - 1:
            # step-subsampled storage test: serve step t by linear interpolation between the nearest STORED steps
            # lo < t < hi (stored = not in interp_steps). Temporal-delta chains decode sequentially (and cond/uncond
            # share one chain), so decode every step up to hi for both branches in order first.
            lo = max(x for x in range(self.step) if x not in self.interp_steps)
            hi = min(x for x in range(self.step + 1, prov.nsteps) if x not in self.interp_steps)
            for tt in range(self.step, hi + 1):
                for k2, pv in (("cond", self.cache), ("uncond", self.cache_uncond)):
                    if pv is not None and tt not in hist.setdefault(k2, {}):
                        hist[k2][tt] = pv.get(tt)
            h = hist[key]; w = (self.step - lo) / (hi - lo)
            out = (h[lo].float() * (1 - w) + h[hi].float() * w).to(h[hi].dtype)
            keep_from = lo
        else:
            out = prov.get(self.step)
            hist.setdefault(key, {})[self.step] = out
            keep_from = self.step
        for k2 in list(hist):                      # keep only steps >= the current lower anchor
            for tt in [x for x in hist[k2] if x < keep_from]:
                del hist[k2][tt]
        return out

    def sparse_kwargs(self, idx):
        """Options of vrc.attn.sparse_query_attn1 for the current (step, branch) and block idx."""
        dg = None
        if self.attn_diag is not None and self.branch == "cond" and self.step in self.attn_diag["steps"]:
            dg = self.attn_diag; dg["step"], dg["block"] = self.step, idx
        return dict(
            keys=self.active_indices if (self.decouple_steps is not None and self.step in self.decouple_steps) else None,
            key_scale=((self.key_scale, self.region_indices)
                       if self.key_scale is not None and _on(self.key_scale_steps, self.step) else None),
            key_bias=((self.key_bias, self.region_indices)
                      if self.key_bias is not None and _on(self.key_bias_steps, self.step) else None),
            frozen_pool=((self.frozen_pool, self.grid, self.frozen_mask, self.frozen_pool_pre) if self.frozen_pool else None),
            diag=dg)

    # ---- timing -----------------------------------------------------------------------------------------------------
    def _tic(self):
        """A recorded CUDA timing event, or None when timing is off."""
        if not self.time_attn:
            return None
        e = torch.cuda.Event(enable_timing=True); e.record()
        return e

    def _toc_attn1(self, e0):
        if e0 is not None:
            self._events.append((e0, self._tic()))

    def collect_time(self):
        torch.cuda.synchronize()
        self.attn1_ms += sum(a.elapsed_time(b) for a, b in self._events)
        self._events = []
        for k, ev in self._tev.items():
            self.times_ms[k] = self.times_ms.get(k, 0.0) + sum(a.elapsed_time(b) for a, b in ev)
            self._tev[k] = []
        self.times_ms["attn1"] = self.attn1_ms
        return self.attn1_ms


def _modulation(block, temb):
    """(shift, scale, gate) for attn1 and (shift, scale, gate) for the FFN; each [B, 1, C] or per-token [B, N, C]."""
    if temb.ndim == 4:   # wan2.2 ti2v: temb [B, N, 6, C] -> each [B, N, C]
        return tuple(m.squeeze(2) for m in (block.scale_shift_table.unsqueeze(0) + temb.float()).chunk(6, dim=2))
    return (block.scale_shift_table + temb.float()).chunk(6, dim=1)   # wan2.1 / wan2.2 14B: temb [B, 6, C] -> each [B, 1, C]


def _rows(mod, rows):
    """Select token rows of a modulation tensor (no-op for the token-shared [B, 1, C] form)."""
    return mod if mod.shape[1] == 1 else mod[:, rows]


def _active_attn1(block, idx, state, norm_h, rotary_emb, gate_msa):
    """Gated attn1 residual of the active rows: [B, Na, C] (fp32)."""
    act = state.active_indices
    out = sparse_query_attn1(block.attn1, norm_h, rotary_emb, act, state.num_tokens, state.align_active,
                             **state.sparse_kwargs(idx))
    return out.float() * _rows(gate_msa, act)


def make_block_forward(block, idx, state: RCState):
    def reuse_block_out(hidden_states, encoder_hidden_states, norm_h, rotary_emb, mods, e0):
        """cache_point == "block_out": frozen rows of the block INPUT already equal cache[idx-1] (overwritten at the
        previous block's output), so K/V are consistent; only the active rows run attn1, attn2 and the FFN."""
        _, _, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = mods
        act = state.active_indices
        cache_block = state.step_cache()[idx]                                   # [K, C]
        out_h = torch.empty_like(hidden_states)
        if act.numel() > 0:
            h_act = (hidden_states[:, act].float() + _active_attn1(block, idx, state, norm_h, rotary_emb, gate_msa)
                     ).type_as(hidden_states)                                   # [B, Na, C]
            state._toc_attn1(e0)
            norm_h2 = block.norm2(h_act.float()).type_as(h_act)
            h_act = h_act + block.attn2(norm_h2, encoder_hidden_states, None, None)
            norm_h3 = (block.norm3(h_act.float()) * (1 + _rows(c_scale_msa, act)) + _rows(c_shift_msa, act)).type_as(h_act)
            h_act = (h_act.float() + block.ffn(norm_h3).float() * _rows(c_gate_msa, act)).type_as(h_act)
            out_h[:, act] = h_act
        else:
            state._toc_attn1(e0)
        out_h[:, state.region_indices] = cache_block.unsqueeze(0).expand(hidden_states.shape[0], -1, -1).type_as(out_h)
        return out_h

    def forward(hidden_states, encoder_hidden_states, temb, rotary_emb):
        mods = _modulation(block, temb)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = mods

        # 1. self-attention
        norm_h = (block.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
        reuse = state.wants_reuse(idx)
        e0 = state._tic()
        if reuse and state.cache_point == "block_out":
            hidden_states = reuse_block_out(hidden_states, encoder_hidden_states, norm_h, rotary_emb, mods, e0)
            state.record(idx, hidden_states)
            if state.debug:
                state.debug_out[(state.step, state.branch, idx)] = hidden_states.detach().clone()
            return hidden_states
        if reuse:   # cache_point == "attn1": active rows from sparse-query attn1, frozen rows from the cache
            act = state.active_indices
            h = hidden_states.float()
            if act.numel() > 0:
                h[:, act] = h[:, act] + _active_attn1(block, idx, state, norm_h, rotary_emb, gate_msa)
            cache_block = state.step_cache()[idx]                                   # [K, C]
            h[:, state.region_indices] = cache_block.float().unsqueeze(0).expand(h.shape[0], -1, -1)
            hidden_states = h.type_as(hidden_states)
        else:
            attn_output = block.attn1(norm_h, None, None, rotary_emb)
            hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)
        state._toc_attn1(e0)
        if state.cache_point == "attn1":
            state.record(idx, hidden_states)

        # 2. cross-attention
        norm_h2 = block.norm2(hidden_states.float()).type_as(hidden_states)
        if state.wants_xattn(idx):
            state.xattn_sink[(state.step, idx)] = xattn_probs(block.attn2, norm_h2, encoder_hidden_states).half().cpu()
        hidden_states = hidden_states + block.attn2(norm_h2, encoder_hidden_states, None, None)

        # 3. feed-forward
        norm_h3 = (block.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(hidden_states)
        hidden_states = (hidden_states.float() + block.ffn(norm_h3).float() * c_gate_msa).type_as(hidden_states)
        if state.cache_point == "block_out":
            state.record(idx, hidden_states)
        if state.debug:
            state.debug_out[(state.step, state.branch, idx)] = hidden_states.detach().clone()
        return hidden_states
    return forward


def _transformers(pipe):
    return [t for t in (getattr(pipe, "transformer", None), getattr(pipe, "transformer_2", None)) if t is not None]


def install(pipe, state: RCState):
    """Patch every transformer of `pipe`: forward (step/branch bookkeeping), cache_context and all block forwards."""
    for tr in _transformers(pipe):
        if getattr(tr, "_rc_installed", False):
            continue
        orig = tr.forward

        def fwd(*a, _orig=orig, **k):
            state.on_forward()
            e0 = state._tic()
            out = _orig(*a, **k)
            if e0 is not None:
                state._tev["fwd"].append((e0, state._tic()))
            return out

        orig_cc = tr.cache_context

        @contextlib.contextmanager
        def cc(name, _orig_cc=orig_cc, **kw):
            state.set_context(name, kw.get("step_index"))
            with _orig_cc(name, **kw):
                yield
            state._ctx = None

        tr._rc_orig_forward, tr._rc_orig_cache_context = orig, orig_cc
        tr.forward, tr.cache_context = fwd, cc
        for i, b in enumerate(tr.blocks):
            b._rc_orig_forward = b.forward
            b.forward = make_block_forward(b, i, state)
        tr._rc_installed = True


def uninstall(pipe):
    for tr in _transformers(pipe):
        if not getattr(tr, "_rc_installed", False):
            continue
        tr.forward, tr.cache_context = tr._rc_orig_forward, tr._rc_orig_cache_context
        for b in tr.blocks:
            b.forward = b._rc_orig_forward
        tr._rc_installed = False
