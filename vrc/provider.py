"""StepProvider: serves one diffusion step of a region cache, cache[t] -> [L, K, C], on the model device.

Sources and how each is served
  gpu     fp16 tensor resident on the device              -> plain indexing
  pinned  fp16 tensor in page-locked RAM                  -> non-blocking copy on a side CUDA stream, one step ahead
  mmap    fp16 tensor backed by a file                    -> disk -> pinned staging (thread) -> device, one step ahead
  quant   vrc.quant cache (QuantCache / views / .qpt)     -> dequantized on the device; optional read-ahead of the next
                                                             step's pages and optional dequant of step t+1 during step t
"""
import threading
import time as _time

import torch


class StepProvider:
    """Serves cache[t] -> [L, K, C] on device. Sources: GPU tensor, pinned CPU tensor, mmap (disk) tensor, or QuantCache.
    CPU/disk sources are prefetched one step ahead on a side CUDA stream (disk -> pinned staging via a thread)."""

    def __init__(self, src, device, resident="auto", max_gpu_gb=16.0):
        self.src, self.device, self._thr = src, device, threading
        self.is_quant = hasattr(src, "dequant_step")
        self.nsteps = src.shape[0]
        self.kind = "quant"
        if not self.is_quant:
            gb = src.numel() * src.element_size() / 1e9
            if resident == "gpu" or (resident == "auto" and gb <= max_gpu_gb):
                self.src = src.to(device); self.kind = "gpu"
            elif src.is_pinned() or resident in ("ram", "auto"):
                self.src = src if src.is_pinned() else src.pin_memory(); self.kind = "pinned"
            else:                       # "mmap": keep the file-backed tensor, stream from disk
                self.kind = "mmap"
                L, K, C = src.shape[1:]
                self._stage = [torch.empty(L, K, C, dtype=src.dtype).pin_memory() for _ in range(2)]
        if self.kind in ("pinned", "mmap"):
            self._stream = torch.cuda.Stream(device=device)
            self._buf = [torch.empty_like(self.src[0], device=device) for _ in range(2)]
            self._ev = [None, None]; self._thread = [None, None]; self._pending = {}
        if self.kind == "quant":
            self._qstream = torch.cuda.Stream(device=device)    # side stream for dequantizing step t+1 while step t computes
            self._ready = {}                                    # t -> (tensor, event) dequantized ahead of time
            self._served = -1
        self.stats = dict(h2d_wait_ms=0.0, async_hits=0)

    def issue_async(self, t):
        """Dequantize step t on the side stream (overlaps with the transformer compute of the current step).
        Only valid right after step t-1 was served (temporal-delta chains decode sequentially)."""
        if self.kind != "quant" or t >= self.nsteps or t in self._ready or self._served != t - 1:
            return
        th = getattr(self, "_pf", None)
        if th is not None:
            th.join(); self._pf = None                            # pages of step t are in RAM
        with torch.cuda.stream(self._qstream):
            self._qstream.wait_stream(torch.cuda.current_stream())
            out = self.src.dequant_step(t, self.device)
            ev = torch.cuda.Event(); ev.record(self._qstream)
        self._ready[t] = (out, ev)
        if hasattr(self.src, "prefetch") and t + 1 < self.nsteps:
            self._pf = self._thr.Thread(target=self.src.prefetch, args=(t + 1,)); self._pf.start()

    def _issue(self, t):
        if t >= self.nsteps or t in self._pending:
            return
        slot = t % 2
        if self.kind == "mmap":
            def work():
                self._stage[slot].copy_(self.src[t])        # disk -> pinned (page cache)
                with torch.cuda.stream(self._stream):
                    self._buf[slot].copy_(self._stage[slot], non_blocking=True)
                    self._ev[slot] = torch.cuda.Event(); self._ev[slot].record(self._stream)
            th = self._thr.Thread(target=work); th.start(); self._thread[slot] = th
        else:
            with torch.cuda.stream(self._stream):
                self._buf[slot].copy_(self.src[t], non_blocking=True)
                self._ev[slot] = torch.cuda.Event(); self._ev[slot].record(self._stream)
        self._pending[t] = slot

    def get(self, t):
        if self.kind == "gpu":
            return self.src[t]
        if self.kind == "quant":
            if t in self._ready:
                out, ev = self._ready.pop(t)
                t0 = _time.perf_counter(); torch.cuda.current_stream().wait_event(ev); self.stats["h2d_wait_ms"] += (_time.perf_counter() - t0) * 1e3
                out.record_stream(torch.cuda.current_stream()); self.stats["async_hits"] += 1; self._served = t
                return out
            th = getattr(self, "_pf", None)
            if th is not None:
                t0 = _time.perf_counter(); th.join(); self._pf = None; self.stats["h2d_wait_ms"] += (_time.perf_counter() - t0) * 1e3
            out = self.src.dequant_step(t, self.device)
            self._served = t
            if hasattr(self.src, "prefetch") and t + 1 < self.nsteps:     # read-ahead of the next step's pages (mmap'ed .qpt)
                self._pf = self._thr.Thread(target=self.src.prefetch, args=(t + 1,)); self._pf.start()
            return out
        if t not in self._pending:
            self._issue(t)
        slot = self._pending.pop(t)
        t0 = _time.perf_counter()
        if self._thread[slot] is not None:
            self._thread[slot].join(); self._thread[slot] = None
        torch.cuda.current_stream().wait_event(self._ev[slot])
        self.stats["h2d_wait_ms"] += (_time.perf_counter() - t0) * 1e3
        self._issue(t + 1)                                     # prefetch next step
        return self._buf[slot]
