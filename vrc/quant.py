"""Storage quantization for region caches [T, L, K, C] (bf16) -> int8 / int4 with per-(step,block) scales.

Granularities
  int8_token   : per token absmax scale   (scale [T, L, K, 1])
  int8_channel : per channel absmax scale (scale [T, L, 1, C])   -- robust to DiT outlier channels
  int4_g64     : per token, per group of 64 channels absmax, 4-bit packed two per byte (scale [T, L, K, C/64])
Dequantization happens per step on the device, so the resident cache is the quantized one.
"""
import os
import torch


FUSED_DQ = False        # set True (04_reuse --fused_dequant 1) to run the int6 unpack+scale through torch.compile (one fused kernel)
_dq_int6_compiled = None


def _dq_int6_eager(q, s, cs, group, dtype):
    L, K, C3 = q.shape
    b = q.view(L, K, C3 // 3, 3).to(torch.int16)
    q0 = b[..., 0] & 0x3F
    q1 = ((b[..., 0] >> 6) | (b[..., 1] << 2)) & 0x3F
    q2 = ((b[..., 1] >> 4) | (b[..., 2] << 4)) & 0x3F
    q3 = (b[..., 2] >> 2) & 0x3F
    x = (torch.stack([q0, q1, q2, q3], -1).view(L, K, C3 // 3 * 4).float() - 32)
    C = x.shape[-1]
    x = x.view(L, K, C // group, group) * s.float().unsqueeze(-1)
    return (x.view(L, K, C) * cs.float()).to(dtype)


def dq_int6(q, s, cs, group, dtype):
    global _dq_int6_compiled
    if FUSED_DQ and q.is_cuda:
        if _dq_int6_compiled is None:
            _dq_int6_compiled = torch.compile(_dq_int6_eager, dynamic=True)
        return _dq_int6_compiled(q, s, cs, group, dtype)
    return _dq_int6_eager(q, s, cs, group, dtype)


# ---- generic low-bit modes: "int{b}_g{G}[h]"  (b in 2..8, G | C, optional trailing 'h' = Hadamard rotation per group) ----
_GENERIC_RE = __import__("re").compile(r"^int([2-8])_g(\d+)(h?)$")
# quantize / dequantize a step in chunks of this many transformer blocks (L axis): the bit-packing uses int64 workspaces
# (8 B/value), so a whole 161f step (30 x 64k x 1536) would need ~100 GB of temporaries. Per-block scales make chunking exact.
_LCHUNK = int(os.environ.get("VRC_QUANT_LCHUNK", "5"))
_HAD = {}

def _hadamard(n, device, dtype=torch.float32):
    key = (n, str(device), dtype)
    if key not in _HAD:
        assert n & (n - 1) == 0, "Hadamard group must be a power of two"
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HAD[key] = (h / n ** 0.5).to(device=device, dtype=dtype)
    return _HAD[key]

def _pack_bits(q, b):
    """q uint8 [..., C] with values < 2^b -> packed uint8 [..., C*b/8]. n = lcm(b,8)/b values per m = lcm(b,8)/8 bytes."""
    import math
    lcm = b * 8 // math.gcd(b, 8); n, m = lcm // b, lcm // 8
    C = q.shape[-1]; assert C % n == 0
    w = torch.zeros(q.shape[:-1] + (C // n,), dtype=torch.int64, device=q.device)
    qg = q.view(q.shape[:-1] + (C // n, n)).to(torch.int64)
    for i in range(n):
        w |= qg[..., i] << (b * i)
    out = torch.stack([(w >> (8 * j)) & 0xFF for j in range(m)], -1).to(torch.uint8)
    return out.reshape(q.shape[:-1] + (C // n * m,))

def _unpack_bits(pk, b, C):
    import math
    lcm = b * 8 // math.gcd(b, 8); n, m = lcm // b, lcm // 8
    pg = pk.view(pk.shape[:-1] + (C // n, m)).to(torch.int64)
    w = torch.zeros(pk.shape[:-1] + (C // n,), dtype=torch.int64, device=pk.device)
    for j in range(m):
        w |= pg[..., j] << (8 * j)
    mask = (1 << b) - 1
    q = torch.stack([(w >> (b * i)) & mask for i in range(n)], -1)
    return q.reshape(pk.shape[:-1] + (C,))


class QuantCache:
    def __init__(self, hs, mode="int8_channel", group=64, lchunk=None):
        self.mode, self.group = mode, group
        T, L, K, C = hs.shape
        self.shape = (T, L, K, C)
        lc = _LCHUNK if lchunk is None else lchunk
        if lc and L > lc:                      # chunk over blocks (all scales are per-(step, block)): identical result, 1/ceil(L/lc) temporaries
            self._cat_parts([QuantCache(hs[:, l:l + lc], mode, group, lchunk=0) for l in range(0, L, lc)])
            return
        x = hs.float()
        if mode == "int8_token":
            s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
            self.q = torch.round(x / s).clamp(-127, 127).to(torch.int8)
            self.s = s.to(torch.float16)
        elif mode == "int8_channel":
            s = x.abs().amax(2, keepdim=True).clamp_min(1e-8) / 127.0
            self.q = torch.round(x / s).clamp(-127, 127).to(torch.int8)
            self.s = s.to(torch.float16)
        elif mode == "int6_g64":
            # per-(step, block) channel pre-scale (SmoothQuant-style, removes channel outliers) then 6-bit group-64,
            # packed 4 values -> 3 bytes. Our CPU study: plain/smoothed int4 <= 30 dB on Wan attn1 states, int6 36-43 dB.
            assert C % group == 0 and group % 4 == 0
            self.cs = x.abs().amax(2, keepdim=True).clamp_min(1e-8)              # [T, L, 1, C]
            xs = x / self.cs
            xg = xs.view(T, L, K, C // group, group)
            s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 31.0
            q = (torch.round(xg / s).clamp(-32, 31).to(torch.int16) + 32).view(T, L, K, C).to(torch.uint8)   # 0..63
            q4 = q.view(T, L, K, C // 4, 4)
            b0 = (q4[..., 0] | (q4[..., 1] << 6)) & 0xFF
            b1 = ((q4[..., 1] >> 2) | (q4[..., 2] << 4)) & 0xFF
            b2 = ((q4[..., 2] >> 4) | (q4[..., 3] << 2)) & 0xFF
            self.q = torch.stack([b0, b1, b2], -1).reshape(T, L, K, C // 4 * 3).to(torch.uint8)   # [T, L, K, 3C/4]
            self.s = s.squeeze(-1).to(torch.float16)                                             # [T, L, K, C/group]
            self.cs = self.cs.to(torch.float16)
        elif mode == "int4_g64":
            assert C % group == 0
            xg = x.view(T, L, K, C // group, group)
            s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 7.0
            q = torch.round(xg / s).clamp(-8, 7).to(torch.int8) + 8            # 0..15
            q = q.view(T, L, K, C)
            self.q = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)      # [T, L, K, C/2]
            self.s = s.squeeze(-1).to(torch.float16)                            # [T, L, K, C/group]
        elif _GENERIC_RE.match(mode):
            b, g, had = _GENERIC_RE.match(mode).groups(); b, g = int(b), int(g); self.group = group = g
            assert C % g == 0
            self.cs = x.abs().amax(2, keepdim=True).clamp_min(1e-8)              # per-(step, block) channel pre-scale
            xg = (x / self.cs).view(T, L, K, C // g, g)
            if had:
                xg = xg @ _hadamard(g, xg.device)
            qmax = 2 ** (b - 1) - 1
            s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
            q = (torch.round(xg / s).clamp(-qmax - 1, qmax) + qmax + 1).to(torch.uint8).view(T, L, K, C)
            self.q = _pack_bits(q, b)                                                # [T, L, K, C*b/8]
            self.s = s.squeeze(-1).to(torch.float16); self.cs = self.cs.to(torch.float16)
            self.bits, self.had = b, bool(had)
        else:
            raise ValueError(mode)
        del x

    def _cat_parts(self, parts):
        """Concatenate per-block-chunk QuantCaches (same step range) along the block axis."""
        p0 = parts[0]
        self.mode, self.group = p0.mode, p0.group
        for a in ("bits", "had"):
            if hasattr(p0, a):
                setattr(self, a, getattr(p0, a))
        self.q = torch.cat([p.q for p in parts], 1); self.s = torch.cat([p.s for p in parts], 1)
        if hasattr(p0, "cs"):
            self.cs = torch.cat([p.cs for p in parts], 1)
        self.shape = (p0.shape[0], sum(p.shape[1] for p in parts)) + tuple(p0.shape[2:])
        return self

    @classmethod
    def cat_L(cls, parts):
        return cls.__new__(cls)._cat_parts(parts)

    def nbytes(self):
        n = self.q.numel() * self.q.element_size() + self.s.numel() * self.s.element_size()
        return n + (self.cs.numel() * 2 if hasattr(self, "cs") else 0)

    def state(self):
        if getattr(self, "file", None):
            return dict(kind="QuantCache", file=self.file)
        d = dict(kind="QuantCache", mode=self.mode, group=self.group, shape=self.shape, q=self.q.cpu(), s=self.s.cpu())
        if hasattr(self, "cs"):
            d["cs"] = self.cs.cpu()
        return d

    @classmethod
    def from_state(cls, d):
        if "file" in d:                      # spilled step: tensors live in their own file, mmap'ed on demand
            dd = torch.load(d["file"], map_location="cpu", mmap=True)
            o = cls.from_state(dd); o.file = d["file"]; return o
        o = cls.__new__(cls)
        o.mode, o.group, o.shape, o.q, o.s = d["mode"], d["group"], tuple(d["shape"]), d["q"], d["s"]
        if "cs" in d:
            o.cs = d["cs"]
        return o

    def spill(self, path):
        """Write this (single-step) quantized block to `path` and re-open it mmap'ed: RAM footprint -> ~0 (page cache)."""
        torch.save(self.state(), path)
        dd = torch.load(path, map_location="cpu", mmap=True)
        self.q, self.s = dd["q"], dd["s"]
        if "cs" in dd:
            self.cs = dd["cs"]
        self.file = path
        return self

    def prefetch(self):
        """Touch the pages of an mmap'ed step so the next dequant_step does not stall on disk."""
        for t_ in (self.q, self.s, getattr(self, "cs", None)):
            if t_ is not None and t_.device.type == "cpu" and not t_.is_pinned():   # only mmap'ed (pageable) tensors
                flat = t_.contiguous().view(-1).view(torch.uint8) if t_.dtype == torch.uint8 else t_.contiguous().view(-1).view(torch.uint8)
                flat[::4096].sum()                                               # one byte per page -> page-in, ~no compute

    def to(self, device, pin=False):
        if pin and device == "cpu":
            self.q, self.s = self.q.pin_memory(), self.s.pin_memory()
        else:
            self.q, self.s = self.q.to(device), self.s.to(device)
        if hasattr(self, "cs"):
            self.cs = self.cs.pin_memory() if (pin and device == "cpu") else self.cs.to(device)
        return self

    def dequant_step(self, t, device, dtype=torch.bfloat16):
        q, s = self.q[t].to(device, non_blocking=True), self.s[t].to(device, non_blocking=True)
        cs = self.cs[t].to(device, non_blocking=True) if hasattr(self, "cs") else None
        L = q.shape[0]
        if not _LCHUNK or L <= _LCHUNK:
            return self._dq(q, s, cs, dtype)
        out = torch.empty(L, q.shape[1], self.shape[-1], dtype=dtype, device=device)
        for l in range(0, L, _LCHUNK):          # per-block scales -> chunking over blocks is exact; bounds the int64 unpack workspace
            out[l:l + _LCHUNK] = self._dq(q[l:l + _LCHUNK], s[l:l + _LCHUNK], None if cs is None else cs[l:l + _LCHUNK], dtype)
        return out

    def dequant_add(self, t, base, dtype=torch.bfloat16):
        """(base + dequant(step t)).to(dtype) in block chunks: never materializes the full fp32 delta or sum."""
        device = base.device
        q, s = self.q[t].to(device, non_blocking=True), self.s[t].to(device, non_blocking=True)
        cs = self.cs[t].to(device, non_blocking=True) if hasattr(self, "cs") else None
        L = q.shape[0]; lc = _LCHUNK or L
        out = torch.empty(L, q.shape[1], self.shape[-1], dtype=dtype, device=device)
        for l in range(0, L, lc):
            out[l:l + lc] = base[l:l + lc] + self._dq(q[l:l + lc], s[l:l + lc], None if cs is None else cs[l:l + lc], torch.float32)
        return out

    def _dq(self, q, s, cs, dtype):
        """Dequantize one step's [l, K, *] slices (l blocks) -> [l, K, C]."""
        if self.mode == "int6_g64":
            return dq_int6(q, s, cs, self.group, dtype)
        if self.mode == "int4_g64":
            lo, hi = (q & 0x0F).to(torch.int16) - 8, (q >> 4).to(torch.int16) - 8
            L, K, C2 = q.shape
            x = torch.empty(L, K, C2 * 2, dtype=torch.float32, device=q.device)
            x[..., 0::2], x[..., 1::2] = lo.float(), hi.float()
            x = x.view(L, K, C2 * 2 // self.group, self.group) * s.float().unsqueeze(-1)
            return x.view(L, K, C2 * 2).to(dtype)
        m = _GENERIC_RE.match(self.mode)
        if m:
            b, g, had = int(m.group(1)), int(m.group(2)), bool(m.group(3))
            L, K, _ = q.shape; C = self.shape[-1]
            x = (_unpack_bits(q, b, C).float() - 2 ** (b - 1)).view(L, K, C // g, g) * s.float().unsqueeze(-1)
            if had:
                x = x @ _hadamard(g, x.device)
            return (x.view(L, K, C) * cs.float()).to(dtype)
        return (q.float() * s.float()).to(dtype)

    def recon_error(self, hs, steps=(0,)):
        """relative L2 error and SNR(dB) of dequantized vs original for a few steps."""
        out = {}
        for t in steps:
            x = hs[t].float()
            y = self.dequant_step(t, x.device, torch.float32)
            err = (x - y).norm() / x.norm()
            out[int(t)] = dict(rel_l2=float(err), snr_db=float(-20 * torch.log10(err.clamp_min(1e-12))))
        return out


class DeltaQuantCache:
    """Per-branch uncond cache stored as a quantized DELTA from the cond cache: uncond[t] = cond[t] + dq(delta[t]).
    `base` is the cond source (QuantCache / TemporalDeltaCache or a step-indexable [T, L, K, C] source);
    `delta_mode` is any QuantCache mode. Quantized step by step (one [L, K, C] delta in RAM at a time)."""

    def __init__(self, base, cache_uncond, cache_cond, delta_mode="int8_channel", device="cpu", spill_dir=None):
        self.base, self.mode = base, "delta:" + delta_mode
        T = cache_cond.shape[0]
        self.steps = []
        for t in range(T):                                   # step-wise: never materializes the full delta
            d = (cache_uncond[t].to(device).float() - cache_cond[t].to(device).float()).to(torch.bfloat16)
            q = QuantCache(d[None], delta_mode).to("cpu")
            if spill_dir:
                os.makedirs(spill_dir, exist_ok=True); q.spill(os.path.join(spill_dir, f"u{t:03d}.pt"))
            self.steps.append(q)
            del d
        self.shape = (T,) + tuple(self.steps[0].shape[1:])

    def state(self):
        return dict(kind="DeltaQuantCache", mode=self.mode, shape=self.shape, steps=[q.state() for q in self.steps])

    @classmethod
    def from_state(cls, d, base):
        o = cls.__new__(cls)
        o.base, o.mode, o.shape = base, d["mode"], tuple(d["shape"])
        o.steps = [QuantCache.from_state(x) for x in d["steps"]]
        return o

    def nbytes(self):
        return sum(q.nbytes() for q in self.steps)   # delta only (the base is accounted separately)

    def prefetch(self, t):
        if 0 <= t < len(self.steps):
            self.steps[t].prefetch()
        if hasattr(self.base, "prefetch"):
            self.base.prefetch(t)

    def to(self, device, pin=False):
        for q in self.steps:
            q.to(device, pin)
        return self

    def dequant_step(self, t, device, dtype=torch.bfloat16):
        b = self.base.dequant_step(t, device, torch.float32) if hasattr(self.base, "dequant_step") else self.base[t].to(device).float()
        return self.steps[t].dequant_add(0, b, dtype)      # chunked (base + delta): no full fp32 delta / sum temporaries

    def recon_error(self, hs_uncond, steps=(0,)):
        out = {}
        for t in range(max(steps) + 1):        # sequential: the base may be a temporal-delta chain
            y = self.dequant_step(t, hs_uncond.device, torch.float32)
            if t in steps:
                x = hs_uncond[t].float(); err = (x - y).norm() / x.norm()
                out[int(t)] = dict(rel_l2=float(err), snr_db=float(-20 * torch.log10(err.clamp_min(1e-12))))
        return out


class TemporalDeltaCache:
    """Cond cache stored as a chain of quantized STEP deltas: x̂_0 = dq(int8ch(x_0)), x̂_t = x̂_{t-1} + dq(q(x_t − x̂_{t-1})).
    Decoding is sequential in t (the diffusion loop is), so `dequant_step` must be called with t = 0, 1, 2, ... per pass;
    t == 0 resets the chain. CPU study on Wan2.1 attn1 states: int6 deltas 50-62 dB at 2.67x, int8 60-70 dB at 2.0x."""

    def __init__(self, hs, delta_mode="int6_g64", device="cpu", spill_dir=None):
        self.mode = "tdelta:" + delta_mode
        T = hs.shape[0]
        self.shape = tuple(hs.shape)
        self.steps = []
        xhat = None
        for t in range(T):
            x = hs[t].to(device).float()
            if t == 0:
                q = QuantCache(x[None].to(torch.bfloat16), "int8_channel")
                xhat = q.dequant_step(0, device, torch.float32)
            else:
                q = QuantCache((x - xhat)[None].to(torch.bfloat16), delta_mode)
                xhat = xhat + q.dequant_step(0, device, torch.float32)
            q = q.to("cpu")
            if spill_dir:
                os.makedirs(spill_dir, exist_ok=True); q.spill(os.path.join(spill_dir, f"c{t:03d}.pt"))
            self.steps.append(q)
            del x
        self._xhat, self._t = None, -1

    def state(self):
        return dict(kind="TemporalDeltaCache", mode=self.mode, shape=self.shape, steps=[q.state() for q in self.steps])

    def prefetch(self, t):
        if 0 <= t < len(self.steps):
            self.steps[t].prefetch()

    @classmethod
    def from_state(cls, d):
        o = cls.__new__(cls)
        o.mode, o.shape = d["mode"], tuple(d["shape"])
        o.steps = [QuantCache.from_state(x) for x in d["steps"]]
        o._xhat, o._t = None, -1
        return o

    def nbytes(self):
        return sum(q.nbytes() for q in self.steps)

    def to(self, device, pin=False):
        for q in self.steps:
            q.to(device, pin)
        return self

    def dequant_step(self, t, device, dtype=torch.bfloat16):
        if t == self._t:                       # same step asked again (e.g. cond provider, then the uncond delta on top)
            return self._xhat.to(dtype)
        if t == 0:
            self._xhat = self.steps[0].dequant_step(0, device, torch.float32); self._t = 0
        else:
            assert t == self._t + 1, f"temporal-delta cache must be decoded sequentially (got t={t} after {self._t})"
            self._xhat = self._xhat + self.steps[t].dequant_step(0, device, torch.float32); self._t = t
        return self._xhat.to(dtype)

    def recon_error(self, hs, steps=(0,)):
        out = {}
        xhat = None
        for t in range(max(steps) + 1):
            xhat = self.dequant_step(t, hs.device, torch.float32)
            if t in steps:
                x = hs[t].float(); err = (x - xhat).norm() / x.norm()
                out[int(t)] = dict(rel_l2=float(err), snr_db=float(-20 * torch.log10(err.clamp_min(1e-12))))
        self._t = -1
        return out


# ---------------------------------------------------------------------------------------------------------------
# Quantized cache FILES (.qpt): built once (03 build / 04 --record_out), loaded directly at reuse time (no load-time
# quantization), merged on the device step by step (QuantMergeView) so overlays / exclusions work like fp16 caches.
# ---------------------------------------------------------------------------------------------------------------

def build_quant_pair(hs, hsu, cond_mode="tdelta:int6_g64", uncond_mode="delta:int6_g64", device="cpu", spill_dir=None):
    """hs / hsu: step-indexable [T, L, K, C] sources (tensor, file-backed, LazyMerge). Returns (qc, qcu-or-None).
    spill_dir: write each quantized step to its own file as it is produced (RAM-independent of the cache size)."""
    if cond_mode.startswith("tdelta:"):
        qc = TemporalDeltaCache(hs, cond_mode.split(":", 1)[1], device=device, spill_dir=spill_dir)
    else:
        qc = QuantCache(hs, cond_mode)
    qcu = None
    if hsu is not None:
        if uncond_mode.startswith("delta:"):
            qcu = DeltaQuantCache(qc, hsu, hs, uncond_mode.split(":", 1)[1], device=device, spill_dir=spill_dir)
        else:
            qcu = QuantCache(hsu, uncond_mode)
    return qc, qcu


def save_qcache(path, prompt, region_name, qc, qcu, indices, meta):
    T, L, K, C = qc.shape
    d = {"prompt": prompt, "region_name": region_name, "indices": indices.cpu().long(), "cond": qc.state(),
         "uncond": (qcu.state() if qcu is not None else None),
         "meta": dict(meta, num_steps=T, num_layers=L, region_len=K, hidden_dim=C, quant=qc.mode, quant_uncond=(qcu.mode if qcu is not None else None),
                      nbytes_cond=qc.nbytes(), nbytes_uncond=(qcu.nbytes() if qcu is not None else 0))}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    base = os.path.dirname(os.path.abspath(path)); total = 0
    def _rel(st):
        nonlocal total
        if isinstance(st, dict):
            if "file" in st:
                total += os.path.getsize(st["file"]); st["file"] = os.path.relpath(st["file"], base)
            for v in st.values():
                _rel(v)
        elif isinstance(st, list):
            for v in st:
                _rel(v)
    _rel(d["cond"]); _rel(d["uncond"])
    torch.save(d, path)
    return os.path.getsize(path) + total


def _from_state(d, base=None):
    k = d["kind"]
    if k == "QuantCache":
        return QuantCache.from_state(d)
    if k == "TemporalDeltaCache":
        return TemporalDeltaCache.from_state(d)
    if k == "DeltaQuantCache":
        return DeltaQuantCache.from_state(d, base)
    raise ValueError(k)


def load_qcache(path):
    d = torch.load(path, map_location="cpu", mmap=True)
    base = os.path.dirname(os.path.abspath(path))
    def _abs(st):
        if isinstance(st, dict):
            if "file" in st and not os.path.isabs(st["file"]):
                st["file"] = os.path.join(base, st["file"])
            for v in st.values():
                _abs(v)
        elif isinstance(st, list):
            for v in st:
                _abs(v)
    _abs(d["cond"]); _abs(d["uncond"])
    qc = _from_state(d["cond"])
    qcu = _from_state(d["uncond"], base=qc) if d["uncond"] is not None else None
    return qc, qcu, d["indices"], d


class QuantMergeView:
    """Device-side step-wise merge of several step sources into one [L, K_total, C] (rows in ascending token order).
    parts: list of (src, row_mask, dest_pos). src: anything with dequant_step(t, device, dtype) or step-indexable CPU tensor."""
    def __init__(self, parts, K_total, L, C):
        self.parts, self.K, self.L, self.C = parts, K_total, L, C
        self.T = int(parts[0][0].shape[0])
        self.shape = (self.T, L, K_total, C)
        self.mode = "+".join((p[0].mode if hasattr(p[0], "dequant_step") else "fp16") for p in parts)   # Tensor.mode is a method

    def numel(self):
        return self.T * self.L * self.K * self.C

    def nbytes(self):
        return sum((p[0].nbytes() if hasattr(p[0], "nbytes") else p[0].numel() * 2) for p in self.parts)

    def to(self, device, pin=False):
        for src, _, _ in self.parts:
            if hasattr(src, "to") and hasattr(src, "dequant_step"):
                src.to(device, pin)
        return self

    def prefetch(self, t):
        for src, _, _ in self.parts:
            if hasattr(src, "prefetch"):
                src.prefetch(t)

    def dequant_step(self, t, device, dtype=torch.bfloat16):
        out = torch.empty(self.L, self.K, self.C, dtype=dtype, device=device)
        for src, m, pos in self.parts:
            x = src.dequant_step(t, device, dtype) if hasattr(src, "dequant_step") else src[t].to(device, non_blocking=True).to(dtype)
            out.index_copy_(1, pos.to(device), x[:, m.to(device), :])
        return out


class OnlineQuantizer:
    """Quantize a per-branch cache WHILE it is being recorded: one [L, K, C] GPU step buffer per branch is filled by the
    hooks; at every step change (RCState.on_step) the finished step is quantized on the device and spilled to disk.
    No fp16 cache is ever written (turn-1 build: no 2x-cache disk round trip). Produces the same .qpt as build_quant_pair."""
    def __init__(self, L, K, C, T, cond_mode="tdelta:int6_g64", uncond_mode="delta:int6_g64", spill_dir=None, device="cuda", uncond=True):
        assert cond_mode.startswith("tdelta:") and uncond_mode.startswith("delta:"), "online path supports tdelta + delta modes"
        self.cm, self.um, self.dir, self.dev, self.T = cond_mode.split(":", 1)[1], uncond_mode.split(":", 1)[1], spill_dir, device, T
        self.buf = {"cond": torch.empty(L, K, C, dtype=torch.bfloat16, device=device)}
        if uncond:
            self.buf["uncond"] = torch.empty(L, K, C, dtype=torch.bfloat16, device=device)
        self.shape = (T, L, K, C)
        self.steps_c, self.steps_u, self._xhat, self._t, self.quant_s = [], [], None, -1, 0.0
        if spill_dir:
            os.makedirs(spill_dir, exist_ok=True)

    def step(self, t):
        """Quantize the buffers of step t (must be called in order t = 0, 1, ...)."""
        import time
        assert t == self._t + 1, (t, self._t)
        t0 = time.time()
        bc = self.buf["cond"]; L = bc.shape[0]; lc = _LCHUNK or L
        if t == 0:
            self._xhat = torch.empty(bc.shape, dtype=torch.float32, device=bc.device)
        pc, pu = [], []
        for l in range(0, L, lc):               # block chunks: the per-step temporaries (float copies, int64 packing) stay ~lc/L of a full step
            x = bc[l:l + lc].float()
            if t == 0:
                qc = QuantCache(x[None].to(torch.bfloat16), "int8_channel", lchunk=0); self._xhat[l:l + lc] = qc.dequant_step(0, self.dev, torch.float32)
            else:
                qc = QuantCache((x - self._xhat[l:l + lc])[None].to(torch.bfloat16), self.cm, lchunk=0); self._xhat[l:l + lc] += qc.dequant_step(0, self.dev, torch.float32)
            pc.append(qc.to("cpu"))
            if "uncond" in self.buf:
                d = (self.buf["uncond"][l:l + lc].float() - x).to(torch.bfloat16)
                pu.append(QuantCache(d[None], self.um, lchunk=0).to("cpu")); del d
            del x
        q = QuantCache.cat_L(pc)
        if self.dir:
            q.spill(os.path.join(self.dir, f"c{t:03d}.pt"))
        self.steps_c.append(q)
        if pu:
            qu = QuantCache.cat_L(pu)
            if self.dir:
                qu.spill(os.path.join(self.dir, f"u{t:03d}.pt"))
            self.steps_u.append(qu)
        if bc.is_cuda:
            torch.cuda.synchronize()
        self.quant_s += time.time() - t0; self._t = t

    def finish(self):
        """Quantize the last step and return (qc, qcu) objects equivalent to build_quant_pair's."""
        if self._t < self.T - 1:
            self.step(self._t + 1)
        assert self._t == self.T - 1, (self._t, self.T)
        qc = TemporalDeltaCache.__new__(TemporalDeltaCache)
        qc.mode, qc.shape, qc.steps, qc._xhat, qc._t = "tdelta:" + self.cm, self.shape, self.steps_c, None, -1
        qcu = None
        if self.steps_u:
            qcu = DeltaQuantCache.__new__(DeltaQuantCache)
            qcu.base, qcu.mode, qcu.shape, qcu.steps = qc, "delta:" + self.um, self.shape, self.steps_u
        self._xhat = None; self.buf = {}
        return qc, qcu
