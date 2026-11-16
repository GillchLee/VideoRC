"""Lossless entropy-coding headroom of the stored .qpt cache: compress a few per-step files (int8 anchor, int6 deltas)
with zlib/lzma and report ratios (KVTC/CacheGen-style storage coding). CPU only."""
import sys, zlib, lzma, time, os, torch
d = sys.argv[1]; files = sorted(os.listdir(d))
pick = [f for f in files if f.startswith("c")][:1] + [f for f in files if f.startswith("c")][1:30:7] + [f for f in files if f.startswith("u")][:1] + [f for f in files if f.startswith("u")][1:30:7]
for f in pick:
    o = torch.load(os.path.join(d, f), map_location="cpu", weights_only=False)
    raw = b"".join(v.contiguous().view(torch.uint8).numpy().tobytes() for k, v in o.items() if hasattr(v, "numel") and v.numel() > 1000)
    t0 = time.time(); z = len(zlib.compress(raw, 6)); tz = time.time() - t0
    sub = raw[: 64 << 20]; t0 = time.time(); x = len(lzma.compress(sub, preset=3)); tx = time.time() - t0
    print(f"{f}: mode={o.get('mode')} raw={len(raw)/1e6:.0f} MB zlib6 ratio={len(raw)/z:.3f} ({tz:.1f}s) lzma3(first 64MB) ratio={len(sub)/x:.3f} ({tx:.1f}s)", flush=True)
