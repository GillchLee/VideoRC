"""vrc.quant: round trip, block-chunk exactness, delta chains, the online quantizer and .qpt files."""
import pytest
import torch

from vrc import quant
from vrc.quant import (DeltaQuantCache, OnlineQuantizer, QuantCache, QuantMergeView, TemporalDeltaCache,
                       build_quant_pair, load_qcache, save_qcache)

MODES = ["int8_token", "int8_channel", "int6_g64", "int4_g64", "int3_g64h", "int4_g64h", "int4_g64", "int6_g32", "int8_g64h"]
# minimum SNR (dB) of a direct round trip on the synthetic fixture; guards against silent packing / scaling bugs
MIN_SNR = {"int8_token": 30, "int8_channel": 35, "int6_g64": 25, "int4_g64": 12, "int3_g64h": 8, "int4_g64h": 15,
           "int6_g32": 25, "int8_g64h": 38}


def _all_steps(qc, T):
    return torch.stack([qc.dequant_step(t, "cpu", torch.float32) for t in range(T)])


def _snr(x, y):
    return float(-20 * torch.log10((x - y).norm() / x.norm()))


@pytest.fixture
def lchunk(monkeypatch):
    def set_(n):
        monkeypatch.setattr(quant, "_LCHUNK", n)
    return set_


@pytest.mark.parametrize("mode", MODES)
def test_round_trip_snr(hs, mode):
    qc = QuantCache(hs, mode)
    y = _all_steps(qc, hs.shape[0])
    assert y.shape == hs.shape
    assert _snr(hs.float(), y) >= MIN_SNR[mode]


@pytest.mark.parametrize("b", [2, 3, 4, 5, 6, 7, 8])
def test_bit_packing_is_lossless(b):
    q = torch.randint(0, 2 ** b, (3, 5, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(b))
    pk = quant._pack_bits(q, b)
    assert pk.shape[-1] == 64 * b // 8
    assert torch.equal(quant._unpack_bits(pk, b, 64).to(torch.uint8), q)


@pytest.mark.parametrize("mode", MODES)
def test_block_chunking_is_bit_identical(hs, mode, lchunk):
    """Scales are per (step, block), so quantizing / dequantizing in chunks of blocks must not change a single bit."""
    lchunk(0); ref = QuantCache(hs, mode); y_ref = _all_steps(ref, hs.shape[0])
    for n in (1, 3, 5):
        lchunk(n); qc = QuantCache(hs, mode)
        assert torch.equal(qc.q, ref.q) and torch.equal(qc.s, ref.s)
        assert torch.equal(_all_steps(qc, hs.shape[0]), y_ref)


def test_temporal_delta_chain(hs, lchunk):
    lchunk(0); ref = TemporalDeltaCache(hs, "int4_g64h"); y_ref = _all_steps(ref, hs.shape[0])
    assert _snr(hs.float(), y_ref) > 20
    assert torch.equal(ref.dequant_step(hs.shape[0] - 1, "cpu", torch.float32), y_ref[-1])   # same step twice
    with pytest.raises(AssertionError):
        ref.dequant_step(1, "cpu")                                                          # out of order
    lchunk(3); assert torch.equal(_all_steps(TemporalDeltaCache(hs, "int4_g64h"), hs.shape[0]), y_ref)


def test_uncond_delta_cache(hs, hs_uncond, lchunk):
    lchunk(0); qc, qcu = build_quant_pair(hs, hs_uncond, "tdelta:int4_g64h", "delta:int4_g64h")
    assert isinstance(qc, TemporalDeltaCache) and isinstance(qcu, DeltaQuantCache)
    T = hs.shape[0]
    y_ref = torch.stack([(qc.dequant_step(t, "cpu"), qcu.dequant_step(t, "cpu", torch.float32))[1] for t in range(T)])
    assert _snr(hs_uncond.float(), y_ref) > 20
    lchunk(2); qc2, qcu2 = build_quant_pair(hs, hs_uncond, "tdelta:int4_g64h", "delta:int4_g64h")
    y = torch.stack([(qc2.dequant_step(t, "cpu"), qcu2.dequant_step(t, "cpu", torch.float32))[1] for t in range(T)])
    assert torch.equal(y, y_ref)


@pytest.mark.parametrize("n", [0, 3])
def test_online_quantizer_matches_offline(hs, hs_uncond, tmp_path, lchunk, n):
    """Quantizing during recording (one step buffer at a time) must give the same cache as quantizing afterwards."""
    lchunk(n)
    T, L, K, C = hs.shape
    onq = OnlineQuantizer(L, K, C, T, "tdelta:int3_g64h", "delta:int3_g64h", spill_dir=str(tmp_path / "steps"), device="cpu")
    for t in range(T):
        onq.buf["cond"].copy_(hs[t]); onq.buf["uncond"].copy_(hs_uncond[t])
        onq.step(t)
    qc, qcu = onq.finish()
    rc, rcu = build_quant_pair(hs, hs_uncond, "tdelta:int3_g64h", "delta:int3_g64h")
    for t in range(T):
        assert torch.equal(qc.dequant_step(t, "cpu", torch.float32), rc.dequant_step(t, "cpu", torch.float32))
        assert torch.equal(qcu.dequant_step(t, "cpu", torch.float32), rcu.dequant_step(t, "cpu", torch.float32))


@pytest.mark.parametrize("spill", [False, True])
def test_qpt_file_round_trip(hs, hs_uncond, tmp_path, spill):
    path = str(tmp_path / "c" / "__all__.qpt")
    qc, qcu = build_quant_pair(hs, hs_uncond, "tdelta:int4_g64h", "delta:int4_g64h", spill_dir=(path + ".steps" if spill else None))
    T, K = hs.shape[0], hs.shape[2]
    ref = [(qc.dequant_step(t, "cpu"), qcu.dequant_step(t, "cpu")) for t in range(T)]
    idx = torch.arange(K) * 3
    size = save_qcache(path, "a prompt", "__all__", qc, qcu, idx, dict(cfg=dict(steps=T)))
    assert size > 0
    lc, lcu, lidx, d = load_qcache(path)
    assert torch.equal(lidx, idx) and d["prompt"] == "a prompt" and d["meta"]["quant"] == "tdelta:int4_g64h"
    assert d["meta"]["region_len"] == K and tuple(lc.shape) == tuple(hs.shape)
    for t in range(T):
        assert torch.equal(lc.dequant_step(t, "cpu"), ref[t][0]) and torch.equal(lcu.dequant_step(t, "cpu"), ref[t][1])


def test_merge_view_places_rows_in_token_order(hs):
    """Two sources with interleaved token indices; a masked-out row is dropped. Row i of the view = i-th smallest token."""
    T, L, K, C = hs.shape
    a, b = hs[:, :, :10], hs[:, :, 10:]
    idx_a, idx_b = torch.arange(10) * 2 + 1, torch.arange(K - 10) * 2          # odd / even tokens
    mask_a, mask_b = torch.ones(10, dtype=torch.bool), torch.ones(K - 10, dtype=torch.bool); mask_b[3] = False
    cat = torch.cat([idx_a[mask_a], idx_b[mask_b]]); ridx, order = torch.sort(cat)
    dest = torch.empty_like(order); dest[order] = torch.arange(cat.numel())
    view = QuantMergeView([(QuantCache(a, "int8_channel"), mask_a, dest[:10]), (b, mask_b, dest[10:])], cat.numel(), L, C)
    out = view.dequant_step(1, "cpu", torch.float32)
    truth = torch.cat([a[1], b[1][:, mask_b]], 1).float()[:, order]
    assert out.shape == (L, K - 1, C)
    even = (ridx % 2 == 0)
    assert torch.equal(out[:, even], truth[:, even])                         # fp16 source: exact
    assert _snr(truth[:, ~even], out[:, ~even]) > 35                         # int8 source: close
