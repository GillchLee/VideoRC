"""vrc.cache_io: region cache files, file-backed buffers and the lazy merged view."""
import os

import torch

from vrc.cache_io import BufferFlusher, LazyMerge, file_backed_buffer, flush_buffer, load_region_cache, save_region_cache


def test_region_cache_round_trip(hs, hs_uncond, tmp_path):
    T, L, K, C = hs.shape
    path = str(tmp_path / "r" / "cat.pt")
    idx = torch.arange(K) + 5
    size = save_region_cache(path, "p", "cat", hs, idx, dict(cfg={}), hidden_uncond_tlkc=hs_uncond)
    assert size == os.path.getsize(path) + os.path.getsize(path + ".uncond")
    h, i, d = load_region_cache(path, L)
    assert torch.equal(h, hs) and torch.equal(i, idx) and torch.equal(d["hidden_uncond"], hs_uncond)
    assert d["meta"]["num_steps"] == T and d["meta"]["num_layers"] == L and d["meta"]["hidden_dim"] == C
    os.remove(path + ".uncond")
    assert load_region_cache(path, L)[2]["hidden_uncond"] is None


def test_file_backed_buffer_survives_unlink_and_flush(tmp_path):
    path = str(tmp_path / "buf.bin")
    buf = file_backed_buffer(path, (2, 3, 4, 8))
    os.unlink(path)
    x = torch.randn(2, 3, 4, 8).to(torch.bfloat16)
    buf.copy_(x)
    assert flush_buffer(buf)                       # written back, pages dropped, re-faulted from the (unlinked) file
    assert torch.equal(buf, x)
    fl = BufferFlusher([buf, None]); fl(); fl.finish()
    assert torch.equal(buf, x) and not flush_buffer(x)


def test_lazy_merge_orders_rows_by_token(hs, tmp_path):
    """Sources must be mmap'ed FILES: LazyMerge drops their pages after each step (madvise(DONTNEED) re-faults
    file-backed pages from disk, but would zero ordinary heap tensors)."""
    T, L, K, C = hs.shape
    idx_a, idx_b = torch.arange(10) * 2 + 1, torch.arange(K - 10) * 2
    pa, pb = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    save_region_cache(pa, "p", "a", hs[:, :, :10], idx_a, {}); save_region_cache(pb, "p", "b", hs[:, :, 10:], idx_b, {})
    a, b = load_region_cache(pa, L)[0], load_region_cache(pb, L)[0]
    mask_a, mask_b = torch.ones(10, dtype=torch.bool), torch.ones(K - 10, dtype=torch.bool); mask_a[0] = False
    cat = torch.cat([idx_a[mask_a], idx_b[mask_b]]); _, order = torch.sort(cat)
    dest = torch.empty_like(order); dest[order] = torch.arange(cat.numel())
    lm = LazyMerge([a, b], [mask_a, mask_b], dest, paths=[pa, pb])
    assert lm.shape == (T, L, K - 1, C) and len(lm) == T
    truth = torch.cat([hs[2][:, :10][:, mask_a], hs[2][:, 10:][:, mask_b]], 1)[:, order]
    assert torch.equal(lm[2], truth) and torch.equal(lm[2], truth)        # second read: pages re-faulted from the files
