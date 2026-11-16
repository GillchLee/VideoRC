"""vrc.cache_merge: which cached rows survive a merge and where they land (the layout the hooks rely on)."""
import pytest
import torch

from vrc import cache_merge as cm
from vrc.cache_io import save_region_cache
from vrc.model import GenConfig
from vrc.quant import build_quant_pair, save_qcache

CFG = GenConfig(height=32, width=64, num_frames=9, steps=4)      # token grid (3, 2, 4) -> 24 tokens
L, C = 7, 128


def _meta(cfg=CFG, point="block_out"):
    return dict(cfg=cfg.to_dict(), cache_point=point)


@pytest.fixture
def full(hs):
    """Ground truth: hidden states of all 24 tokens, [T, L, 24, C] (+ a different uncond tensor)."""
    assert hs.shape == (CFG.steps, L, CFG.num_tokens, C)
    return hs


def _save(tmp_path, name, full, idx, uncond=None, quant=None):
    idx = torch.as_tensor(idx)
    h, hu = full[:, :, idx], (uncond[:, :, idx] if uncond is not None else None)
    if quant:
        path = str(tmp_path / name / "__all__.qpt")
        qc, qcu = build_quant_pair(h, hu, *quant)
        save_qcache(path, "p", name, qc, qcu, idx, _meta())
    else:
        path = str(tmp_path / (name + ".pt"))
        save_region_cache(path, "p", name, h, idx, _meta(), hidden_uncond_tlkc=hu)
    return path


def _mask_file(tmp_path, idx):
    path = str(tmp_path / "mask.pt")
    torch.save({"indices": torch.as_tensor(idx)}, path)
    return path


# ---------------------------------------------------------------- plan
def test_first_cache_wins_and_rows_are_sorted():
    a, b = torch.tensor([9, 3, 5]), torch.tensor([4, 5, 0, 9])
    plan = cm.plan_merge([a, b], 12)
    assert plan.dropped == 2 and plan.excluded == 0 and plan.K == 5
    assert plan.masks[0].tolist() == [True] * 3 and plan.masks[1].tolist() == [True, False, True, False]
    assert plan.indices.tolist() == [0, 3, 4, 5, 9]
    pa, pb = plan.slices()
    assert plan.indices[pa].tolist() == [9, 3, 5] and plan.indices[pb].tolist() == [4, 0]     # each kept row -> its token


def test_near_tokens_are_never_frozen():
    near = torch.zeros(12, dtype=torch.bool); near[[3, 4]] = True
    plan = cm.plan_merge([torch.tensor([9, 3, 5]), torch.tensor([4, 5, 0])], 12, near)
    assert plan.excluded == 2 and plan.dropped == 1 and plan.indices.tolist() == [0, 5, 9]


def test_unsorted_plan_skips_layout():
    plan = cm.plan_merge([torch.tensor([2, 1])], 4, sort=False)
    assert plan.K == 2 and plan.indices is None


def test_duplicate_token_inside_one_cache_is_rejected():
    with pytest.raises(AssertionError):
        cm.plan_merge([torch.tensor([1, 1])], 4)


def test_near_mask_dilation(tmp_path):
    path = _mask_file(tmp_path, [1 * 8 + 0 * 4 + 1])                    # frame 1, row 0, col 1
    assert cm.near_mask(path + ":0", CFG.grid).nonzero().flatten().tolist() == [9]
    sp = cm.near_mask(path + ":1:spatial", CFG.grid).view(CFG.grid)
    assert int(sp.sum()) == 6 and sp[1, :, :3].all()                      # same frame only
    assert int(cm.near_mask(path + ":1", CFG.grid).sum()) == 18           # all three frames


# ---------------------------------------------------------------- load + merge
def test_merge_fp16_caches_streamed(tmp_path, full, hs_uncond):
    """Overlapping caches + a protected token, merged through the file-backed (mmap) path."""
    pa = _save(tmp_path, "a", full, [20, 3, 7, 11], hs_uncond)
    pb = _save(tmp_path, "b", full, [7, 0, 12, 13, 3], hs_uncond)
    m = cm.load_and_merge(f"{pa}, {pb}", CFG, L, C, exclude_near=_mask_file(tmp_path, [12]) + ":0", resident="mmap",
                          merged_dir=str(tmp_path / "_merged"), tag="t")
    assert m.indices.tolist() == [0, 3, 7, 11, 13, 20] and m.K == 6 and m.has_uncond and not m.any_quant and not m.lazy
    assert m.names == ["a", "b"] and m.cache_point == "block_out"
    assert torch.equal(m.cache, full[:, :, m.indices]) and torch.equal(m.cache_uncond, hs_uncond[:, :, m.indices])
    assert not list((tmp_path / "_merged").iterdir())                     # buffers are unlinked


def test_single_cache_is_streamed_directly(tmp_path, full):
    p = _save(tmp_path, "a", full, [1, 4, 6])
    m = cm.load_and_merge(p, CFG, L, C, resident="mmap")
    assert m.indices.tolist() == [1, 4, 6] and not m.has_uncond and torch.equal(m.cache, full[:, :, [1, 4, 6]])
    assert not cm.load_and_merge(p, CFG, L, C, resident="mmap", use_uncond=False).has_uncond


def test_lazy_view_for_stepwise_quantization(tmp_path, full, hs_uncond):
    pa, pb = _save(tmp_path, "a", full, [9, 2], hs_uncond), _save(tmp_path, "b", full, [5, 2, 1], hs_uncond)
    m = cm.load_and_merge(f"{pa},{pb}", CFG, L, C, quant="tdelta:int6_g64")
    assert m.lazy and m.indices.tolist() == [1, 2, 5, 9]
    for t in range(CFG.steps):
        assert torch.equal(m.cache[t], full[t][:, m.indices]) and torch.equal(m.cache_uncond[t], hs_uncond[t][:, m.indices])


def test_quantized_file_with_exclusion(tmp_path, full, hs_uncond):
    """A .qpt cache of all tokens with a protected region: rows of the merged view = dequantized rows of the kept tokens."""
    modes = ("tdelta:int4_g64h", "delta:int4_g64h")
    p = _save(tmp_path, "q", full, list(range(24)), hs_uncond, quant=modes)
    m = cm.load_and_merge(p, CFG, L, C, exclude_near=_mask_file(tmp_path, [9]) + ":1:spatial", quant="none")
    keep = [i for i in range(24) if i not in (8, 9, 10, 12, 13, 14)]
    assert m.any_quant and m.indices.tolist() == keep and m.load_time_s is not None
    qc, qcu = build_quant_pair(full, hs_uncond, *modes)
    for t in range(CFG.steps):
        ref_c, ref_u = qc.dequant_step(t, "cpu"), qcu.dequant_step(t, "cpu")
        assert torch.equal(m.cache.dequant_step(t, "cpu"), ref_c[:, keep]) and torch.equal(m.cache_uncond.dequant_step(t, "cpu"), ref_u[:, keep])
    with pytest.raises(AssertionError):
        cm.load_and_merge(p, CFG, L, C, quant="int8_channel")             # already quantized


def test_copy_merged_into_plain_tensor(tmp_path, full):
    """The pinned-RAM path (needs CUDA to allocate) uses the same copy routine; exercise it with an ordinary tensor."""
    pa, pb = _save(tmp_path, "a", full, [20, 3]), _save(tmp_path, "b", full, [3, 0])
    loaded = cm.load_caches(f"{pa},{pb}", CFG, L, C)
    plan = cm.plan_merge(loaded.indices, CFG.num_tokens)
    out = torch.zeros(CFG.steps, L, plan.K, C, dtype=torch.bfloat16)
    cm._copy_merged(loaded, plan, out, None, False, False, [])
    assert torch.equal(out, full[:, :, plan.indices])


def test_empty_control_and_mismatch(tmp_path, full):
    m = cm.load_and_merge("none", CFG, L, C, resident="mmap", merged_dir=str(tmp_path / "m"))
    assert m.K == 0 and m.names == ["<empty>"] and not m.has_uncond and m.cache_point == "attn1"
    p = _save(tmp_path, "a", full, [1, 2])
    with pytest.raises(AssertionError):
        cm.load_and_merge(p, GenConfig(height=32, width=64, num_frames=9, steps=5), L, C)
    with pytest.raises(AssertionError):
        cm.load_and_merge(p, GenConfig(height=32, width=64, num_frames=13, steps=4), L, C)
    ext = GenConfig(height=32, width=64, num_frames=13, steps=4, ext_from=9)     # temporal extension: cached clip is a prefix
    assert cm.load_and_merge(p, ext, L, C, resident="mmap").K == 2
