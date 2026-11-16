"""vrc.reuse: option parsing, recording a turn's cache, evaluation geometry (CPU parts)."""
import types

import numpy as np
import torch

from vrc import reuse
from vrc.cache_io import load_region_cache
from vrc.model import GenConfig


def test_step_ranges():
    assert reuse.parse_range("all") is None and reuse.parse_range("2-4") == {2, 3, 4}
    assert reuse.interp_step_set("odd", 8) == {1, 3, 5}
    assert reuse.interp_step_set("mod3", 8) == {1, 2, 4, 5}
    assert reuse.interp_step_set("1-2", 8) == {1, 2}


def _state():
    return types.SimpleNamespace(record_buffer=None, record_buffer_uncond=None, record_indices=0, record_branches=None,
                                 record_in_reuse=False, on_step=None, record_blocks=0, record_steps=0)


def test_turn_recorder_writes_next_turn_cache(hs, hs_uncond, tmp_path):
    T, L, N, C = hs.shape
    st = _state()
    rec = reuse.TurnRecorder(st, str(tmp_path / "turn2"), (T, L, C), N, scope="all", resident="file", uncond=True)
    assert st.record_in_reuse and st.record_indices is None and st.record_branches == {"cond", "uncond"}
    assert st.record_buffer.shape == (T, L, N, C) and st.record_buffer_uncond is rec.buf_uncond
    for t in range(T):                      # what the hooks do during generation
        st.record_buffer[t].copy_(hs[t]); st.record_buffer_uncond[t].copy_(hs_uncond[t]); st.on_step()
    rec.stop()
    assert not st.record_in_reuse and st.on_step is None
    frozen = torch.tensor([1, 5, 6])
    chk = rec.frozen_copy_check(hs[:, :, frozen], hs_uncond[:, :, frozen], frozen, (0, T - 1))
    assert set(chk.values()) == {0.0} and len(chk) == 4
    out = rec.save("a prompt", dict(cfg={}), fp16=True)
    h, idx, d = load_region_cache(out["path"], L)
    assert torch.equal(h, hs) and torch.equal(d["hidden_uncond"], hs_uncond) and idx.tolist() == list(range(N))
    assert d["region_name"] == "__all__" and out["size_gb"] > 0


def test_evaluate_regions_and_prefix(tmp_path):
    cfg = GenConfig(height=32, width=64, num_frames=9, steps=4)          # grid (3, 2, 4)
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 255, (9, 32, 64, 3), dtype=np.uint8)
    frozen = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19])    # top half of every frame
    out = ref.copy(); out[:, 16:] = 255 - out[:, 16:]                    # edit only the bottom (active) half
    np.savez(tmp_path / "ref.npz", frames=ref)
    rep = reuse.evaluate(out, ref.copy(), frozen, cfg, str(tmp_path), prompt="p", ref_path=str(tmp_path / "ref.npz"))
    assert rep["reuse_vs_ref"]["psnr_in_region"] > 90 and rep["reuse_vs_ref"]["psnr_out_region"] < 15
    assert rep["full_vs_ref"]["psnr"] > 90 and rep["reuse_vs_full"]["psnr_in_region"] > 90
    assert set(rep["flicker"]) == {"reuse", "full", "ref"} and "clip" not in rep and "ext_prefix" not in rep
    assert (tmp_path / "reuse_mask.png").exists()
    np.savez(tmp_path / "ref5.npz", frames=ref[:5])                      # temporal extension: reference is a 5-frame prefix
    rep = reuse.evaluate(out, None, frozen, cfg, str(tmp_path), prompt="p", ref_path=str(tmp_path / "ref5.npz"))
    assert rep["ext_prefix"]["ref_frames"] == 5 and rep["reuse_vs_ref"]["psnr_in_region"] > 90
    assert "full_vs_ref" not in rep and rep["flicker"]["full"] is None
