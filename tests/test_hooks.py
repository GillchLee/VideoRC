"""Block hooks on a tiny randomly initialised Wan transformer (CPU, no weights): transparency, record -> reuse replay,
frozen-row semantics and the optional frozen-key operators."""
import types

import pytest
import torch

from vrc import hooks

diffusers = pytest.importorskip("diffusers")

T, N, L, C, GRID = 3, 48, 3, 24, (3, 4, 4)     # steps, tokens (3 x 4 x 4), blocks, hidden dim, latent grid
FROZEN = torch.tensor(sorted(set(range(0, N, 3)) | set(range(16, 30))))


@pytest.fixture(scope="module")
def world():
    torch.manual_seed(0)
    m = diffusers.WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4,
                                        out_channels=4, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=L,
                                        cross_attn_norm=True, rope_max_seq_len=32).eval()
    for p in m.parameters():       # the default init zeroes some outputs; randomise so every path matters
        torch.nn.init.normal_(p, std=0.3 if p.ndim > 1 else 0.1)
    g = torch.Generator().manual_seed(1)
    w = types.SimpleNamespace(m=m, pipe=types.SimpleNamespace(transformer=m))
    w.x = [torch.randn(1, 4, 3, 8, 8, generator=g) for _ in range(T)]
    w.ts = [torch.tensor([900.0]), torch.tensor([500.0]), torch.tensor([100.0])]
    w.src = {b: torch.randn(1, 5, 16, generator=g) for b in ("cond", "uncond")}     # source prompt
    w.edit = {b: torch.randn(1, 5, 16, generator=g) for b in ("cond", "uncond")}    # edited prompt
    return w


@torch.no_grad()
def drive(w, state, enc, cfg_steps=None):
    """Denoising-loop stand-in: cond then uncond forward per step; returns the stacked outputs."""
    state.reset_counters(); outs = []
    for t in range(T):
        for br in (("cond", "uncond") if cfg_steps is None or t in cfg_steps else ("cond",)):
            state.set_context(br, t)
            outs.append(w.m(hidden_states=w.x[t], timestep=w.ts[t], encoder_hidden_states=enc[br], return_dict=False)[0])
            state._ctx = None
    return torch.stack(outs)


@pytest.fixture
def state(world):
    hooks.uninstall(world.pipe)
    s = hooks.RCState(); hooks.install(world.pipe, s)
    yield s
    hooks.uninstall(world.pipe)


def record(world, state, cache_point):
    """Source run recording both branches; returns (output, cond cache, uncond cache) with caches [T, L, N, C]."""
    state.mode, state.cache_point, state.record_branches = "record", cache_point, {"cond", "uncond"}
    out = drive(world, state, world.src)
    c = torch.stack([torch.stack([state.sink[(t, l)] for l in range(L)]) for t in range(T)])
    u = torch.stack([torch.stack([state.sink[(t, l, "uncond")] for l in range(L)]) for t in range(T)])
    return out, c, u


def reuse(world, state, cache_point, c, u, idx=FROZEN, enc=None, **fields):
    state.sink = {}
    state.mode, state.cache_point = "reuse", cache_point
    for k, v in fields.items():
        setattr(state, k, v)
    state.set_reuse(c[:, :, idx].clone(), idx, N, torch.device("cpu"), cache_uncond=u[:, :, idx].clone(), resident="gpu")
    return drive(world, state, enc or world.edit, cfg_steps=fields.get("cfg_steps"))


def test_off_mode_is_transparent_and_uninstall_restores(world, state):
    hooks.uninstall(world.pipe)
    stock = drive(world, hooks.RCState(), world.src)       # unhooked model
    hooks.install(world.pipe, state)
    assert torch.equal(drive(world, state, world.src), stock)
    assert state.calls == 2 * T
    state.check_calls(T)
    hooks.uninstall(world.pipe)
    assert torch.equal(drive(world, hooks.RCState(), world.src), stock)


def test_call_counting_fallback_without_cache_context(world, state):
    state.reset_counters()
    with torch.no_grad():
        for i in range(4):
            world.m(hidden_states=world.x[0], timestep=world.ts[0], encoder_hidden_states=world.src["cond"], return_dict=False)
    assert (state.calls, state.step, state.branch) == (4, 1, "uncond")


@pytest.mark.parametrize("cp", ["attn1", "block_out"])
def test_record_does_not_change_the_output(world, state, cp):
    stock = drive(world, state, world.src)
    out, c, u = record(world, state, cp)
    assert torch.equal(out, stock)
    assert c.shape == u.shape == (T, L, N, C) and not torch.equal(c, u)


@pytest.mark.parametrize("cp", ["attn1", "block_out"])
def test_record_filters_and_buffers(world, state, cp):
    _, c, u = record(world, state, cp)
    hooks.uninstall(world.pipe); s = hooks.RCState(); hooks.install(world.pipe, s)
    idx = torch.tensor([1, 5, 9, 30])
    s.mode, s.cache_point, s.record_branches = "record", cp, {"cond", "uncond"}
    s.record_indices, s.record_blocks, s.record_steps = idx, {0, 2}, {0, 2}
    s.record_buffer, s.record_buffer_uncond = torch.zeros(T, L, 4, C), torch.zeros(T, L, 4, C)
    ticks = []; s.on_step = lambda: ticks.append(s.step)
    drive(world, s, world.src)
    for buf, ref in ((s.record_buffer, c), (s.record_buffer_uncond, u)):
        assert torch.equal(buf[0, 0], ref[0, 0][idx]) and torch.equal(buf[2, 2], ref[2, 2][idx])
        assert not buf[1].any() and not buf[:, 1].any()          # filtered step / block stay untouched
    assert ticks == [1, 2] and not s.sink


def test_cross_attention_capture(world, state):
    state.mode, state.xattn_blocks, state.xattn_steps = "record", {0, 2}, {1}
    drive(world, state, world.src)
    assert sorted(state.xattn_sink) == [(1, 0), (1, 2)]
    p = state.xattn_sink[(1, 0)].float()
    assert p.shape == (N, 5) and torch.allclose(p.sum(-1), torch.ones(N), atol=2e-3)


@pytest.mark.parametrize("cp", ["attn1", "block_out"])
def test_reuse_with_the_same_prompt_replays_the_source(world, state, cp):
    out, c, u = record(world, state, cp)
    assert torch.allclose(reuse(world, state, cp, c, u, enc=world.src), out, atol=1e-4)
    everything = torch.arange(N)
    assert torch.allclose(reuse(world, state, cp, c, u, idx=everything, enc=world.src), out, atol=1e-4)


@pytest.mark.parametrize("cp", ["attn1", "block_out"])
def test_reuse_with_no_frozen_token_equals_the_dense_edit(world, state, cp):
    _, c, u = record(world, state, cp)
    state.mode = "off"; dense = drive(world, state, world.edit)
    out = reuse(world, state, cp, c, u, idx=torch.zeros(0, dtype=torch.long))
    assert torch.allclose(out, dense, atol=1e-4)


def test_block_out_frozen_rows_are_the_cache_and_edit_changes_active_rows(world, state):
    src_out, c, u = record(world, state, "block_out")
    out = reuse(world, state, "block_out", c, u, debug=True)
    for t in range(T):
        for l in range(L):
            assert torch.equal(state.debug_out[(t, "cond", l)][0, FROZEN], c[t, l, FROZEN])
            assert torch.equal(state.debug_out[(t, "uncond", l)][0, FROZEN], u[t, l, FROZEN])
    active = state.active_indices
    assert not torch.allclose(state.debug_out[(0, "cond", L - 1)][0, active], c[0, L - 1, active], atol=1e-3)
    assert not torch.allclose(out, src_out, atol=1e-3)


@pytest.mark.parametrize("cp", ["attn1", "block_out"])
def test_reuse_gates(world, state, cp):
    _, c, u = record(world, state, cp)
    base = reuse(world, state, cp, c, u)
    state.mode = "off"; dense = drive(world, state, world.edit)
    # no step / no block selected -> dense; uncond branch left dense -> only the cond outputs match the base run
    assert torch.allclose(reuse(world, state, cp, c, u, reuse_steps=set()), dense, atol=1e-4)
    state.reuse_steps = None
    assert torch.allclose(reuse(world, state, cp, c, u, reuse_blocks=set()), dense, atol=1e-4)
    state.reuse_blocks = None
    part = reuse(world, state, cp, c, u, apply_to_uncond=False)
    assert torch.equal(part[0::2], base[0::2]) and not torch.allclose(part[1::2], base[1::2], atol=1e-3)
    state.apply_to_uncond = True
    out = reuse(world, state, cp, c, u, cfg_steps={0, 1})          # guidance interval: last step has no uncond pass
    assert out.shape[0] == 2 * T - 1 and state.calls == 2 * T - 1
    state.check_calls(T, cfg_steps={0, 1})


@pytest.mark.parametrize("cp", ["attn1", "block_out"])
@pytest.mark.parametrize("fields", [
    dict(key_scale=0.7), dict(key_bias=2.0), dict(decouple_steps={0, 1, 2}),
    dict(frozen_pool=2, grid=GRID), dict(frozen_pool=2, grid=GRID, frozen_pool_pre=True),
], ids=["key_scale", "key_bias", "decouple", "pool", "pool_pre"])
def test_frozen_key_operators_change_only_when_their_step_gate_is_open(world, state, cp, fields):
    _, c, u = record(world, state, cp)
    base = reuse(world, state, cp, c, u)
    out = reuse(world, state, cp, c, u, **fields)
    assert torch.isfinite(out).all() and not torch.allclose(out, base, atol=1e-3)
    gate = {"key_scale": "key_scale_steps", "key_bias": "key_bias_steps", "decouple_steps": "decouple_steps"}.get(next(iter(fields)))
    if gate:                                                         # closing the step gate restores the base result
        assert torch.equal(reuse(world, state, cp, c, u, **{**fields, gate: set()}), base)


def test_neutral_operator_values_and_alignment_padding_are_exact(world, state):
    _, c, u = record(world, state, "block_out")
    base = reuse(world, state, "block_out", c, u)
    assert torch.allclose(reuse(world, state, "block_out", c, u, key_bias=0.0), base, atol=1e-5)
    state.key_bias = None
    assert torch.allclose(reuse(world, state, "block_out", c, u, key_scale=1.0), base, atol=1e-5)
    state.key_scale = None
    assert torch.allclose(reuse(world, state, "block_out", c, u, align_active=0), base, atol=1e-5)


def test_attention_diagnostic_is_side_effect_free_and_normalised(world, state):
    _, c, u = record(world, state, "block_out")
    base = reuse(world, state, "block_out", c, u)
    diag = dict(steps={0, 2}, grid=GRID, nq=8, acc={})
    out = reuse(world, state, "block_out", c, u, attn_diag=diag, grid=GRID)
    assert torch.equal(out, base)
    assert sorted(diag["acc"]) == [(t, l) for t in (0, 2) for l in range(L)]
    for v in diag["acc"].values():
        assert v["frozen"] + v["active"] == pytest.approx(1.0, abs=1e-4)
        assert sum(v["by_frame_dist"]) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("cp", ["attn1", "block_out"])
def test_record_in_reuse_stores_cache_rows_for_frozen_tokens(world, state, cp):
    _, c, u = record(world, state, cp)
    base = reuse(world, state, cp, c, u)
    out = reuse(world, state, cp, c, u, record_in_reuse=True, record_branches={"cond", "uncond"})
    assert torch.equal(out, base) and len(state.sink) == 2 * T * L
    assert torch.equal(state.sink[(1, 2)][FROZEN], c[1, 2, FROZEN])           # next-turn cache: frozen rows are copies
    assert torch.equal(state.sink[(1, 2, "uncond")][FROZEN], u[1, 2, FROZEN])
    assert not torch.allclose(state.sink[(1, 2)][state.active_indices], c[1, 2, state.active_indices], atol=1e-3)


def test_interpolated_step_uses_the_stored_neighbours(world, state):
    _, c, u = record(world, state, "block_out")
    out = reuse(world, state, "block_out", c, u, interp_steps={1}, debug=True)
    mid = (c[0, 0, FROZEN] + c[2, 0, FROZEN]) / 2
    assert torch.allclose(state.debug_out[(1, "cond", 0)][0, FROZEN], mid, atol=1e-6)
    assert torch.equal(state.debug_out[(2, "cond", 0)][0, FROZEN], c[2, 0, FROZEN])
    assert torch.isfinite(out).all()


def test_unsorted_region_indices_are_rejected(world, state):
    with pytest.raises(AssertionError, match="sorted"):
        state.set_reuse(torch.zeros(T, L, 2, C), torch.tensor([5, 3]), N, torch.device("cpu"), resident="gpu")
