"""Unit test of the reuse path on a single transformer forward (no full generation).
1) dense forward (mode off) vs record forward -> identical
2) reuse forward with cache = recorded values at a random region, cond branch only -> must equal dense output
3) sparse-query attn1 for the active rows vs dense attn1 rows -> numerical diff
"""
import os
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # scripts/_common.py
from _common import base_parser, setup
p = base_parser("unit reuse")
p.add_argument("--cache_point", default="attn1", help="attn1 | block_out")
args = p.parse_args()
cfg, out_dir = setup(args)
import torch
from vrc.model import load_pipe, encode_prompts
from vrc import hooks
from vrc.attn import sparse_query_attn1

pipe = load_pipe(cfg)
pe, ne = encode_prompts(pipe, args.prompt, cfg.negative)
tr = pipe.transformer
L = len(tr.blocks)
N = cfg.num_tokens
F_, H_, W_ = cfg.grid
g = torch.Generator(device="cuda").manual_seed(0)
lat = torch.randn(1, 16, F_, H_ * 2, W_ * 2, generator=g, device="cuda", dtype=torch.bfloat16)
t = torch.tensor([700.0], device="cuda")

state = hooks.RCState(); hooks.install(pipe, state); state.do_cfg = False; state.cache_point = args.cache_point
print("[cfg] cache_point =", args.cache_point)
with torch.no_grad():
    state.mode = "off"; state.reset_counters()
    out_dense = tr(hidden_states=lat, timestep=t, encoder_hidden_states=pe, return_dict=False)[0]
    state.mode = "record"; state.reset_counters(); state.record_indices = None
    out_rec = tr(hidden_states=lat, timestep=t, encoder_hidden_states=pe, return_dict=False)[0]
    print("[1] record vs dense max|diff| =", float((out_rec.float() - out_dense.float()).abs().max()), "| sink", len(state.sink))

    # region = random 20% of tokens
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(1))
    ridx = perm[: N // 5].sort().values
    cache = torch.stack([torch.stack([state.sink[(0, b)][ridx] for b in range(L)], 0)], 0)  # [1, L, K, C]
    state.mode = "reuse"; state.reset_counters(); state.apply_to_uncond = False
    state.set_reuse(cache.cuda(), ridx, N, "cuda")
    out_reuse = tr(hidden_states=lat, timestep=t, encoder_hidden_states=pe, return_dict=False)[0]
    d = (out_reuse.float() - out_dense.float()).abs()
    print("[2] reuse(cond, 20% random region) vs dense: max|diff| =", float(d.max()), "mean =", float(d.mean()),
          "| ref scale mean|dense| =", float(out_dense.float().abs().mean()))

    # 3) sparse attn1 rows vs dense attn1 rows on block 0
    blk = tr.blocks[0]
    rot = tr.rope(lat)
    x = tr.patch_embedding(lat).flatten(2).transpose(1, 2).contiguous()
    temb, tproj, enc, _ = tr.condition_embedder(t, pe, None)
    tproj = tproj.unflatten(1, (6, -1))
    shift, scale = (blk.scale_shift_table + tproj.float()).chunk(6, dim=1)[:2]
    nh = (blk.norm1(x.float()) * (1 + scale) + shift).type_as(x)
    dense = blk.attn1(nh, None, None, rot)
    act = state.active_indices
    sp = sparse_query_attn1(blk.attn1, nh, rot, act)
    dd = (sp.float() - dense[:, act].float()).abs()
    print("[3] sparse vs dense attn1 (active rows): max|diff| =", float(dd.max()), "mean =", float(dd.mean()),
          "| mean|dense| =", float(dense.float().abs().mean()))
    # 3b) reuse single block end-to-end vs dense single block
    state.reset_counters()
    yb_dense = blk._rc_orig_forward(x, enc, tproj, rot)
    state.mode = "reuse"
    yb_reuse = blk(x, enc, tproj, rot)
    e = (yb_reuse.float() - yb_dense.float()).abs()
    print("[3b] block0 reuse vs dense: max|diff| =", float(e.max()), "in-region max =", float(e[:, ridx].max()),
          "active max =", float(e[:, act].max()))
    if args.cache_point == "block_out":
        rec0 = state.sink[(0, 0)][ridx].cuda().float()
        print("[4] cache(block0, region) vs dense block0 output: max|diff| =", float((rec0 - yb_dense[0, ridx].float()).abs().max()))
        raise SystemExit(0)
    # check cache content equals dense hidden at the record point for block 0
    rec0 = state.sink[(0, 0)][ridx].cuda().float()
    nh_ = nh; attn_out = dense; g_ = (blk.scale_shift_table + tproj.float()).chunk(6, dim=1)[2]
    h_after = (x.float() + attn_out * g_).type_as(x)[0, ridx].float()
    print("[4] cache(block0, region) vs recomputed record point: max|diff| =", float((rec0 - h_after).abs().max()))
