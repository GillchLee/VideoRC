"""Reproduce pipeline step 0 exactly (captured inputs) and find the first block where cond-only reuse differs."""
import os
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # scripts/_common.py
from _common import base_parser, setup, ROOT
p = base_parser("unit step0")
p.add_argument("--cache", default=os.path.join(ROOT, "caches/cat_desk/A_cat.pt"))
args = p.parse_args()
cfg, out_dir = setup(args)
import torch
from vrc.model import load_pipe, encode_prompts
from vrc import hooks
from vrc.cache_io import load_region_cache

pipe = load_pipe(cfg)
pe, ne = encode_prompts(pipe, args.prompt, cfg.negative)
hs, ridx, d = load_region_cache(args.cache, len(pipe.transformer.blocks))
tr = pipe.transformer
cap = {}
orig_fwd = tr.forward
def capture(*a, **k):
    if "call0" not in cap:
        cap["call0"] = dict(hidden_states=k["hidden_states"].clone(), timestep=k["timestep"].clone(),
                            encoder_hidden_states=k["encoder_hidden_states"].clone())
    return orig_fwd(*a, **k)
tr.forward = capture
with torch.no_grad():
    pipe(prompt_embeds=pe, negative_prompt_embeds=ne, height=cfg.height, width=cfg.width, num_frames=cfg.num_frames,
         num_inference_steps=1, guidance_scale=cfg.guidance,
         generator=torch.Generator(device="cuda").manual_seed(cfg.seed), output_type="latent")
tr.forward = orig_fwd
inp = cap["call0"]
print("[cap] timestep", inp["timestep"], "latents", tuple(inp["hidden_states"].shape), inp["hidden_states"].dtype)

state = hooks.RCState(); hooks.install(pipe, state); state.do_cfg = False; state.debug = True
with torch.no_grad():
    state.mode = "off"; state.reset_counters()
    o_dense = tr(**inp, return_dict=False)[0]
    dense_out = {k[2]: v for k, v in state.debug_out.items()}; state.debug_out = {}
    state.mode = "reuse"; state.reset_counters(); state.apply_to_uncond = False
    state.set_reuse(hs, ridx, cfg.num_tokens, "cuda")
    o_reuse = tr(**inp, return_dict=False)[0]
    reuse_out = {k[2]: v for k, v in state.debug_out.items()}
print("[out] noise_pred max|diff| (align 8) =", float((o_dense.float() - o_reuse.float()).abs().max()))
with torch.no_grad():
    state.align_active = 0; state.reset_counters(); state.debug_out = {}
    o_reuse0 = tr(**inp, return_dict=False)[0]
    print("[out] noise_pred max|diff| (no align) =", float((o_dense.float() - o_reuse0.float()).abs().max()))
    state.align_active = 8
for b in range(len(pipe.transformer.blocks)):
    e = (dense_out[b].float() - reuse_out[b].float()).abs()
    print(f"[blk {b:2d}] max {float(e.max()):.4g}  region max {float(e[:, ridx].max()):.4g}  active max {float(e.max() if e[:, ridx].numel()==0 else e[:, state.active_indices].max()):.4g}")
    if b == 0 and float(e.max()) > 0 and torch.is_grad_enabled() is False or (b == 0 and float(e.max()) > 0):
        # is the cache equal to the dense attn1 point at block 0?
        blk = tr.blocks[0]
        rot = tr.rope(inp["hidden_states"]); x = tr.patch_embedding(inp["hidden_states"]).flatten(2).transpose(1, 2).contiguous()
        temb, tproj, enc, _ = tr.condition_embedder(inp["timestep"], inp["encoder_hidden_states"], None)
        tproj = tproj.unflatten(1, (6, -1))
        sh, sc, g = (blk.scale_shift_table + tproj.float()).chunk(6, dim=1)[:3]
        nh = (blk.norm1(x.float()) * (1 + sc) + sh).type_as(x)
        h1 = (x.float() + blk.attn1(nh, None, None, rot) * g).type_as(x)[0, ridx].float()
        print("   cache vs dense attn1-point at block0: max|diff| =", float((hs[0, 0].cuda().float() - h1).abs().max()))
