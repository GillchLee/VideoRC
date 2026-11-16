"""Attention primitives used by the block hooks (vrc.hooks).

  sparse_query_attn1  self-attention evaluated only for the ACTIVE query rows (keys/values stay dense by default), with the
                      optional frozen-key operators studied in this project (key scale, additive logit bias, decoupling,
                      pooled frozen context) and an attention-locality diagnostic
  xattn_probs         head-averaged cross-attention probabilities (RegionCache-style region masks)
"""
import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn


def apply_rotary(x, cos, sin):
    # x [B, N, H, D]; cos/sin [1, N, 1, D]  (same as diffusers WanAttnProcessor.apply_rotary_emb)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = cos[..., 0::2], sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out.type_as(x)


def pool_frozen_kv(k_raw, k_rot, v, cos, sin, frozen_pool):
    """Coarse frozen context for the active queries: frozen rows' K/V averaged over p x p spatial cells of the latent grid
    (ToMe-style merge, no training); cells with no frozen token are dropped. Attention cost on the frozen part falls ~p^2.
    pre=False: average the ROTATED keys (mixes RoPE phases inside a cell; queue40 'pool2' -> CLIP 26 vs 34).
    pre=True : average the un-rotated keys and rotate the cell key at the cell's first (top-left) grid position."""
    pp, (F, Hh, Ww), fmask = frozen_pool[:3]
    pre = bool(frozen_pool[3]) if len(frozen_pool) > 3 else False
    B_, N_, H_, D_ = k_rot.shape
    fm = fmask.view(1, F, Hh, Ww, 1, 1).to(k_rot.dtype)
    def pool(x):
        xs = (x.view(B_, F, Hh, Ww, H_, D_) * fm).view(B_, F, Hh // pp, pp, Ww // pp, pp, H_, D_).sum((3, 5))
        return xs.view(B_, -1, H_, D_)
    cnt = fm.view(F, Hh // pp, pp, Ww // pp, pp).sum((2, 4)).view(-1)
    keep = cnt > 0
    norm = cnt[keep].view(1, -1, 1, 1)
    vp = pool(v)[:, keep] / norm.to(v.dtype)
    if pre:
        kp = pool(k_raw)[:, keep] / norm.to(k_raw.dtype)
        cc = cos.view(1, F, Hh, Ww, 1, -1)[:, :, ::pp, ::pp].reshape(1, -1, 1, cos.shape[-1])[:, keep]
        ss = sin.view(1, F, Hh, Ww, 1, -1)[:, :, ::pp, ::pp].reshape(1, -1, 1, sin.shape[-1])[:, keep]
        kp = apply_rotary(kp, cc, ss)
    else:
        kp = pool(k_rot)[:, keep] / norm.to(k_rot.dtype)
    return kp, vp


def attn_locality(diag, q, k, active):
    """Attention mass of a sample of active queries over (frozen vs active) keys and over |frame distance| (batch row 0)."""
    key = (diag["step"], diag["block"])
    if key in diag["acc"]:
        return
    F, Hh, Ww = diag["grid"]; N = k.shape[1]; S = min(diag["nq"], q.shape[1])
    g = torch.Generator(device="cpu").manual_seed(0)
    sel = torch.randperm(q.shape[1], generator=g)[:S].to(q.device)
    qs = q[0, sel].float().transpose(0, 1)                       # [H, S, D]
    ks = k[0].float().transpose(0, 1)                             # [H, N, D]
    pr = torch.softmax(qs @ ks.transpose(1, 2) * (qs.shape[-1] ** -0.5), -1).mean(0)   # [S, N] head-avg
    fr_q = (active[sel] // (Hh * Ww)); fr_k = torch.arange(N, device=q.device) // (Hh * Ww)
    dist = (fr_k[None, :] - fr_q[:, None]).abs()                 # [S, N]
    frozen = diag["frozen_mask"]
    byd = torch.zeros(F, device=q.device)
    for d in range(F):
        byd[d] = pr[dist == d].sum() / S
    same_tok = pr[torch.arange(S, device=q.device), active[sel]].mean()
    diag["acc"][key] = dict(frozen=float(pr[:, frozen].sum() / S), active=float(pr[:, ~frozen].sum() / S),
                            by_frame_dist=[round(float(x), 5) for x in byd], self=float(same_tok))


def sparse_query_attn1(attn, norm_h, rotary_emb, active, num_tokens=None, align=8, keys=None, key_scale=None,
                       frozen_pool=None, diag=None, key_bias=None):
    """attn1 output for the active query rows only. Returns [B, Na, C].
    The query count is padded to a multiple of `align` with arbitrary extra rows (results discarded) so that SDPA
    picks the same kernel path/rounding as the dense call; otherwise results differ at bf16 rounding level."""
    H = attn.heads
    Na = active.numel()
    pad = (-Na) % align if align else 0
    if pad:
        N = num_tokens if num_tokens is not None else norm_h.shape[1]
        active = torch.cat([active, torch.arange(pad, device=active.device) % N])
        assert active.numel() % align == 0
    q = attn.norm_q(attn.to_q(norm_h[:, active]))
    kh = norm_h if keys is None else norm_h[:, keys]          # keys=None: dense K/V; else restricted key set (decoupled steps)
    k = attn.norm_k(attn.to_k(kh))
    if key_scale is not None and keys is None:        # (alpha, frozen_indices): damp the logits of frozen keys
        k = k.clone(); k[:, key_scale[1]] *= key_scale[0]
    v = attn.to_v(kh)
    q, k, v = q.unflatten(2, (H, -1)), k.unflatten(2, (H, -1)), v.unflatten(2, (H, -1))
    cos, sin = rotary_emb
    q = apply_rotary(q, cos[:, active], sin[:, active])
    k_raw = k
    k = apply_rotary(k, cos, sin) if keys is None else apply_rotary(k, cos[:, keys], sin[:, keys])
    if diag is not None and keys is None:
        attn_locality(diag, q[:, :Na], k, active[:Na])
    if frozen_pool is not None and keys is None:
        kp, vp = pool_frozen_kv(k_raw, k, v, cos, sin, frozen_pool)
        k = torch.cat([k[:, active[:Na]], kp], 1); v = torch.cat([v[:, active[:Na]], vp], 1)
    attn_mask = None
    if key_bias is not None and keys is None and frozen_pool is None:   # (beta, frozen_indices): additive logit bias on frozen keys
        attn_mask = torch.zeros(1, 1, 1, k.shape[1], device=k.device, dtype=q.dtype)
        attn_mask[..., key_bias[1]] = -float(key_bias[0])
    # same dispatch as the stock WanAttnProcessor (honours DIFFUSERS_ATTN_BACKEND); inputs are [B, N, H, D]
    out = dispatch_attention_fn(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False,
                                backend=getattr(attn.processor, "_attention_backend", None), parallel_config=None)
    out = out.flatten(2, 3).type_as(q)
    out = attn.to_out[1](attn.to_out[0](out))
    return out[:, :Na] if pad else out


def xattn_probs(attn, norm_h2, enc):
    """Head-averaged cross-attn probabilities of batch row 0: [N, L_text]."""
    H = attn.heads
    assert attn.add_k_proj is None, "image-conditioned attn2 (I2V) has prepended image tokens; column indices would shift"
    q = attn.norm_q(attn.to_q(norm_h2)).unflatten(2, (H, -1)).transpose(1, 2)   # [B,H,N,D]
    k = attn.norm_k(attn.to_k(enc)).unflatten(2, (H, -1)).transpose(1, 2)        # [B,H,L,D]
    scores = torch.matmul(q[:1], k[:1].transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    return scores.float().softmax(-1).mean(1)[0]
