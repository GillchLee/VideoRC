"""Noun-chunk → text-token columns → cross-attn patch scores → 3D region indices (RegionCache logic)."""
import numpy as np
import torch
from diffusers.pipelines.wan.pipeline_wan import prompt_clean

_nlp = None


def noun_chunks(text):
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    return [c.text for c in _nlp(text).noun_chunks]


def noun_chunk_spans(text):
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    return [(c.text, c.start_char, c.end_char) for c in _nlp(text).noun_chunks]


def chunk_token_indices(tokenizer, prompt, chunks=None, max_len=512):
    """Map each chunk to umT5 token positions using the fast tokenizer's offset mapping.
    Positions are identical to those used by WanPipeline (padding to max_len, EOS appended)."""
    import re
    text = prompt_clean(prompt)
    if chunks is None:
        spans = noun_chunk_spans(text)                      # char spans from spaCy (handles repeated phrases)
    else:
        spans = []
        for ch in chunks:
            m = re.search(r"(?<!\w)" + re.escape(ch) + r"(?!\w)", text, flags=re.IGNORECASE)
            if m is None:
                print(f"[region] warning: chunk '{ch}' not found in prompt"); continue
            spans.append((ch, m.start(), m.end()))
    enc = tokenizer(text, padding="max_length", max_length=max_len, truncation=True,
                    add_special_tokens=True, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    mapping = {}
    for ch, start, end in spans:
        toks = [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]
        if not toks:
            continue
        key = ch if ch not in mapping else f"{ch}@{start}"  # duplicate phrase -> distinct key
        mapping[key] = toks
    n_valid = int(sum(1 for s, e in offsets if e > s)) + 1  # + EOS
    return mapping, n_valid


def patch_scores(probs, token_ids):
    """probs [N, L_text] (head-averaged) → [N] mean over the chunk's token columns."""
    idx = torch.as_tensor(token_ids, dtype=torch.long)
    return probs.float()[:, idx].mean(-1)


def select_region(scores, score_ratio=0.2, min_patches=64):
    """RegionCache rule: score >= ratio*max; if fewer than min_patches, top-k(min_patches)."""
    thr = scores.max() * score_ratio
    if float(thr) <= 0:
        return torch.topk(scores, min(min_patches, scores.numel())).indices.sort().values
    high = scores >= thr
    n = int(high.sum())
    if n < min_patches:
        k = min(min_patches, scores.numel())
        return torch.topk(scores, k).indices.sort().values
    return high.nonzero(as_tuple=False).squeeze(1)


def indices_to_mask3d(indices, grid):
    m = torch.zeros(int(np.prod(grid)), dtype=torch.bool)
    m[indices] = True
    return m.view(*grid)


def mask3d_to_pixel(mask3d, num_frames, height, width):
    """[F_lat, h, w] bool → [num_frames, height, width] bool (nearest; Wan VAE: frame 0 alone, then 4/latent)."""
    F_lat, h, w = mask3d.shape
    up = mask3d.repeat_interleave(height // h, 1).repeat_interleave(width // w, 2)
    out = torch.zeros(num_frames, height, width, dtype=torch.bool)
    for p in range(num_frames):
        f = 0 if p == 0 else (p - 1) // 4 + 1
        out[p] = up[min(f, F_lat - 1)]
    return out


def overlay_strip(frames_u8, pix_mask, path, n=6, color=(255, 0, 0), alpha=0.45):
    """Save a horizontal strip of n frames with the mask tinted."""
    from PIL import Image
    F_ = frames_u8.shape[0]
    sel = np.linspace(0, F_ - 1, n).round().astype(int)
    tiles = []
    for p in sel:
        img = frames_u8[p].astype(np.float32)
        m = pix_mask[p].numpy()[..., None]
        tint = np.array(color, dtype=np.float32)[None, None, :]
        img = np.where(m, img * (1 - alpha) + tint * alpha, img)
        tiles.append(img.astype(np.uint8))
    Image.fromarray(np.concatenate(tiles, axis=1)).save(path)
