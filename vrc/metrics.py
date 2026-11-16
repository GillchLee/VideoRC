"""Quality metrics between uint8 videos [F, H, W, 3]; optional LPIPS / CLIP (lazy, downloaded on first use)."""
import os
import numpy as np
import torch

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def psnr(a, b, mask=None):
    a, b = a.astype(np.float32), b.astype(np.float32)
    se = (a - b) ** 2
    if mask is not None:
        m = np.asarray(mask)[..., None].astype(np.float32)
        if m.sum() == 0:
            return float("nan")
        mse = (se * m).sum() / (m.sum() * 3)
    else:
        mse = se.mean()
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10)))


def psnr_per_frame(a, b):
    return [psnr(a[i], b[i]) for i in range(a.shape[0])]


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(np.mean([structural_similarity(a[i], b[i], channel_axis=-1, data_range=255)
                          for i in range(a.shape[0])]))


def flicker(a):
    """mean absolute frame-to-frame difference (lower = less temporal change)."""
    a = a.astype(np.float32)
    return float(np.abs(a[1:] - a[:-1]).mean())


_lpips = None


def lpips_dist(a, b, device="cuda"):
    global _lpips
    import lpips
    if _lpips is None:
        _lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    ta = torch.from_numpy(a).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)
    tb = torch.from_numpy(b).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)
    with torch.no_grad():
        d = torch.cat([_lpips(ta[i:i + 8], tb[i:i + 8]).flatten() for i in range(0, ta.shape[0], 8)])
    return float(d.mean())


_clip = None


def _feat(out):
    # transformers>=5 returns a ModelOutput from get_*_features; older versions return the tensor
    if torch.is_tensor(out):
        return out
    for k in ("pooler_output", "text_embeds", "image_embeds"):
        v = getattr(out, k, None)
        if torch.is_tensor(v):
            return v
    return out[0]


def clip_score(frames_u8, prompt, device="cuda", model_id="openai/clip-vit-large-patch14"):
    """mean cosine(text, frame) * 100 over frames, and mean consecutive-frame cosine (subject consistency proxy)."""
    global _clip
    from transformers import CLIPModel, CLIPProcessor
    if _clip is None:
        _clip = (CLIPModel.from_pretrained(model_id).to(device).eval(), CLIPProcessor.from_pretrained(model_id))
    model, proc = _clip
    with torch.no_grad():
        t = proc(text=[prompt], return_tensors="pt", padding=True, truncation=True).to(device)
        te = _feat(model.get_text_features(**t))
        te = te / te.norm(dim=-1, keepdim=True)
        ims = []
        for i in range(0, frames_u8.shape[0], 16):
            px = proc(images=list(frames_u8[i:i + 16]), return_tensors="pt")["pixel_values"].to(device)
            ie = _feat(model.get_image_features(pixel_values=px))
            ims.append(ie / ie.norm(dim=-1, keepdim=True))
        ie = torch.cat(ims)
    text_sim = (ie @ te.T).squeeze(-1)
    frame_sim = (ie[1:] * ie[:-1]).sum(-1)
    return float(text_sim.mean() * 100), float(frame_sim.mean())
