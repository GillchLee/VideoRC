"""Preserved-region PSNR vs distance from the active-region boundary (CPU): separates the VAE decoder boundary band from
the interior. usage: 19_interior_psnr.py <reuse.npz> <ref passA.npz> <mask.pt> <dil tokens> [patch px=16]"""
import sys, numpy as np, torch, cv2
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))))
from vrc import region
from vrc.video_io import load_frames
reuse, ref = load_frames(sys.argv[1]).astype(np.float32), load_frames(sys.argv[2]).astype(np.float32)
m = torch.load(sys.argv[3], map_location="cpu"); grid = tuple(m["grid"]); dil = int(sys.argv[4]); P = int(sys.argv[5]) if len(sys.argv) > 5 else 16
F, H, W = ref.shape[:3]
tok = region.indices_to_mask3d(m["indices"], grid)                       # [f, h, w] active tokens
if dil:
    k = np.ones((2 * dil + 1, 2 * dil + 1), np.uint8)
    tok = torch.from_numpy(np.stack([cv2.dilate(t.numpy().astype(np.uint8), k) for t in tok]).astype(bool))
act = region.mask3d_to_pixel(tok, F, H, W).numpy()                       # active pixels (edit region + dilation)
def psnr(sel):
    d = ((reuse - ref) ** 2)[sel]
    return 10 * np.log10(255 ** 2 / max(d.mean(), 1e-12)), int(sel.sum())
print(f"frames {F}, active pixels {100*act.mean():.2f} %")
for kp in (0, 1, 2, 3, 4):
    dist = np.stack([cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3) for a in act])   # px from active region
    sel = (~act) & (dist >= kp * P)
    v, n = psnr(sel)
    print(f"frozen pixels >= {kp} patch ({kp*P:3d} px) from boundary: PSNR {v:.2f} dB  ({100*n/act.size:.1f} % of pixels)")
