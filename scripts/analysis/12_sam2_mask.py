"""SAM2.1 (transformers) video mask for the edited subject, prompted automatically from the cross-attn mask:
box + centroid point on frame 0, propagated through the video. Pixel masks -> latent token mask (+ json/png)."""
import argparse, os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, torch, cv2
from vrc import region
from vrc.video_io import load_frames, save_json

p = argparse.ArgumentParser()
p.add_argument("--frames", required=True, help="outputs/<tag>/passA.npz (turn-1 video)")
p.add_argument("--seed_mask", required=True, help="caches/masks/<cross-attn mask>.pt used to derive the SAM2 prompt")
p.add_argument("--out", required=True)
p.add_argument("--min_cover", type=float, default=0.05, help="patch is masked if >= this fraction of its pixels (over its latent frames) is masked")
p.add_argument("--device", default="cpu")
p.add_argument("--model", default="facebook/sam2.1-hiera-large")
p.add_argument("--prompt", default="both", help="both | point | box  (box = bounding box of the cross-attn mask on frame 0; a diffuse mask gives a huge box)")
p.add_argument("--extra_points", default="", help="optional extra positive points 'x,y;x,y' on frame 0 (pixels)")
a = p.parse_args()

fr = np.asarray(load_frames(a.frames)); T, H, W = fr.shape[:3]
sm = torch.load(a.seed_mask, map_location="cpu"); grid = tuple(sm["grid"]); idx = sm["indices"]
m3 = region.indices_to_mask3d(idx, grid)
pm0 = region.mask3d_to_pixel(m3, T, H, W).numpy()[0]            # cross-attn mask on frame 0 (pixels)
ys, xs = np.nonzero(pm0)
box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
pts = [[float(xs.mean()), float(ys.mean())]]
if a.prompt == "kpoints":   # several positive points spread over the cross-attn mask (k-means of its pixels), no box
    pix = np.stack([xs, ys], 1).astype(np.float32)
    _, _, centers = cv2.kmeans(pix, 4, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    pts = [[float(c[0]), float(c[1])] for c in centers if pm0[int(c[1]), int(c[0])]] or pts
if a.extra_points:
    ep = [[float(v) for v in q.split(",")] for q in a.extra_points.split(";")]
    pts = ep if a.prompt == "manual" else pts + ep      # manual: user points only (cross-attn seed used just for the token mask stats)
print(f"[sam2] prompt on frame 0: box {box}, points {pts}")

from transformers import Sam2VideoModel, Sam2VideoProcessor
t0 = time.time()
model = Sam2VideoModel.from_pretrained(a.model).to(a.device).eval()
proc = Sam2VideoProcessor.from_pretrained(a.model)
sess = proc.init_video_session(video=[f for f in fr], inference_device=a.device, dtype=torch.float32)
kw = dict(input_points=[[pts]], input_labels=[[[1] * len(pts)]]) if a.prompt in ("both", "point", "kpoints", "manual") else {}
if a.prompt in ("both", "box"):
    kw["input_boxes"] = [[box]]
proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=1, original_size=(H, W), **kw)
masks = np.zeros((T, H, W), dtype=bool)
with torch.no_grad():
    for out in model.propagate_in_video_iterator(sess, start_frame_idx=0):
        mk = proc.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0]
        masks[out.frame_idx] = mk[0, 0].cpu().numpy().astype(bool)
print(f"[sam2] {T} frames in {time.time() - t0:.0f} s; pixel cover per frame: {[round(100 * float(masks[t].mean()), 1) for t in (0, T // 2, T - 1)]}")

# pixels -> latent tokens: latent frame 0 <- frame 0; latent frame f>0 <- frames 1+4(f-1) .. 4f
f_, h_, w_ = grid; ph, pw = H // h_, W // w_
tok = torch.zeros(grid, dtype=torch.bool)
for f in range(f_):
    frames = [0] if f == 0 else list(range(1 + 4 * (f - 1), min(1 + 4 * f, T)))
    m = torch.from_numpy(masks[frames].astype(np.float32)).mean(0)                     # [H, W] coverage over the latent frame's pixels
    cov = m.view(h_, ph, w_, pw).mean((1, 3))
    tok[f] = cov >= a.min_cover
ind = tok.flatten().nonzero().squeeze(1)
name = os.path.splitext(os.path.basename(a.out))[0]
torch.save({"indices": ind, "region_name": name, "source": f"sam2.1 video mask prompted from {a.seed_mask}", "grid": grid}, a.out)
info = dict(cover_pct=round(100 * float(tok.float().mean()), 2), seed_cover_pct=round(100 * float(m3.float().mean()), 2),
            pixel_cover_pct=round(100 * float(masks.mean()), 2), frame_cover_pct=[round(100 * float(tok[f].float().mean()), 1) for f in range(f_)], box=box, points=pts, prompt=a.prompt)
save_json(info, a.out.replace(".pt", ".json")); print("[mask]", a.out, info)
strip = []
for i in (0, T // 2, T - 1):
    f = fr[i].copy(); f[masks[i]] = (0.55 * f[masks[i]] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    pmt = region.mask3d_to_pixel(tok, T, H, W).numpy()[i]; f[pmt & ~masks[i]] = (0.6 * f[pmt & ~masks[i]] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    strip.append(cv2.resize(f, (416, 240)))
cv2.imwrite(a.out.replace(".pt", ".png"), cv2.cvtColor(np.concatenate(strip, 1), cv2.COLOR_RGB2BGR))
