"""Fully automatic text -> spatio-temporal token mask: GroundingDINO boxes (on one or several frames) -> SAM2.1 video
propagation -> latent token tube. Optional cross-attn seed mask only picks WHICH detection (max overlap), never the shape."""
import argparse, os, sys, time
import numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vrc import region
from vrc.video_io import load_frames, save_json
p = argparse.ArgumentParser()
p.add_argument("--frames", required=True); p.add_argument("--text", required=True, help="e.g. 'a white sailboat.'")
p.add_argument("--out", required=True); p.add_argument("--seed_mask", default=None, help="cross-attn mask .pt (selects the detection with max overlap)")
p.add_argument("--grid", default=None, help="f,h,w latent grid if no seed_mask (else taken from it)")
p.add_argument("--prompt_frames", default="0", help="'0' | '0,mid,last': frames that get a GroundingDINO box prompt for SAM2")
p.add_argument("--box_thresh", type=float, default=0.3); p.add_argument("--text_thresh", type=float, default=0.25)
p.add_argument("--max_boxes", type=int, default=1, help="keep up to this many boxes per prompt frame (multi-instance objects)")
p.add_argument("--min_cover", type=float, default=0.05); p.add_argument("--device", default="cpu")
p.add_argument("--frame_stride", type=int, default=1, help="k>1: segment frame 0 and every k-th later frame only (4 = one frame per latent frame); others copy the nearest")
p.add_argument("--gdino", default="IDEA-Research/grounding-dino-tiny"); p.add_argument("--sam2", default="facebook/sam2.1-hiera-large")
a = p.parse_args()

fr = np.asarray(load_frames(a.frames)); T, H, W = fr.shape[:3]
if a.seed_mask:
    sm = torch.load(a.seed_mask, map_location="cpu"); grid = tuple(sm["grid"])
    seed3 = region.indices_to_mask3d(sm["indices"], grid); seedpix = region.mask3d_to_pixel(seed3, T, H, W).numpy()
else:
    grid = tuple(int(v) for v in a.grid.split(",")); seedpix = None
pf = {"0": 0, "mid": T // 2, "last": T - 1}
prompt_frames = sorted({pf[s] if s in pf else int(s) for s in a.prompt_frames.split(",")})
sel = list(range(T)) if a.frame_stride <= 1 else [0] + [i for i in range(1, T) if (i - 1) % a.frame_stride == a.frame_stride // 2]
near = [min(range(len(sel)), key=lambda j: abs(sel[j] - i)) for i in range(T)]     # original frame -> position in sel
prompt_frames = sorted({sel[near[f]] for f in prompt_frames})                       # prompts go on segmented frames
def _sync():
    if a.device != "cpu": torch.cuda.synchronize()
tm = {}

from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor
from PIL import Image
t0 = time.time()
gproc = GroundingDinoProcessor.from_pretrained(a.gdino); gmodel = GroundingDinoForObjectDetection.from_pretrained(a.gdino).to(a.device).eval()
_sync(); tm["gdino_load_s"] = time.time() - t0; t1 = time.time()
text = a.text.strip().lower(); text = text if text.endswith(".") else text + "."
boxes_per_frame, det_log = {}, {}
for f in prompt_frames:
    inp = gproc(images=Image.fromarray(fr[f]), text=text, return_tensors="pt").to(a.device)
    with torch.no_grad():
        out = gmodel(**inp)
    try:
        res = gproc.post_process_grounded_object_detection(out, inp.input_ids, threshold=a.box_thresh, text_threshold=a.text_thresh, target_sizes=[(H, W)])[0]
    except TypeError:
        res = gproc.post_process_grounded_object_detection(out, inp.input_ids, box_threshold=a.box_thresh, text_threshold=a.text_thresh, target_sizes=[(H, W)])[0]
    bx, sc = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
    labels = res.get("text_labels", res.get("labels"))
    cand = []
    for b, s_, lb in zip(bx, sc, labels):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        ov = float(seedpix[f, y0:y1, x0:x1].mean()) if seedpix is not None and x1 > x0 and y1 > y0 else 0.0
        area = (x1 - x0) * (y1 - y0) / (H * W)
        cand.append(dict(box=[float(v) for v in b], score=float(s_), label=str(lb), seed_overlap=ov, area=area))
    # rank: detection score x (1 + seed overlap); drop near-full-frame boxes (area > 0.9) unless nothing else
    cand.sort(key=lambda c: -c["score"] * (1 + c["seed_overlap"]))
    keep = [c for c in cand if c["area"] <= 0.9] or cand
    boxes_per_frame[f] = [c["box"] for c in keep[:a.max_boxes]]; det_log[f] = cand[:5]
    print(f"[gdino] frame {f}: {len(cand)} det, kept {boxes_per_frame[f]} ({[round(c['score'],2) for c in keep[:a.max_boxes]]})")
_sync(); tm["gdino_infer_s"] = time.time() - t1; t1 = time.time()
del gmodel
if not any(boxes_per_frame.values()):
    print("[gdino] no detection; aborting"); sys.exit(2)

from transformers import Sam2VideoModel, Sam2VideoProcessor
model = Sam2VideoModel.from_pretrained(a.sam2).to(a.device).eval(); proc = Sam2VideoProcessor.from_pretrained(a.sam2)
_sync(); tm["sam2_load_s"] = time.time() - t1; t1 = time.time()
sess = proc.init_video_session(video=[fr[i] for i in sel], inference_device=a.device, dtype=torch.float32)
for f, bxs in boxes_per_frame.items():
    for j, b in enumerate(bxs):
        proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=near[f], obj_ids=j + 1, original_size=(H, W), input_boxes=[[b]])
    if bxs:
        # Run this frame now so its boxes become a conditioning frame. Sam2VideoModel clears an object's
        # "new inputs" flag at the first prompted frame it processes, so boxes on later frames that were only
        # added (not run) are ignored by propagate_in_video_iterator (checked with transformers 5.22.1).
        with torch.no_grad():
            model(inference_session=sess, frame_idx=near[f])
msel = np.zeros((len(sel), H, W), dtype=bool)
with torch.no_grad():
    for out in model.propagate_in_video_iterator(sess, start_frame_idx=0):
        mk = proc.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0]
        msel[out.frame_idx] |= mk[:, 0].any(0).cpu().numpy().astype(bool)
_sync(); tm["sam2_infer_s"] = time.time() - t1
masks = msel[near]                                   # [T, H, W]: skipped frames copy the nearest segmented frame
tm = {k: round(v, 2) for k, v in tm.items()}; tm["frames_segmented"] = len(sel); print("[time]", tm)
print(f"[sam2] {T} frames in {time.time() - t0:.0f} s; pixel cover per frame: {[round(100 * float(masks[t].mean()), 1) for t in (0, T // 2, T - 1)]}")

f_, h_, w_ = grid; ph, pw = H // h_, W // w_
tok = torch.zeros(grid, dtype=torch.bool)
for f in range(f_):
    frames = [0] if f == 0 else list(range(1 + 4 * (f - 1), min(1 + 4 * f, T)))
    m = torch.from_numpy(masks[frames].astype(np.float32)).mean(0)
    tok[f] = m.view(h_, ph, w_, pw).mean((1, 3)) >= a.min_cover
ind = tok.flatten().nonzero().squeeze(1)
name = os.path.splitext(os.path.basename(a.out))[0]
torch.save({"indices": ind, "region_name": name, "source": f"gdino+sam2.1 text='{text}' frames={prompt_frames}", "grid": grid}, a.out)
info = dict(cover_pct=round(100 * float(tok.float().mean()), 2), pixel_cover_pct=round(100 * float(masks.mean()), 2),
            frame_cover_pct=[round(100 * float(tok[f].float().mean()), 1) for f in range(f_)], text=text, prompt_frames=prompt_frames,
            timing=tm, device=a.device, sam2=a.sam2, frame_stride=a.frame_stride, boxes=boxes_per_frame, detections={str(k): v for k, v in det_log.items()}, secs=round(time.time() - t0))
save_json(info, a.out.replace(".pt", ".json")); print("[mask]", a.out, {k: info[k] for k in ("cover_pct", "pixel_cover_pct", "secs")})
strip = []
for i in (0, T // 2, T - 1):
    f = fr[i].copy(); f[masks[i]] = (0.55 * f[masks[i]] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    pmt = region.mask3d_to_pixel(tok, T, H, W).numpy()[i]; f[pmt & ~masks[i]] = (0.6 * f[pmt & ~masks[i]] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    for fb, bxs in boxes_per_frame.items():
        if fb == i:
            for b in bxs: cv2.rectangle(f, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 0), 2)
    strip.append(cv2.resize(f, (416, 240)))
cv2.imwrite(a.out.replace(".pt", ".png"), cv2.cvtColor(np.concatenate(strip, 1), cv2.COLOR_RGB2BGR))
