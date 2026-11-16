"""T0-2: plain Wan2.1-1.3B generation (no hooks). Saves video, final latents, timing. --repeat 2 checks determinism."""
import os
import time
from _common import base_parser, setup, ROOT

p = base_parser("baseline generation")
p.add_argument("--repeat", type=int, default=1)
args = p.parse_args()
cfg, out_dir = setup(args)

import torch  # noqa: E402
from vrc.model import load_pipe, encode_prompts, generate_latents, decode_latents, vram_peak_gb  # noqa: E402
from vrc.video_io import save_video, save_json  # noqa: E402
from vrc.metrics import psnr  # noqa: E402

t0 = time.time()
pipe = load_pipe(cfg)
print(f"[load] {time.time()-t0:.1f}s, tokens={cfg.num_tokens} grid={cfg.grid}")
pe, ne = encode_prompts(pipe, args.prompt, cfg.negative)
print(f"[encode] prompt_embeds {tuple(pe.shape)} {pe.dtype}")

results, prev = [], None
for r in range(args.repeat):
    torch.cuda.reset_peak_memory_stats()
    latents, dt = generate_latents(pipe, cfg, pe, ne)
    frames = decode_latents(pipe, latents)
    name = "baseline" if r == 0 else f"baseline_rep{r}"
    save_video(frames, os.path.join(out_dir, f"{name}.mp4"))
    torch.save(latents.cpu(), os.path.join(out_dir, f"{name}_latents.pt"))
    rec = dict(run=r, gen_time_s=dt, peak_vram_gb=vram_peak_gb(), frames=frames.shape)
    if prev is not None:
        rec["psnr_vs_run0"] = psnr(prev, frames)
        rec["max_abs_diff_vs_run0"] = int(abs(prev.astype(int) - frames.astype(int)).max())
    print("[gen]", rec)
    results.append(rec)
    prev = frames if prev is None else prev

save_json(dict(prompt=args.prompt, cfg=cfg.to_dict(), results=results), os.path.join(out_dir, "baseline_meta.json"))
print("[done]", out_dir)
