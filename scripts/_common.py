"""Shared CLI setup: path, GPU selection (before torch import), arg parsing."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# Output / cache roots. Default <ROOT>/outputs and <ROOT>/caches; VRC_OUTPUTS / VRC_CACHES move them (e.g. a separate
# experiment folder, or caches on a larger disk). Unset = the old behaviour.
OUTPUTS = os.environ.get("VRC_OUTPUTS") or os.path.join(ROOT, "outputs")
CACHES = os.environ.get("VRC_CACHES") or os.path.join(ROOT, "caches")
from vrc import gpu  # noqa: E402


def base_parser(desc=""):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--prompt", default="A cat sitting on a wooden desk, cinematic lighting")
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--ext_from", type=int, default=None, help="temporal extension: this run's first <ext_from> frames reuse the noise of the <ext_from>-frame run (same seed)")
    p.add_argument("--cfg_steps", default=None, help="'a-b': uncond branch (CFG) only on these steps (guidance interval); default every step")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flow_shift", type=float, default=3.0, help="3.0 for Wan2.1 480p; Wan2.2-5B recommends 5.0")
    p.add_argument("--model", default="wan21_1.3b", help="wan21_1.3b | wan22_5b")
    p.add_argument("--tag", default="run")
    p.add_argument("--min_free_gb", type=float, default=30.0)
    p.add_argument("--max_util", type=int, default=5)
    return p


def setup(args):
    """Select GPU, then import torch-dependent modules. Returns (cfg, out_dir)."""
    gpu.select_gpu(args.min_free_gb, args.max_util)
    from vrc.model import GenConfig
    cfg = GenConfig(height=args.height, width=args.width, num_frames=args.frames, steps=args.steps,
                    guidance=args.guidance, seed=args.seed, flow_shift=args.flow_shift, model=args.model,
                    cfg_steps=args.cfg_steps, ext_from=args.ext_from)
    out_dir = os.path.join(OUTPUTS, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    return cfg, out_dir
