# VideoRC — region cache reuse for multi-turn video editing

When a text-to-video diffusion transformer regenerates a video with a small prompt change
("a brown horse" → "a zebra"), most of the video stays the same. VideoRC stores the hidden states of the
source generation and, in the next turn, computes only the tokens inside an object mask; all other tokens
are copied from the cache. The method is RegionCache's, applied to video (see below).

Research code, tested only with Wan2.1-T2V-1.3B at 480×832 on a single GPU.

## Based on RegionCache

VideoRC applies the method of [RegionCache](https://github.com/hebutBryant/RegionCache), which reuses the
hidden states of unchanged image regions across turns of image editing with diffusion transformers, to
text-to-video generation with **Wan2.1-T2V-1.3B**. Taken from RegionCache:

- caching the hidden states of a generation and overwriting the rows of unchanged tokens in the next turn,
  while the changed tokens are recomputed and still attend to every token;
- regions from cross-attention maps of the prompt's noun phrases, and the cache point after self-attention
  (both available in `scripts/03_build_cache.py`, `--cache_point attn1`).

Added for video: block-output caching (frozen tokens also skip cross-attention and the FFN), separate caches
for the conditional and unconditional branches, quantized caches streamed from disk, object masks from
GroundingDINO + SAM2 tracking, and composition with MagCache step skipping. The RegionCache parts are
reimplemented here for diffusers' Wan transformer.

## How it works

1. **Build** (`scripts/03_build_cache.py`): generate the source video and record every token's block output
   at every block and step. The cache is quantized on the fly (int4 step deltas): about 95 GB for a
   161-frame video.
2. **Mask** (`scripts/16_auto_mask.py`): GroundingDINO finds the object named in text, SAM2 tracks it through
   the video, and the mask is mapped to latent tokens and dilated.
3. **Reuse** (`scripts/04_reuse.py`): regenerate with the edited prompt and the same seed. Tokens outside the
   mask are frozen to the cache and skip attention and the FFN. Tokens inside are computed normally.

The cache stores all tokens, so it does not need to know the next edit in advance.

## Results

161 frames (10 s), 30 steps. From-scratch generation of the edited prompt takes 250 s.

| edit | frozen tokens | reuse | speedup | preserved PSNR | + MagCache |
|---|---|---|---|---|---|
| surfer → jet ski | 95.0 % | 58.8 s | 4.25× | 48.2 dB | 5.38×, 41.1 dB |
| motocross → mountain bike | 92.0 % | 65.9 s | 3.80× | 43.5 dB | 5.10×, 38.3 dB |
| red → yellow sports car | 60.4 % | 140.1 s | 1.78× | 45.8 dB | 2.90×, 42.6 dB |
| brown horse → zebra | 65.6 % | 128.9 s | 1.94× | 48.6 dB | 3.11×, 44.3 dB |

Limits:

- Speedup follows the frozen fraction. Reading the cache costs a fixed ~31 s per run at this length.
- Times exclude mask creation (6–24 s on a GPU) and VAE decoding.
- Edits that change the object's shape do not fit a mask of the original object; colour and texture edits
  work best.
- An edit is a full new prompt plus the name of the object to replace.

## Usage

Alternatively, use the named Conda environment (the scene runner uses the current Python interpreter):

```bash
conda activate videorc
python -m pytest tests -q
python scripts/run_scenes.py horse161 --dry_run
```

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q          # CPU only, a few seconds
```

Model weights (Wan2.1, GroundingDINO, SAM2) are downloaded from Hugging Face on first use.
A 161-frame scene needs a GPU with about 70 GB free and about 100 GB of disk for the temporary cache.

```bash
.venv/bin/python scripts/run_scenes.py horse161 --dry_run    # print the commands
.venv/bin/python scripts/run_scenes.py horse161               # build -> mask -> edit -> delete the cache
.venv/bin/python scripts/summarize_long.py horse161           # result table
```

To add a scene, add an entry to `configs/scenes.json`: the source prompt, its noun phrases (`chunks`),
the edited prompt and the object to mask. Results are written to `outputs/<scene>/passA.mp4` (source),
`outputs/mt_<scene>_<variant>/reuse.mp4` (edit), `full.mp4` (from scratch) and `reuse_report.json`.

GPU jobs run one at a time and are retried on CUDA out-of-memory. On a shared machine, `scripts/local.env`
can make them wait for free host RAM or for an unused GPU (see `scripts/gpu_job.sh`).

## Layout

```
vrc/        library: model loading, hooks, sparse attention, cache quantization / loading / merging, masks, metrics
scripts/    03_build_cache, 16_auto_mask, 04_reuse (the three steps), run_scenes (all three per scene),
            01_baseline, 09_baseline_cache (step-caching baselines), 08_eval, summarize_long, track_results
scripts/analysis/   diagnostics and one-off studies
configs/    scenes and run settings
tests/      CPU tests (no GPU, no weights)
```

## Acknowledgements

The method comes from [RegionCache](https://github.com/hebutBryant/RegionCache). Also builds on Wan2.1 (via
diffusers), MagCache, GroundingDINO and SAM2.
