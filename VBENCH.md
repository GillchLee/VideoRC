# VBench / VBench-2.0 evaluation

Scores the pipeline's videos with [VBench](https://github.com/Vchitect/VBench) and VBench-2.0 (same repo,
`VBench-2.0/`), checked against commit `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`. The main question is
**reuse vs full**: how much video quality the region cache costs. The source video `passA` is shown for reference.

Per scene the evaluated videos are `passA` (`outputs/<scene>/passA.mp4`), `full` (`outputs/mt_<scene>_gd3/full.mp4`,
the edit generated from scratch, written by the `--time_full 1` variant) and one `reuse` per variant
(`outputs/mt_<scene>_<variant>/reuse.mp4`).

## Environments

VBench pins `transformers==4.33.2` and `numpy<2`; VBench-2.0 pins torch 2.5.1 + cu118, transformers 4.51 and mmcv 2.2.
The main env (`requirements.txt`: torch 2.11, transformers 5.22, numpy 2.4) cannot hold either, so each suite has its own
env. The main pipeline and the evaluation envs exchange only mp4 files and JSON.

| env | for | install |
|---|---|---|
| main | generation, `21_vbench.py stage` / `table`, `22_compare.py` | `requirements.txt` |
| `vbench` | VBench (v1) | `requirements-vbench.txt` (steps in its header), exact versions in `requirements-vbench.lock.txt` |
| `vbench2` | VBench-2.0 | `requirements-vbench2.txt` (3 stages in the file), exact versions in `requirements-vbench2.lock.txt` |

Both evaluation envs use torch 2.7.1 + cu128 instead of the official CUDA 11.8 / 12.1 builds: Blackwell GPUs (sm_120,
e.g. RTX PRO 6000) need CUDA >= 12.8. VBench's `setup.py` refuses such a torch, so the VBench clone is put on
`sys.path` (a `.pth` file) instead of `pip install vbench`. Create the envs with `conda create -p ... -c conda-forge
--override-channels` (or `python -m venv`) on a local disk; a venv cannot be created on an sshfs mount (no symlinks).

## Run

```bash
# 1. stage (main env, CPU): <stage>/videos/<scene>__{passA,full,<variant>__reuse}.mp4 + manifest.json + prompts.json
python scripts/21_vbench.py stage --scenes moon161 duck161 --variants gd3,kb2e,mag \
    --config configs/scenes_creative.json --stage outputs/vbench/creative
# 2. VBench (v1): 7 dimensions, one call per dimension over the folder
CUDA_VISIBLE_DEVICES=0 <envs>/vbench/bin/python scripts/21_vbench.py run --suite vbench \
    --stage outputs/vbench/creative --vbench_root <ext>/VBench
# 3. VBench-2.0: 4 dimensions, one call per video
CUDA_VISIBLE_DEVICES=0 <envs>/vbench2/bin/python scripts/21_vbench.py run --suite vbench2 \
    --stage outputs/vbench/creative --vbench_root <ext>/VBench/VBench-2.0
# 4. tables (any env): <stage>/table.md, table.json
python scripts/21_vbench.py table --stage outputs/vbench/creative
python scripts/summarize_long.py moon161 duck161 --vbench outputs/vbench/creative   # next to PSNR / CLIP
python scripts/22_compare.py moon161 --config configs/scenes_creative.json           # passA | full | reuse videos + strips
```

`run` skips dimensions that already have results (`--force` re-runs them), keeps going when one dimension fails,
and writes `<name>_error.json`. The GPU is chosen as in the other scripts (`vrc/gpu.py`); an explicit
`CUDA_VISIBLE_DEVICES` is kept as it is.

## Dimensions

VBench, run (`custom_input`, the video alone): subject_consistency, background_consistency, temporal_flickering,
motion_smoothness, dynamic_degree, aesthetic_quality, imaging_quality.

- imaging_quality is stored on VBench's 0–100 MUSIQ scale; the others are 0–1.
- temporal_flickering is computed without VBench's `static_filter.py`. The official protocol scores static-camera
  prompts only, so here camera and object motion lower the score.

VBench, not run (reasons also in `vrc/vbench_io.py: VBENCH_EXCLUDED`):

| dimension | reason |
|---|---|
| object_class, multiple_objects, color, spatial_relationship, scene, appearance_style | need the class / colour / relation / scene / style label of the official prompt suite; `custom_input` rejects them |
| human_action | accepted by `custom_input`, but checks the Kinetics-400 action named in the prompt; these prompts are not Kinetics actions |
| temporal_style, overall_consistency | accepted, but ViCLIP text–video scores against the prompt; prompt-dependent and close to the existing CLIP score |

VBench-2.0 `custom_input` allows 5 of its 18 dimensions; 4 are run:

| dimension | how to read it here |
|---|---|
| Multi-View_Consistency | scored only when CoTracker classifies the camera as orbiting, otherwise n/a |
| Human_Identity | scored only when RetinaFace finds exactly one face in frame 0 and >= 20 valid frames, otherwise n/a |
| Human_Clothes | LLaVA-Video yes/no → 1 / 0, n/a if not one person. Unreliable without people (a synthetic red-ball clip scored 1) |
| Human_Anatomy | 1 − abnormal / detected people; also 1.0 when no person is detected |

Not run: Diversity (needs >= 20 videos per prompt; each method has one), and the other 13 dimensions
(Composition, Dynamic_Attribute, Dynamic_Spatial_Relationship, Instance_Preservation, Complex_Plot, Complex_Landscape,
Motion_Rationality, Motion_Order_Understanding, Mechanics, Thermotics, Material, Camera_Motion, Human_Interaction),
which `custom_input` rejects because they are scored against the official prompt suite.

VBench-2.0 aggregates divide by the number of applicable videos and raise `ZeroDivisionError` when there are none,
so `21_vbench.py` runs it one video at a time. It records `n/a` only when that error comes from the official
aggregate line; any other error is recorded as `error`.
