# Analysis and diagnostic scripts

Not part of the edit pipeline. They were used for studies during development and are kept runnable
(run them from the project root, e.g. `.venv/bin/python scripts/analysis/17_mask_eval.py --help`).

| script | purpose | GPU |
|---|---|---|
| `02_hook_check.py` | hooks in mode `off` reproduce the baseline video; record sanity | yes |
| `05_unit_reuse.py` | single-forward check of the sparse reuse path against the dense forward | yes |
| `06_diag_replay.py`, `07_unit_step0.py` | where a cond-only replay starts to diverge | yes |
| `10_region_mask.py` | mask from cross-attention maps (mean + Otsu + closing); superseded by `16_auto_mask.py` | no |
| `12_sam2_mask.py` | SAM2 mask prompted from the cross-attention mask; superseded by `16_auto_mask.py` | optional |
| `11_quantize_cache.py` | convert an fp16 cache into a quantized `.qpt` offline | yes |
| `13_entropy.py` | lossless-coding headroom of a `.qpt` cache | no |
| `14_temporal_redundancy.py`, `15_frame_axis_increments.py` | redundancy of cached states along the frame axis | no |
| `17_mask_eval.py` | IoU / precision / recall between token masks | no |
| `19_interior_psnr.py` | preserved-region PSNR by distance from the edit boundary | no |
| `20_mask_bench.sh` | mask-generation time: SAM2 large vs tiny, every frame vs stride 4 | yes |
| `bench_table.py`, `make_strips.py` | result table, frame strips for visual comparison | no |
