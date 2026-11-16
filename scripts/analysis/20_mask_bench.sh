#!/bin/bash
# Mask-generation cost on the GPU: SAM2.1 large vs tiny, every frame vs one frame per latent frame (stride 4).
# usage: VRC_GPU=<idx> scripts/analysis/20_mask_bench.sh <scene> "<object text>"     (runs under the shared GPU lock)
cd "$(dirname "$0")/../.."
X=$1; TXT=$2; export CUDA_VISIBLE_DEVICES=${VRC_GPU:?set VRC_GPU} HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4
for cfg in large:1 large:4 tiny:1 tiny:4; do
  m=${cfg%:*}; k=${cfg#*:}
  .venv/bin/python scripts/16_auto_mask.py --frames outputs/$X/passA.npz --text "$TXT" --grid 41,30,52 --prompt_frames 0,mid,last \
     --device cuda --sam2 facebook/sam2.1-hiera-$m --frame_stride $k --out caches/masks/bench/${X}_${m}_s$k.pt > logs/20_${X}_${m}_s$k.log 2>&1 \
     && grep -h "^\[time\]\|^\[mask\]" logs/20_${X}_${m}_s$k.log | sed "s/^/$X $m stride$k: /" || echo "$X $m stride$k FAILED: $(tail -1 logs/20_${X}_${m}_s$k.log)"
done
