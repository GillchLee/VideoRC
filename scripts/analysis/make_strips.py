"""Build side-by-side frame strips (rows = videos, cols = frames) for visual comparison."""
import sys, os, numpy as np
from PIL import Image
out = sys.argv[1]; paths = sys.argv[2:]
sel = [0, 8, 16, 24, 32]
rows = []
for p in paths:
    f = np.load(p)["frames"]
    rows.append(np.concatenate([f[min(i, f.shape[0]-1)] for i in sel], 1))
img = np.concatenate(rows, 0)
Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2)).save(out)
print("saved", out, img.shape)
