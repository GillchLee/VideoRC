"""Convert fp16 region caches (first-wins merge of every listed cache) into one quantized .qpt file, built on the GPU."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vrc import gpu
p = argparse.ArgumentParser()
p.add_argument("--caches", required=True); p.add_argument("--out", required=True)
p.add_argument("--modes", default="tdelta:int6_g64,delta:int6_g64"); p.add_argument("--min_free_gb", type=float, default=22)
a = p.parse_args()
gpu.select_gpu(a.min_free_gb, 5)
import torch
from vrc.cache_io import load_region_cache, LazyMerge, unmap_pages
from vrc.quant import build_quant_pair, save_qcache
t0 = time.time()
hs_list, hsu_list, idx_list, metas = [], [], [], []
for path in a.caches.split(","):
    hs, idx, d = load_region_cache(path.strip(), 30)
    hs_list.append(hs); hsu_list.append(d["hidden_uncond"]); idx_list.append(idx); metas.append(d)
N = max(int(i.max()) for i in idx_list) + 1
seen = torch.zeros(N, dtype=torch.bool); masks = []
for idx in idx_list:
    m = ~seen[idx]; masks.append(m); seen[idx[m]] = True
ridx, order = torch.sort(torch.cat([i[m] for i, m in zip(idx_list, masks)])); dest = torch.empty_like(order); dest[order] = torch.arange(ridx.numel())
paths = [p_.strip() for p_ in a.caches.split(",")]; paths += [p_ + ".uncond" for p_ in paths if os.path.exists(p_ + ".uncond")]
lm = LazyMerge(hs_list, masks, dest, paths); lmu = LazyMerge(hsu_list, masks, dest, paths) if all(h is not None for h in hsu_list) else None
cm, um = a.modes.split(",")
qc, qcu = build_quant_pair(lm, lmu, cm, um, device="cuda", spill_dir=a.out + ".steps")
meta = dict(metas[0]["meta"]); meta.update(source="11_quantize_cache", source_caches=paths)
gb = save_qcache(a.out, metas[0]["prompt"], "__all__", qc, qcu, ridx, meta) / 1e9
print(f"[quantize] {a.out}: K={ridx.numel()} tokens, {gb:.2f} GB (fp16 {lm.numel()*2*(2 if lmu else 1)/1e9:.1f} GB), {time.time()-t0:.0f} s, modes {a.modes}")
