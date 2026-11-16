"""Token-mask agreement: IoU / precision / recall of candidate masks against a reference mask (same grid), plus cover %."""
import argparse, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
p = argparse.ArgumentParser(); p.add_argument("--ref", required=True); p.add_argument("--cands", required=True, help="comma list of mask .pt")
a = p.parse_args()
r = torch.load(a.ref, map_location="cpu"); grid = tuple(r["grid"]); N = grid[0] * grid[1] * grid[2]
R = torch.zeros(N, dtype=torch.bool); R[r["indices"]] = True
print(f"ref {os.path.basename(a.ref)}: cover {100*R.float().mean():.1f} %")
for c in a.cands.split(","):
    d = torch.load(c.strip(), map_location="cpu"); assert tuple(d["grid"]) == grid, (c, d["grid"], grid)
    C = torch.zeros(N, dtype=torch.bool); C[d["indices"]] = True
    inter, uni = (C & R).sum().item(), (C | R).sum().item()
    print(f"{os.path.basename(c):28s} cover {100*C.float().mean():5.1f} %  IoU {inter/max(uni,1):.3f}  prec {inter/max(C.sum().item(),1):.3f}  rec {inter/max(R.sum().item(),1):.3f}")
