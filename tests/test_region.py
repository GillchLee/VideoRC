"""vrc.region: region selection rule and token <-> pixel mask geometry."""
import torch

from vrc import region


def test_select_region_threshold_and_min_patches():
    s = torch.tensor([0.0, 0.1, 0.5, 1.0, 0.19, 0.2])
    assert region.select_region(s, score_ratio=0.2, min_patches=2).tolist() == [2, 3, 5]
    assert region.select_region(s, score_ratio=0.9, min_patches=3).tolist() == [2, 3, 5]      # too few -> top-k, sorted
    assert region.select_region(torch.zeros(6), 0.2, 2).numel() == 2


def test_patch_scores_averages_token_columns():
    probs = torch.tensor([[0.1, 0.3, 0.5], [0.2, 0.2, 0.8]])
    assert torch.allclose(region.patch_scores(probs, [1, 2]), torch.tensor([0.4, 0.5]))


def test_token_mask_to_pixel_mask():
    grid = (3, 2, 4)                                   # latent frames, rows, cols  -> 9 video frames (1 + 4 per latent)
    idx = torch.tensor([0, 4 + 3, 2 * 8 + 5])          # (f0,r0,c0), (f0,r1,c3), (f2,r1,c1)
    m3 = region.indices_to_mask3d(idx, grid)
    assert m3.shape == grid and int(m3.sum()) == 3 and m3[0, 1, 3] and m3[2, 1, 1]
    pm = region.mask3d_to_pixel(m3, num_frames=9, height=4, width=8)
    assert pm.shape == (9, 4, 8)
    assert pm[0, :2, :2].all() and pm[0, 2:, 6:].all() and int(pm[0].sum()) == 8      # frame 0 <- latent 0
    assert not pm[1:5].any()                                                           # frames 1-4 <- latent 1 (empty)
    assert all(pm[p, 2:, 2:4].all() and int(pm[p].sum()) == 4 for p in range(5, 9))    # frames 5-8 <- latent 2
