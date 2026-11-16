import json
import os
import numpy as np


def save_video(frames_u8, path_mp4, fps=16):
    os.makedirs(os.path.dirname(path_mp4) or ".", exist_ok=True)
    # not diffusers' export_to_video: it multiplies ndarray frames by 255 (expects float [0,1]), which wraps uint8
    # frames to (256 - x) % 256, i.e. a colour negative
    import imageio
    assert frames_u8.dtype == np.uint8, frames_u8.dtype
    with imageio.get_writer(path_mp4, fps=fps, quality=5, macro_block_size=16) as w:
        for fr in frames_u8:
            w.append_data(fr)
    np.savez_compressed(path_mp4.replace(".mp4", ".npz"), frames=frames_u8)


def load_frames(path):
    if path.endswith(".mp4"):
        path = path.replace(".mp4", ".npz")
    return np.load(path)["frames"]


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path) as f:
        return json.load(f)
