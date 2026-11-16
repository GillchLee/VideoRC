"""Region cache files in the RegionCache schema: {prompt, region_name, hidden_state [T*L, K, C], indices [K], meta}."""
import os
import torch


def save_region_cache(path, prompt, region_name, hidden_tlkc, indices, meta, hidden_uncond_tlkc=None):
    T, L, K, C = hidden_tlkc.shape
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    d = {"prompt": prompt, "region_name": region_name,
         "hidden_state": hidden_tlkc.reshape(T * L, K, C).contiguous(),
         "indices": indices.cpu().long(),
         "meta": dict(meta, num_steps=T, num_layers=L, region_len=K, hidden_dim=C)}
    torch.save(d, path)
    size = os.path.getsize(path)
    if hidden_uncond_tlkc is not None:   # sidecar file keeps peak RAM at one tensor
        torch.save({"hidden_state_uncond": hidden_uncond_tlkc.reshape(T * L, K, C).contiguous()}, path + ".uncond")
        size += os.path.getsize(path + ".uncond")
    return size


def load_region_cache(path, num_layers=30, mmap=True):
    d = torch.load(path, map_location="cpu", mmap=mmap)
    hs, idx = d["hidden_state"], d["indices"]
    TL, K, C = hs.shape
    assert TL % num_layers == 0, (TL, num_layers)
    d["hidden_uncond"] = None
    if os.path.exists(path + ".uncond"):
        du = torch.load(path + ".uncond", map_location="cpu", mmap=mmap)
        d["hidden_uncond"] = du["hidden_state_uncond"].view(TL // num_layers, num_layers, K, C)
    return hs.view(TL // num_layers, num_layers, K, C), idx, d


def sink_to_tensor(sink, num_steps, blocks):
    """dict[(step, block)] -> [T, L, K, C] (blocks in the given order)."""
    rows = []
    for t in range(num_steps):
        rows.append(torch.stack([sink[(t, b)] for b in blocks], 0))
    return torch.stack(rows, 0)


_FD = {}   # data_ptr -> fd of the backing file (kept open so flush works after the path is unlinked)


def file_backed_buffer(path, shape, dtype=torch.bfloat16):
    """Preallocate a file-backed CPU tensor (page-cache managed) for large record/merge buffers.
    Caller may unlink `path` right away; call flush_buffer(t) periodically so dirty pages get written back and
    dropped (a shared machine OOM-kills the process when tens of GB of dirty pages pile up)."""
    import numpy as np
    n = int(np.prod(shape))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(n * torch.tensor([], dtype=dtype).element_size())
    t = torch.from_file(path, shared=True, size=n, dtype=dtype).view(*shape)
    _FD[t.data_ptr()] = os.open(path, os.O_RDWR)
    return t


def _is_file_backed(ptr):
    """True if address `ptr` lies in a file mapping of this process (also an unlinked file: '/path (deleted)')."""
    with open("/proc/self/maps") as f:
        for line in f:
            rng, _, rest = line.partition(" ")
            a, b = rng.split("-")
            if int(a, 16) <= ptr < int(b, 16):
                cols = rest.split(None, 4)
                return len(cols) == 5 and cols[4].startswith("/")
    return False


def unmap_pages(t):
    """madvise(MADV_DONTNEED) on a tensor's FILE-BACKED storage: drops the mapping's resident pages (they are re-faulted
    from the file on the next access). fadvise alone cannot evict pages that are still mapped, so RSS stays huge without this.
    Ordinary (heap / pinned) tensors are left alone and False is returned: DONTNEED would zero their contents."""
    import ctypes
    global _LIBC
    st = t.untyped_storage(); ptr, n = st.data_ptr(), st.nbytes()
    if n == 0 or not _is_file_backed(ptr):
        return False
    if "_LIBC" not in globals():
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    pg = 4096; start = (ptr + pg - 1) // pg * pg; end = (ptr + n) // pg * pg
    if end > start:
        _LIBC.madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), 4)   # MADV_DONTNEED = 4
    return True


def flush_buffer(t, drop=True):
    """Write back the dirty pages of a file-backed buffer and (optionally) drop them from RAM (unmap + fadvise)."""
    fd = _FD.get(t.data_ptr())
    if fd is None:
        return False
    os.fsync(fd)
    if drop:
        unmap_pages(t)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    return True


def drop_source(t, path=None):
    """Drop the resident pages of an mmap'ed (read-only) source cache tensor, and its page-cache pages if `path` is given."""
    unmap_pages(t)
    if path:
        drop_file_pages(path)


class BufferFlusher:
    """Background flush of file-backed buffers, triggered once per step from RCState.on_forward (step change)."""
    def __init__(self, buffers):
        self.buffers, self._th, self.calls = [b for b in buffers if b is not None], None, 0

    def __call__(self):
        import threading
        if self._th is not None and self._th.is_alive():
            return                     # previous flush still running: skip (next step will catch up)
        self._th = threading.Thread(target=lambda: [flush_buffer(b) for b in self.buffers], daemon=True)
        self._th.start(); self.calls += 1

    def finish(self):
        if self._th is not None:
            self._th.join()
        for b in self.buffers:
            flush_buffer(b)


def drop_file_pages(path):
    """Drop a file's clean page-cache pages (keeps the process RSS small while streaming large caches)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class LazyMerge:
    """Step-wise merged view over several mmap'ed region caches: lm[t] -> [L, K, C] (rows in ascending token order).
    Nothing is materialized; step-wise consumers (TemporalDeltaCache, DeltaQuantCache) read one step at a time.
    `paths`: source files whose clean pages are dropped after each step."""
    def __init__(self, hs_list, masks, dest, paths=()):   # paths: files behind hs_list (page-cache drop after each step)
        T, L, _, C = hs_list[0].shape
        self.T, self.L, self.C, self.dtype, self.device = T, L, C, hs_list[0].dtype, torch.device("cpu")
        self.parts, o = [], 0
        for hs, m in zip(hs_list, masks):
            k = int(m.sum()); self.parts.append((hs, m, dest[o:o + k])); o += k
        self.K = o; self.shape = (T, L, self.K, C); self.paths = list(paths)

    def numel(self):
        return self.T * self.L * self.K * self.C

    def __len__(self):
        return self.T

    def __getitem__(self, t):
        assert isinstance(t, int), "LazyMerge supports step indexing only"
        out = torch.empty(self.L, self.K, self.C, dtype=self.dtype)
        for hs, m, pos in self.parts:
            out.index_copy_(1, pos, hs[t][:, m, :])
            unmap_pages(hs)
        for pth in self.paths:
            drop_file_pages(pth)
        return out
