"""vrc.gpu: GPU selection policy for a shared server (never disturb other users' jobs)."""
import pytest

from vrc import gpu

GB = 1024


def _fake(monkeypatch, rows, busy_idx=()):
    """rows: (index, used_mb, util). Every GPU has 98 GB; GPUs in busy_idx have a compute process."""
    monkeypatch.setattr(gpu, "query", lambda: [dict(index=i, used_mb=u, total_mb=98 * GB, free_mb=98 * GB - u, util=ut) for i, u, ut in rows])
    monkeypatch.setattr(gpu, "busy_uuids", lambda: {f"GPU-{i}" for i in busy_idx})
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *a, **k: "".join(f"{i}, GPU-{i}\n" for i, _, _ in rows))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("VRC_GPU", "VRC_GPU_EXCLUSIVE", "VRC_GPU_EXCLUDE", "VRC_GPU_TIMEOUT_S", "VRC_GPU_AUTO", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)


def test_picks_emptiest_gpu(monkeypatch):
    _fake(monkeypatch, [(0, 40 * GB, 0), (1, 2 * GB, 0), (2, 10 * GB, 0)])
    assert gpu.pick(30)["index"] == 1


def test_skips_busy_or_small_gpus(monkeypatch):
    _fake(monkeypatch, [(0, 80 * GB, 0), (1, 10 * GB, 90), (2, 30 * GB, 3)])
    assert gpu.pick(30)["index"] == 2
    assert gpu.pick(90) is None
    _fake(monkeypatch, [(0, 500, 100)])                # stale utilization counter on an empty GPU still counts as idle
    assert gpu.pick(30)["index"] == 0


def test_exclude_list_is_never_used(monkeypatch):
    _fake(monkeypatch, [(0, 60 * GB, 0), (1, 0, 0)])
    monkeypatch.setenv("VRC_GPU_EXCLUDE", "1")
    assert gpu.pick(30)["index"] == 0
    monkeypatch.setenv("VRC_GPU_EXCLUDE", "0, 1")
    assert gpu.pick(30) is None


def test_exclusive_mode_avoids_gpus_with_any_process(monkeypatch):
    _fake(monkeypatch, [(0, 20 * GB, 0), (1, 30 * GB, 0), (2, 70 * GB, 0)], busy_idx=(0, 1))   # idle servers on 0 and 1
    assert gpu.pick(30)["index"] == 0                  # default: shares an idle GPU
    monkeypatch.setenv("VRC_GPU_EXCLUSIVE", "1")
    assert gpu.pick(20)["index"] == 2
    assert gpu.pick(30) is None                        # the only process-free GPU is too small


def test_select_gpu_sets_visible_device_and_times_out(monkeypatch):
    _fake(monkeypatch, [(0, 90 * GB, 0), (3, 0, 0)])
    assert gpu.select_gpu(30, log=lambda *_: None) == 3
    assert gpu.os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    monkeypatch.setenv("VRC_GPU_EXCLUDE", "3"); monkeypatch.delenv("CUDA_VISIBLE_DEVICES")   # a fresh process
    monkeypatch.setattr(gpu.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        gpu.select_gpu(30, timeout_s=-1, log=lambda *_: None)


def test_preset_cuda_visible_devices_is_kept(monkeypatch):
    monkeypatch.delenv("VRC_GPU", raising=False); monkeypatch.delenv("VRC_GPU_AUTO", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert gpu.select_gpu(log=lambda *_: None) is None
    assert gpu.os.environ["CUDA_VISIBLE_DEVICES"] == "3"
