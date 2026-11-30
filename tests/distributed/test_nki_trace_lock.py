"""Device test: the cross-rank NKI trace lock across real ranks.

Four ranks run the same NKI kernel at once with the trace cache on. Then four new ranks
run it again with the filled trace cache. On the empty cache the ranks wait on the lock,
and the lock holders never overlap. On the filled cache no rank takes the lock.
"""

import itertools
import json
import os

import nki
import nki.isa as nisa
import nki.language as nl
import pytest

from tests.distributed.utils import DistributedTester

_WORLD = 4


@nki.jit
def scale_copy(x):
    x_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sbuf, src=x)
    y_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y_sbuf, data=x_sbuf, op0=nl.multiply, operand0=3.0)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y_sbuf)
    return out


def _rank_fn(rank, world_size, func_args):
    import time

    import torch
    import torch.distributed as dist

    from torch_neuronx import nki_kernel

    events = {"lock": []}
    real_lock = nki_kernel.FileLock

    class RecordingLock:
        def __init__(self, path, *args, **kwargs):
            self._lock = real_lock(path, *args, **kwargs)

        def __enter__(self):
            self._lock.__enter__()
            self._start = time.time()
            return self

        def __exit__(self, *exc):
            events["lock"].append([self._start, time.time()])
            return self._lock.__exit__(*exc)

    nki_kernel.FileLock = RecordingLock
    x = torch.arange(128 * 512, dtype=torch.float32).reshape(128, 512)
    dist.barrier()
    out = scale_copy(x.to("neuron")).cpu()
    events["correct"] = bool(torch.equal(out, x * 3.0))
    with open(os.path.join(func_args["out_dir"], f"rank{rank}.json"), "w") as f:
        json.dump(events, f)


def _run_round(process_index, cache_dir, out_dir):
    os.makedirs(out_dir)
    # Only the trace cache carries over to the next round.
    os.environ.update(
        NKI_ENABLE_TRACE_CACHE="1",
        NKI_TRACE_CACHE_URL=os.path.join(cache_dir, "trace"),
        TORCH_NEURONX_HLO_CACHE_DIR=os.path.join(out_dir, "hlo"),
        TORCH_NEURONX_NEFF_CACHE_DIR=os.path.join(out_dir, "neff"),
    )
    DistributedTester(world_size=_WORLD, process_index=process_index).run_test(
        _rank_fn, out_dir=out_dir
    )
    return [json.load(open(os.path.join(out_dir, f"rank{r}.json"))) for r in range(_WORLD)]


@pytest.fixture
def process_index(worker_id, monkeypatch):
    index = int(worker_id[2:]) if worker_id != "master" else 0
    port = int(os.environ.get("NEURON_RT_PORT", "2025"))
    monkeypatch.setenv("NEURON_RT_ROOT_COMM_ID", f"localhost:{port + index}")
    for name in (
        "NKI_ENABLE_TRACE_CACHE",
        "NKI_TRACE_CACHE_URL",
        "TORCH_NEURONX_HLO_CACHE_DIR",
        "TORCH_NEURONX_NEFF_CACHE_DIR",
    ):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    return index


def test_trace_lock_miss_serializes_and_hit_skips_lock(tmp_path, process_index):
    cache_dir = str(tmp_path / "cache")
    cold = _run_round(process_index, cache_dir, str(tmp_path / "cold"))
    assert all(r["correct"] for r in cold)
    lockers = [r for r in cold if r["lock"]]
    assert len(lockers) >= 2, "the ranks did not wait on the lock for the first trace"
    held = sorted(iv for r in cold for iv in r["lock"])
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(held)), held

    warm = _run_round(process_index, cache_dir, str(tmp_path / "warm"))
    assert all(r["correct"] for r in warm)
    assert all(not r["lock"] for r in warm), "a rank took the lock on a trace cache hit"
