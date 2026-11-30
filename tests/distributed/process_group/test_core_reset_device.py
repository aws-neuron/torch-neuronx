"""Device tests: the LNC2 ranks of each trn2 device get one core reset from one helper."""

import json
import os
import subprocess
import sys

import pytest

from tests.distributed.utils import _get_worker_port
from tests.utils.neuron_test_utils import (
    get_core_start_index,
    get_pytest_worker_index,
    get_rank_core,
)

CORES_PER_DEVICE = 4


# The launcher env must be set before the import, so each rank is a new interpreter.
_WORKER = """
import json, os, sys
import torch
import torch.distributed as dist
import torch_neuronx
from torch_neuronx.distributed import core_reset

rank = int(os.environ["RANK"])
helper_calls, reset_env = [], []
wait_helper, lazy_init = core_reset.wait_reset_helper, torch_neuronx._lazy_init

def spy_helper(proc, cores):
    ok = wait_helper(proc, cores)
    helper_calls.append((cores, ok))
    return ok

def spy_lazy_init():
    reset_env.append(os.environ.get("NEURON_RT_RESET_CORES"))
    lazy_init()

core_reset.wait_reset_helper = spy_helper
torch_neuronx._lazy_init = spy_lazy_init
dist.init_process_group(backend="neuron")
t = torch.full((8,), float(rank + 1), device="neuron")
dist.all_reduce(t)
result = [helper_calls, reset_env, t.cpu().tolist(), os.environ.get("NEURON_RT_RESET_CORES")]
with open(sys.argv[1], "w") as f:
    json.dump(result, f)
dist.destroy_process_group()
"""


# No process group: the first Neuron tensor starts the runtime from C++, which waits for the helper.
_TENSOR_WORKER = """
import json, os, sys
import torch
import torch_neuronx
from torch_neuronx.distributed import core_reset

planned = core_reset._pending_reset is not None
os.environ["NEURON_RT_VISIBLE_CORES"] = sys.argv[2]
t = torch.ones(8, device="neuron") * (int(os.environ["LOCAL_RANK"]) + 1)
with open(sys.argv[1], "w") as f:
    json.dump([planned, t.cpu().tolist()], f)
"""


def _launch_env(world, tmp_path):
    start = get_core_start_index()
    if os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") != "2" or start % CORES_PER_DEVICE:
        pytest.skip("Needs an LNC2 core window at a trn2 device boundary.")
    assert get_rank_core(world - 1) == start + world - 1
    env = dict(os.environ)
    for key in (
        "NEURON_RT_NUM_CORES",
        "NEURON_RT_RESET_CORES",
        "TORCH_NEURONX_COALESCED_CORE_RESET",
    ):
        env.pop(key, None)
    env.update(
        MASTER_ADDR="localhost",
        MASTER_PORT=_get_worker_port(get_pytest_worker_index()),
        WORLD_SIZE=str(world),
        LOCAL_WORLD_SIZE=str(world),
        NEURON_RT_VISIBLE_CORES=f"{start}-{start + world - 1}",
        TMPDIR=str(tmp_path),
    )
    return start, env


def _run(world, tmp_path):
    start, env = _launch_env(world, tmp_path)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(tmp_path / f"rank{rank}.json")],
            env=dict(env, RANK=str(rank), LOCAL_RANK=str(rank)),
        )
        for rank in range(world)
    ]
    for proc in procs:
        assert proc.wait(timeout=300) == 0
    calls = []
    for rank in range(world):
        with open(tmp_path / f"rank{rank}.json") as f:
            helper_calls, reset_env, values, env_after = json.load(f)
        assert reset_env == ["0"]
        assert values == [float(world * (world + 1) // 2)] * 8
        assert env_after is None
        calls += [tuple(call) for call in helper_calls]
    return start, calls


@pytest.mark.neuron_cores(4)
def test_one_helper_reset_per_device(tmp_path):
    start, calls = _run(4, tmp_path)
    assert calls == [(f"{start}-{start + 3}", True)]


@pytest.mark.neuron_cores(8)
def test_one_helper_per_device_for_two_devices(tmp_path):
    start, calls = _run(8, tmp_path)
    assert len(calls) == 2
    assert set(calls) == {(f"{start}-{start + 3}", True), (f"{start + 4}-{start + 7}", True)}


@pytest.mark.neuron_cores(4)
def test_tensor_without_process_group_waits_for_the_helper(tmp_path):
    start, env = _launch_env(4, tmp_path)
    env.pop("MASTER_PORT")
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _TENSOR_WORKER, str(tmp_path / f"rank{r}.json"), str(start + r)],
            env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
        )
        for r in range(4)
    ]
    for proc in procs:
        assert proc.wait(timeout=300) == 0
    for r in range(4):
        with open(tmp_path / f"rank{r}.json") as f:
            planned, values = json.load(f)
        assert planned
        assert values == [float(r + 1)] * 8
    claims = tmp_path / f"torch_neuronx_core_reset_{os.getuid()}"
    claim_files = [p for p in claims.iterdir() if not p.name.endswith(".lock")]
    assert len(claim_files) == 1
    assert claim_files[0].read_text().endswith(" ok")
