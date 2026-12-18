"""Unit tests for runtime-setup helpers in torch_neuronx.distributed.backend.

Covers the helpers still used by the C++ NeuronBackend factory
(`_create_neuron_process_group`):
  - `_neuron_runtime_setup`
  - `_set_root_comm_id`
  - `_set_rt_visible_cores`

Also covers the shutdown hook that the module registers: it stops the tensor release on
watchdog threads before interpreter finalization.

The Python `ProcessGroupNeuron` class and its tests were removed when the
backend was migrated to C++ (`NeuronBackend`). End-to-end coverage of the
new backend lives in `test_process_group_neuron.py` (requires WORLD_SIZE>=2).
"""

import errno
import os
import signal
import socket
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

import torch_neuronx
from tests.distributed.utils import _get_worker_port, get_free_port
from tests.utils.neuron_test_utils import get_pytest_worker_index, get_rank_core
from torch_neuronx.distributed import backend
from torch_neuronx.distributed.backend import (
    _neuron_runtime_setup,
    _set_root_comm_id,
    _set_rt_visible_cores,
)


@patch("torch_neuronx.is_neuron_runtime_initialized", return_value=False)
@patch("torch_neuronx._C._nrt_barrier")
def test_set_root_comm_id(mock_barrier, mock_is_neuron_runtime_initialized):
    store = MagicMock()

    _set_root_comm_id(0, 0, 2, store)
    assert store.set.call_count == 1
    assert store.set.call_args[0][0] == "NEURON_RT_PORT"
    actual_port = store.set.call_args[0][1]

    store.get.return_value = actual_port.encode()

    _set_root_comm_id(1, 1, 2, store)
    assert os.environ.get("NEURON_RT_ROOT_COMM_ID") == f"localhost:{actual_port}"


def test_root_port_stays_bound():
    """Keep the port reserved across successive runtime listeners."""
    store = MagicMock()
    _set_root_comm_id(0, 0, 2, store)
    port = store.set.call_args[0][1]
    assert backend._hold_root_port() == port
    assert backend._ROOT_PORT_HOLD.getsockname()[0] == "0.0.0.0"
    address = ("127.0.0.1", int(port))
    for _ in range(2):
        with socket.socket() as client:
            client.settimeout(1)
            assert client.connect_ex(address) == errno.ECONNREFUSED
        for reuse_addr in (False, True):
            with socket.socket() as other, pytest.raises(OSError) as error:
                if reuse_addr:
                    other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                other.bind(address)
            assert error.value.errno == errno.EADDRINUSE
        with socket.socket() as nrt:
            nrt.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            nrt.bind(address)
            nrt.listen()
            with socket.create_connection(address, timeout=1):
                pass


@patch("socket.gethostbyname", return_value="192.168.1.100")
@patch("socket.gethostname", return_value="worker1")
def test_set_rt_visible_cores_tcp_method(mock_hostname, mock_gethostbyname):
    store = MagicMock()

    def mock_store_get(key):
        worker_map = {
            "worker_0": b"192.168.1.100:0",
            "worker_1": b"192.168.1.100:1",
            "worker_2": b"192.168.1.101:2",
            "worker_3": b"192.168.1.101:3",
        }
        if key in worker_map:
            return worker_map[key]
        raise Exception("Key not found")

    store.get.side_effect = mock_store_get

    local_rank, local_world_size = _set_rt_visible_cores(1, 4, store)

    assert local_rank == 1
    assert local_world_size == 2
    assert os.environ.get("NEURON_RT_VISIBLE_CORES") == "1"


def test_set_rt_visible_cores_with_env_vars():
    os.environ["LOCAL_RANK"] = "2"
    os.environ["LOCAL_WORLD_SIZE"] = "4"

    store = MagicMock()
    local_rank, local_world_size = _set_rt_visible_cores(0, 8, store)

    assert local_rank == 2
    assert local_world_size == 4
    assert os.environ.get("NEURON_RT_VISIBLE_CORES") == "2"

    del os.environ["LOCAL_RANK"]
    del os.environ["LOCAL_WORLD_SIZE"]


@patch("torch_neuronx.is_neuron_runtime_initialized", return_value=False)
@patch("torch_neuronx._lazy_init")
@patch("socket.gethostbyname", return_value="127.0.0.1")
@patch("socket.gethostname", return_value="localhost")
def test_neuron_runtime_setup_barrier_call(
    mock_hostname, mock_gethostbyname, mock_lazy_init, mock_is_neuron_runtime_initialized
):
    """Test that _neuron_runtime_setup calls barrier with correct parameters"""
    store = MagicMock()

    def mock_store_get(key):
        worker_map = {
            "worker_0": b"127.0.0.1:0",
            "worker_1": b"127.0.0.1:1",
            "worker_2": b"127.0.0.1:2",
            "worker_3": b"127.0.0.1:3",
            "NEURON_RT_PORT": b"12345",
        }
        return worker_map.get(key, b"")

    store.get.side_effect = mock_store_get
    store.set = MagicMock()

    with (
        patch.object(torch_neuronx._C, "_nrt_barrier") as mock_barrier,
        patch.object(torch_neuronx._C, "_set_world_size") as mock_set_world_size,
        patch.object(torch_neuronx._C, "_set_rank") as mock_set_rank,
        patch.object(torch_neuronx._C, "_set_local_world_size") as mock_set_local_world_size,
        patch.object(torch_neuronx._C, "_set_local_device_start_index") as mock_set_start,
        patch.object(torch_neuronx._C, "_vnc_count", return_value=1),
    ):
        _neuron_runtime_setup(rank=1, size=4, store=store)
        mock_set_world_size.assert_called_once_with(4)
        mock_set_rank.assert_called_once_with(1)
        mock_barrier.assert_called_once_with(0, 1, 4)
        mock_set_local_world_size.assert_called_once()
        mock_set_start.assert_called_once()


@patch("torch_neuronx.is_neuron_runtime_initialized", return_value=False)
@patch("torch_neuronx._lazy_init")
def test_neuron_runtime_setup_with_env_vars(mock_lazy_init, mock_is_neuron_runtime_initialized):
    """Test _neuron_runtime_setup with LOCAL_RANK/LOCAL_WORLD_SIZE set"""
    os.environ["LOCAL_RANK"] = "2"
    os.environ["LOCAL_WORLD_SIZE"] = "3"

    store = MagicMock()

    with (
        patch.object(torch_neuronx._C, "_nrt_barrier") as mock_barrier,
        patch.object(torch_neuronx._C, "_set_world_size") as mock_set_world_size,
        patch.object(torch_neuronx._C, "_set_rank") as mock_set_rank,
        patch.object(torch_neuronx._C, "_set_local_world_size") as mock_set_local_world_size,
        patch.object(torch_neuronx._C, "_set_local_device_start_index") as mock_set_start,
        patch.object(torch_neuronx._C, "_vnc_count", return_value=1),
    ):
        _neuron_runtime_setup(rank=5, size=6, store=store)

        mock_set_world_size.assert_called_once_with(6)
        mock_set_rank.assert_called_once_with(5)
        mock_set_local_world_size.assert_called_once_with(3)
        mock_set_start.assert_called_once_with(2)
        mock_barrier.assert_called_once_with(0, 5, 6)

    del os.environ["LOCAL_RANK"]
    del os.environ["LOCAL_WORLD_SIZE"]


def _topology_of_8_devices():
    """Return a neuron-ls topology of 8 devices with 12 CPUs each, devices 0-3 on NUMA node 0."""
    return {
        device: {
            "numa_node": device // 4,
            "bdf": f"{device:02x}:00.0",
            "cpu_affinity": f"{device * 12}-{device * 12 + 11}",
            "neuroncore_ids": list(range(device * 8, device * 8 + 8)),
        }
        for device in range(8)
    }


@pytest.mark.parametrize(("local_rank", "device"), [(0, 4), (5, 5), (15, 7)])
@patch("torch_neuronx.is_neuron_runtime_initialized", return_value=False)
@patch("torch_neuronx._lazy_init")
def test_runtime_setup_pins_to_the_device_of_the_visible_core(
    mock_lazy_init, mock_is_neuron_runtime_initialized, monkeypatch, local_rank, device
):
    """A job on visible cores 16-31 (LNC 2) pins each rank to its own device, not to core 0."""
    import torch_neuronx.numa as numa

    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "16")
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "16-31")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_NUMA_PIN", "1")
    monkeypatch.setattr(numa, "_discover_topology", _topology_of_8_devices)
    monkeypatch.setattr(numa, "_run_neuron_ls", lambda: None)
    monkeypatch.setattr(numa, "seed_topology", lambda output: None)
    pinned = []
    monkeypatch.setattr(numa, "_pin_all_threads", lambda cpus: pinned.append(cpus) or 1)
    monkeypatch.setattr(numa._state, "numa_pinned", False)

    with (
        patch.object(torch_neuronx._C, "_nrt_barrier"),
        patch.object(torch_neuronx._C, "_set_world_size"),
        patch.object(torch_neuronx._C, "_set_rank"),
        patch.object(torch_neuronx._C, "_set_local_world_size"),
        patch.object(torch_neuronx._C, "_set_local_device_start_index"),
        patch.object(torch_neuronx._C, "_vnc_count", return_value=1),
    ):
        _neuron_runtime_setup(rank=local_rank, size=16, store=MagicMock())

    assert os.environ["NEURON_RT_VISIBLE_CORES"] == str(16 + local_rank)
    assert pinned == [list(range(device * 12, device * 12 + 12))]


@pytest.fixture(autouse=True)
def reset_global_state():
    from torch_neuronx import numa

    backend._WORLD_SIZE = None

    env_vars_to_clean = [
        "NEURON_RT_ROOT_COMM_ID",
        "NEURON_RT_VISIBLE_CORES",
        "NEURON_RT_PORT",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
    ]
    original_env = {}
    for var in env_vars_to_clean:
        original_env[var] = os.environ.get(var)
        if var in os.environ:
            del os.environ[var]

    yield

    backend._WORLD_SIZE = None
    if backend._ROOT_PORT_HOLD is not None:
        backend._ROOT_PORT_HOLD.close()
        backend._ROOT_PORT_HOLD = None
    numa._seeded_neuron_ls_output = numa._UNSEEDED
    numa._discover_topology.cache_clear()
    for var in env_vars_to_clean:
        if var in os.environ:
            del os.environ[var]
        if original_env[var] is not None:
            os.environ[var] = original_env[var]


# Record the atexit hooks that the import of the backend registers.
_HOOK_CHECK_PROG = r"""
import atexit

registered = []
_register = atexit.register


def _record(func, *args, **kwargs):
    registered.append(func)
    return _register(func, *args, **kwargs)


atexit.register = _record
import torch_neuronx
import torch_neuronx.distributed.backend  # noqa: F401

print("HOOK_REGISTERED", torch_neuronx._C._stop_watchdog_thread_releases in registered)
"""


def test_shutdown_hook_stops_watchdog_releases():
    """The import of the backend registers the atexit hook that stops watchdog-thread releases."""
    result = subprocess.run(
        [sys.executable, "-c", _HOOK_CHECK_PROG],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "HOOK_REGISTERED True" in result.stdout, result.stdout[-3000:] + result.stderr[-3000:]


# Each rank issues an async all_reduce from an atexit hook and does not wait for it. A C sleep
# then holds the GIL, so the watchdog thread waits for the GIL until finalization starts.
_EXIT_RANK_PROG = r"""
import atexit
import ctypes

# Register the hooks before the imports. atexit runs the last registered hook first: the hooks
# of the imports, then issue_last(), then the sleep. Python code after the sleep gives the GIL
# to the watchdog thread before finalization starts. Then the abort does not occur.
atexit.register(ctypes.PyDLL(None).sleep, 3)
atexit.register(lambda: issue_last())

import os

import torch
import torch.distributed as dist
import torch_neuronx  # noqa: F401

dist.init_process_group(backend="neuron")
dev = torch.device("neuron", int(os.environ["RANK"]))
dist.all_reduce(torch.ones(1024, device=dev))
torch.neuron.synchronize()
keep = []


def issue_last():
    t = torch.ones(1024, device=dev)
    dist.all_reduce(t, async_op=True)
    keep.append(t)
"""


@pytest.mark.neuron_cores(2)
def test_async_collective_at_exit_does_not_abort():
    """A rank exits with code 0 when the watchdog completes a collective at interpreter exit.

    The release of the collective's tensors can take the GIL. Python 3.13 and earlier end a
    thread that waits for the GIL after finalization starts. The forced unwind of the watchdog
    thread aborts the rank with SIGABRT. Python 3.14 blocks the thread instead, so only Python
    3.13 and earlier can show the abort.
    """
    port = _get_worker_port(get_pytest_worker_index())
    root_comm = f"localhost:{get_free_port()}"
    procs = []
    for rank in range(2):
        env = dict(
            os.environ,
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            WORLD_SIZE="2",
            LOCAL_WORLD_SIZE="2",
            MASTER_ADDR="localhost",
            MASTER_PORT=port,
            NEURON_RT_VISIBLE_CORES=str(get_rank_core(rank)),
            NEURON_RT_ROOT_COMM_ID=root_comm,
        )
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", _EXIT_RANK_PROG],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    outputs = []
    for proc in procs:
        try:
            outputs.append(proc.communicate(timeout=600)[0])
        except subprocess.TimeoutExpired:
            # SIGINT lets the runtime release the device.
            for p in procs:
                p.send_signal(signal.SIGINT)
            # Reap the ranks that did not exit yet, and show what all ranks printed.
            for p in procs[len(outputs) :]:
                try:
                    outputs.append(p.communicate(timeout=120)[0])
                except subprocess.TimeoutExpired:
                    outputs.append("<no exit 120 s after SIGINT>")
            pytest.fail(
                "a rank did not exit in 600 s. Output:\n"
                + "\n".join(out[-3000:] for out in outputs)
            )
    codes = [proc.returncode for proc in procs]
    assert codes == [0, 0], f"rank exit codes {codes} (-6 is SIGABRT). Output:\n" + "\n".join(
        out[-3000:] for out in outputs
    )
