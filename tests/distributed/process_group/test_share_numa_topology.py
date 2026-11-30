"""Unit tests for sharing one neuron-ls result between the local ranks of a host."""

import os
from unittest.mock import MagicMock, patch

import pytest

import torch_neuronx.numa
from torch_neuronx.distributed import backend

_ENV = (
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "NEURON_NUMA_PIN",
    "NEURON_RT_VISIBLE_CORES",
    "NEURON_RT_ROOT_COMM_ID",
)


@pytest.fixture(autouse=True)
def _clean_env():
    saved = {k: os.environ.pop(k, None) for k in _ENV}
    torch_neuronx.numa._seeded_neuron_ls_output = torch_neuronx.numa._UNSEEDED
    torch_neuronx.numa._discover_topology.cache_clear()
    yield
    for k, v in saved.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v
    torch_neuronx.numa._seeded_neuron_ls_output = torch_neuronx.numa._UNSEEDED
    torch_neuronx.numa._discover_topology.cache_clear()


class TestShareNumaTopology:
    def test_rank_zero_publishes_before_the_runtime_init(self):
        os.environ.update(LOCAL_RANK="0", LOCAL_WORLD_SIZE="1", NEURON_NUMA_PIN="0")
        order = []

        def mark(name):
            return lambda *args: order.append(name)

        with (
            patch.object(torch_neuronx, "is_neuron_runtime_initialized", return_value=False),
            patch.object(backend, "_publish_numa_topology", side_effect=mark("pub")),
            patch.object(backend, "_read_numa_topology", side_effect=mark("read")),
            patch.object(torch_neuronx, "_lazy_init", side_effect=mark("init")),
            patch.object(torch_neuronx._C, "_set_world_size"),
            patch.object(torch_neuronx._C, "_set_rank"),
            patch.object(torch_neuronx._C, "_set_local_world_size"),
            patch.object(torch_neuronx._C, "_set_local_device_start_index"),
            patch.object(torch_neuronx._C, "_vnc_count", return_value=1),
            patch.object(torch_neuronx._C, "_nrt_barrier"),
        ):
            backend._neuron_runtime_setup(rank=0, size=1, store=MagicMock())
        assert order == ["pub", "init", "read"]

    def test_local_rank_zero_publishes(self):
        os.environ.update(LOCAL_RANK="0", LOCAL_WORLD_SIZE="4")
        store = MagicMock()
        with patch.object(torch_neuronx.numa, "_run_neuron_ls", return_value="[]") as run:
            backend._publish_numa_topology(store, 0)
            backend._read_numa_topology(store, 0)
        run.assert_called_once()
        store.get.assert_not_called()
        assert store.set.call_args.args[1] == "[]"
        assert torch_neuronx.numa._seeded_neuron_ls_output == "[]"

    def test_other_ranks_read(self):
        os.environ.update(LOCAL_RANK="3", LOCAL_WORLD_SIZE="4")
        store = MagicMock()
        store.get.return_value = b"[]"
        with patch.object(torch_neuronx.numa, "_run_neuron_ls") as run:
            backend._publish_numa_topology(store, 3)
            store.get.assert_not_called()
            backend._read_numa_topology(store, 3)
        run.assert_not_called()
        store.set.assert_not_called()
        assert torch_neuronx.numa._seeded_neuron_ls_output == "[]"

    def test_failed_query_is_shared_as_none(self):
        os.environ.update(LOCAL_RANK="3", LOCAL_WORLD_SIZE="4")
        store = MagicMock()
        store.get.return_value = b""
        backend._read_numa_topology(store, 3)
        assert torch_neuronx.numa._seeded_neuron_ls_output is None

    def test_numa_pin_disabled(self):
        os.environ.update(LOCAL_RANK="0", LOCAL_WORLD_SIZE="4", NEURON_NUMA_PIN="0")
        store = MagicMock()
        backend._publish_numa_topology(store, 0)
        backend._read_numa_topology(store, 1)
        store.set.assert_not_called()
        store.get.assert_not_called()

    def test_key_is_per_host(self):
        os.environ.update(LOCAL_RANK="0", LOCAL_WORLD_SIZE="4")
        store = MagicMock()
        with (
            patch.object(torch_neuronx.numa, "_run_neuron_ls", return_value="[]"),
            patch.object(backend, "local_agent_id", return_value="boot-a/0"),
        ):
            backend._publish_numa_topology(store, 0)
        assert store.set.call_args.args[0] == "torch_neuronx/neuron_ls/boot-a/0"

    def test_host_id_is_stable(self):
        from torch_neuronx.distributed.utils import host_id

        assert host_id() == host_id() != ""

    def test_agents_on_one_host_get_different_ids(self):
        from torch_neuronx.distributed.utils import host_id, local_agent_id

        with patch.dict(os.environ, {"GROUP_RANK": "0"}):
            first = local_agent_id()
        with patch.dict(os.environ, {"GROUP_RANK": "1"}):
            second = local_agent_id()
        assert first != second
        assert first.startswith(host_id())

    def test_no_local_rank_env(self):
        store = MagicMock()
        backend._publish_numa_topology(store, 0)
        backend._read_numa_topology(store, 1)
        store.set.assert_not_called()
        store.get.assert_not_called()
        assert torch_neuronx.numa._seeded_neuron_ls_output is torch_neuronx.numa._UNSEEDED
