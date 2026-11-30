"""Tests for the torch.accelerator memory functions on the Neuron device.

The runtime worker updates the allocator statistics when it binds or releases
memory. Like the torch.neuron functions, the torch.accelerator functions do not
wait for queued work, so these tests synchronize before a read that must be
exact.
"""

import os
import subprocess
import sys

import pytest
import torch

import torch_neuronx

_MIB = 1024 * 1024

_UPSTREAM_STAT_KEYS = [
    f"{stat}.{pool}.{metric}"
    for stat in ("allocated_bytes", "reserved_bytes", "active_bytes", "requested_bytes")
    for pool in ("all", "small_pool", "large_pool")
    for metric in ("current", "peak", "allocated", "freed")
]


def _run_in_new_process(code):
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False
    )
    assert result.returncode == 0, result.stderr


def test_memory_api_does_not_start_the_runtime():
    # Use a new process, because the runtime must not be started. A host without a
    # Neuron device can also run this test.
    _run_in_new_process(
        "import torch, torch_neuronx; "
        "assert torch.accelerator.current_accelerator().type == 'neuron'; "
        "assert not torch._C._accelerator_isAllocatorInitialized(); "
        "assert torch.accelerator.memory_stats() == {}; "
        "assert torch.accelerator.memory_allocated() == 0; "
        "assert torch.accelerator.max_memory_reserved() == 0; "
        "torch.accelerator.reset_peak_memory_stats(); "
        "torch.accelerator.reset_accumulated_memory_stats(); "
        "torch.accelerator.empty_cache(); "
        "assert not torch_neuronx._C._is_neuron_runtime_initialized()"
    )


def test_get_memory_info_starts_the_runtime():
    if torch_neuronx.device_count() == 0:
        pytest.skip("No Neuron devices available")
    # The runtime takes every core of NEURON_RT_VISIBLE_CORES, so the child would get none. A core
    # outside the window can belong to another process.
    window = os.environ.get("NEURON_RT_VISIBLE_CORES")
    if window and torch_neuronx._C._is_neuron_runtime_initialized():
        pytest.skip(
            f"This process holds NEURON_RT_VISIBLE_CORES={window}, so a child gets no core. "
            "Run the test without NEURON_RT_VISIBLE_CORES."
        )
    # Use a new process, because the session fixture in conftest.py starts the runtime in this one.
    _run_in_new_process(
        "import torch, torch_neuronx; "
        "assert not torch_neuronx._C._is_neuron_runtime_initialized(); "
        "free, total = torch.accelerator.get_memory_info(); "
        "assert 0 < free <= total, (free, total); "
        "assert torch_neuronx._C._is_neuron_runtime_initialized()"
    )


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestAcceleratorMemory:
    @pytest.fixture(autouse=True)
    def release_memory(self):
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        yield
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()

    def test_allocator_is_initialized_after_an_allocation(self):
        torch.ones(1, device="neuron")
        assert torch._C._accelerator_isAllocatorInitialized()

    def test_memory_stats_has_the_upstream_keys(self):
        torch.ones(1, device="neuron")
        stats = torch.accelerator.memory_stats()
        missing = [key for key in _UPSTREAM_STAT_KEYS if key not in stats]
        assert not missing

    def test_memory_allocated_counts_a_tensor(self):
        before = torch.accelerator.memory_allocated()
        x = torch.empty(4 * _MIB // 4, dtype=torch.float32, device="neuron")
        torch.accelerator.synchronize()
        assert torch.accelerator.memory_allocated() - before >= 4 * _MIB
        assert torch.accelerator.memory_reserved() >= torch.accelerator.memory_allocated()
        assert torch.accelerator.max_memory_allocated() >= torch.accelerator.memory_allocated()
        del x
        torch.accelerator.synchronize()
        assert torch.accelerator.memory_allocated() == before

    def test_active_bytes_count_the_requested_size(self):
        before = torch.accelerator.memory_stats()["active_bytes.all.current"]
        x = torch.empty(256, dtype=torch.float32, device="neuron")
        torch.accelerator.synchronize()
        assert torch.accelerator.memory_stats()["active_bytes.all.current"] == before + 1024
        del x
        torch.accelerator.synchronize()
        assert torch.accelerator.memory_stats()["active_bytes.all.current"] == before

    def test_memory_stats_agree_with_torch_neuron(self):
        x = torch.empty(_MIB // 4, dtype=torch.float32, device="neuron")
        torch.accelerator.synchronize()
        stats = torch.accelerator.memory_stats()
        neuron_stats = torch.neuron.memory_stats()
        for key in (
            "allocated_bytes.all.current",
            "allocated_bytes.all.peak",
            "reserved_bytes.all.current",
            "active_bytes.all.current",
        ):
            assert stats[key] == neuron_stats[key], key
        assert stats["requested_bytes.all.current"] == neuron_stats["active_bytes.all.current"]
        assert torch.accelerator.memory_allocated() == torch.neuron.memory_allocated()
        assert torch.accelerator.memory_reserved() == torch.neuron.memory_reserved()
        del x

    def test_reset_peak_memory_stats(self):
        x = torch.empty(8 * _MIB // 4, dtype=torch.float32, device="neuron")
        del x
        torch.accelerator.synchronize()
        assert torch.accelerator.max_memory_allocated() > torch.accelerator.memory_allocated()
        torch.accelerator.reset_peak_memory_stats()
        assert torch.accelerator.max_memory_allocated() == torch.accelerator.memory_allocated()
        assert torch.accelerator.max_memory_reserved() == torch.accelerator.memory_reserved()

    def test_reset_accumulated_memory_stats(self):
        x = torch.empty(_MIB // 4, dtype=torch.float32, device="neuron")
        del x
        torch.accelerator.synchronize()
        assert torch.accelerator.memory_stats()["allocated_bytes.all.freed"] > 0
        torch.accelerator.reset_accumulated_memory_stats()
        stats = torch.accelerator.memory_stats()
        assert stats["allocated_bytes.all.allocated"] == 0
        assert stats["allocated_bytes.all.freed"] == 0

    def test_empty_cache_returns_memory_to_the_runtime(self):
        size = 256 * _MIB
        x = torch.empty(size // 4, dtype=torch.float32, device="neuron")
        del x
        torch.accelerator.synchronize()
        reserved = torch.accelerator.memory_reserved()
        free, _ = torch.accelerator.get_memory_info()

        torch.accelerator.empty_cache()

        assert reserved - torch.accelerator.memory_reserved() >= size
        assert torch.accelerator.get_memory_info()[0] - free >= size

    def test_get_memory_info_counts_a_new_segment(self):
        size = 256 * _MIB
        free_before, total = torch.accelerator.get_memory_info()
        x = torch.empty(size // 4, dtype=torch.float32, device="neuron")
        torch.accelerator.synchronize()
        free_with_tensor, total_with_tensor = torch.accelerator.get_memory_info()
        assert total_with_tensor == total
        assert free_before - free_with_tensor >= size
        del x

    def test_get_memory_info(self):
        device = torch.accelerator.current_device_index()
        free, total = torch.accelerator.get_memory_info(device)
        assert 0 < free <= total
        assert total == torch.neuron.get_device_properties(device).total_memory
        # -1 is the current device.
        assert torch.accelerator.get_memory_info(-1)[1] == total

    def test_mem_get_info_device_arguments(self):
        device = torch.accelerator.current_device_index()
        total = torch.accelerator.get_memory_info(device)[1]
        for arg in (None, device, f"neuron:{device}", torch.device("neuron", device)):
            for mem_get_info in (torch.neuron.mem_get_info, torch_neuronx.mem_get_info):
                free, arg_total = mem_get_info(arg)
                assert arg_total == total, (arg, mem_get_info)
                assert 0 < free <= total, (arg, mem_get_info)

    def test_invalid_device_index_raises(self):
        invalid = torch.accelerator.device_count()
        with pytest.raises(RuntimeError, match="is not valid"):
            torch.accelerator.memory_stats(invalid)
        with pytest.raises(RuntimeError, match="is not valid"):
            torch.accelerator.get_memory_info(invalid)
        with pytest.raises(RuntimeError, match="is not valid"):
            torch.accelerator.reset_peak_memory_stats(invalid)
