"""
LNC=1 + All Cores device count tests.

This test validates the LNC=1 (Logical Neuron Core = 1) configuration path
with all cores exposed, which allows up to 128 devices on Trn2 and Trn3.

Requirements:
- NEURON_LOGICAL_NC_CONFIG=1 must be set
- All cores must be visible (no NEURON_RT_NUM_CORES limit)

Run with: pytest tests/device/test_device_lnc1_all_cores.py -vs
The conftest.py automatically:
- Sets NEURON_LOGICAL_NC_CONFIG=1 for files with "_lnc1" in name
- Does not limit cores for files with "_all_cores" in name
"""

import os
from glob import glob
from pathlib import Path

import pytest
import torch

import torch_neuronx

_CORE_COUNT_GLOB = "/sys/class/neuron_device/neuron*/core_count"


def _physical_core_count():
    """Return the physical NeuronCores of the host, from the driver. At LNC=1, each is a device."""
    return sum(int(Path(p).read_text()) for p in glob(_CORE_COUNT_GLOB))


def test_device_count_lnc1_all_cores():
    """This test validates:
    1. NEURON_LOGICAL_NC_CONFIG is set to "1"
    2. Each physical NeuronCore of the host is a device (all cores exposed)
    3. The last device index is accessible. Trn2.48xlarge has 128 cores, so its last index is
       127, the max PyTorch DeviceIndex.
    """
    # Verify LNC=1 environment is configured
    lnc_config = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    if lnc_config != "1":
        pytest.skip(
            f"Test requires NEURON_LOGICAL_NC_CONFIG=1, got '{lnc_config}'. "
            "Run this test file in isolation: "
            "pytest tests/device/test_device_lnc1_all_cores.py -vs"
        )

    device_count = torch_neuronx.device_count()
    core_count = _physical_core_count()
    print(f"Device count: {device_count}, NeuronCores: {core_count}")
    assert core_count > 0, f"No NeuronCores in {_CORE_COUNT_GLOB}. Check the Neuron driver."

    assert device_count == core_count, (
        f"Got {device_count} devices with LNC=1 and all cores exposed. Expected {core_count}, "
        "one for each NeuronCore. Check that NEURON_RT_NUM_CORES and NEURON_RT_VISIBLE_CORES "
        "are not set."
    )

    max_index = device_count - 1
    props = torch_neuronx.get_device_properties(max_index)
    assert props is not None, f"Failed to get properties for device {max_index}"
    assert props.name, f"Device {max_index} has no name"
    print(f"Device {max_index} is accessible: {props.name}")

    # Verify we can create a tensor on the max device
    t = torch.empty(1, device=f"neuron:{max_index}")
    assert t.device.index == max_index
    print(f"Successfully created tensor on device {max_index}")
