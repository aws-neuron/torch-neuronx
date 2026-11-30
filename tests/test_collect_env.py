"""Test the collect_env device probe."""

import pytest

from torch_neuronx import collect_env

_needs_free_device = pytest.mark.needs_process_isolation(
    reason="The probe opens the device in a child process, which needs a free NeuronCore. "
    "In the shared pass, the workers hold every core."
)


@_needs_free_device
def test_device_usable_says_yes():
    # The test host has a working compiler and device.
    assert collect_env.device_usable() == "yes"


@_needs_free_device
def test_device_usable_reports_a_compiler_failure(monkeypatch):
    # An invalid flag makes neuronx-cc fail. The probe reports it only if it waits for the op and
    # keeps the CPU fallback off.
    monkeypatch.setenv("NEURON_CC_FLAGS", "--verbose not_a_valid_arg")
    monkeypatch.setenv("TORCH_NEURONX_NEFF_DISABLE_CACHE", "1")
    monkeypatch.setenv("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", "0")
    assert collect_env.device_usable() == "no (RuntimeError)"


def test_device_usable_turns_the_cpu_fallback_off(monkeypatch):
    monkeypatch.setenv("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS", "0")
    probe = (
        "import os; "
        "print('yes' if os.environ['TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS'] == '1' "
        "else 'no (fallback on)')"
    )
    monkeypatch.setattr(collect_env, "DEVICE_PROBE", probe)
    assert collect_env.device_usable() == "yes"
