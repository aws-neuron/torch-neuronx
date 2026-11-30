"""Check independent concat collection and unchanged training results."""

import os
import subprocess
import sys

import pytest
import torch

import torch_neuronx
import torch_neuronx.metrics as met

pytestmark = pytest.mark.skipif(
    os.environ.get("TORCH_NEURONX_ENABLE_CONCATENATION") != "1",
    reason="Set TORCH_NEURONX_ENABLE_CONCATENATION=1 to run concat tests.",
)


@pytest.fixture(autouse=True)
def reset_collection():
    torch.neuron.synchronize()
    old_enabled = met.get_concatenation_metrics()["enabled"]
    old_framework = met.is_enabled()
    old_profile = torch_neuronx._C._is_concatenation_profiling_enabled()
    met.set_enabled(False)
    met.set_concatenation_metrics_enabled(False)
    met.set_concatenation_profiling_enabled(False)
    met.clear_all()
    yield
    torch.neuron.synchronize()
    met.clear_all()
    met.set_enabled(old_framework)
    met.set_concatenation_metrics_enabled(old_enabled)
    met.set_concatenation_profiling_enabled(old_profile)


def train(enabled):
    torch.manual_seed(1729)
    x = torch.randn(16, 64).to("neuron").requires_grad_()
    # Keep parameters unsliced so storage-region guards permit merged execution.
    weight = torch.nn.Parameter(torch.full((64,), 0.9, device="neuron"))
    bias = torch.nn.Parameter(torch.full((64,), 0.1, device="neuron"))
    optimizer = torch.optim.SGD([weight, bias], lr=0.01, foreach=False)
    torch.neuron.synchronize()
    met.set_concatenation_metrics_enabled(enabled, max_records=1024)
    met.clear_all()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        x.grad = None
        output = x
        for _ in range(4):
            output = torch.relu(output * weight + bias)
        loss = output.square().mean()
        loss.backward()
        optimizer.step()
    torch.neuron.synchronize()
    summary = met.get_concatenation_metrics()
    records = met.get_concatenation_group_metrics()
    names = torch_neuronx.get_concatenated_ops()
    values = [
        value.detach().cpu()
        for value in (output, loss, x.grad, weight.grad, bias.grad, weight, bias)
    ]
    return values, summary, records, names


def test_training_matches_off_and_counts_completed_groups():
    reference, _, _, _ = train(False)
    actual, summary, records, names = train(True)
    for expected, value in zip(reference, actual, strict=False):
        torch.testing.assert_close(value, expected, rtol=1e-4, atol=1e-5)
    counters = summary["counters"]
    completed = counters["Concatenation.GroupsCompleted"]
    assert completed > 0
    assert counters["Concatenation.GroupsSubmitted"] == completed
    assert counters["Concatenation.OriginalOpsInCompletedGroups"] >= 2 * completed
    assert sum(summary["completed_group_size_histogram"].values()) == completed
    assert not met.is_enabled()
    timing = met.get_metric_data("Concatenation.MergeTime")
    assert timing is None or timing["total_samples"] == 0
    assert names
    assert met.get_counter_value("Concatenation.GroupsCompleted") == completed
    assert met.get_metrics_dict()["Concatenation.GroupsCompleted"] == completed
    heading = "Counter: Concatenation.GroupsCompleted\n"
    assert met.report().count(heading) == 1
    assert met.report_filtered(["Concatenation.GroupsCompleted"]).count(heading) == 1
    assert any(
        group["state"] == "completed"
        and group["device_submitted"]
        and group["original_op_count"] > 1
        for group in records["groups"]
    )
    met.clear_all()
    train(True)
    assert torch_neuronx.get_concatenated_ops()


def test_explicit_concat_switch_overrides_framework_metrics():
    met.set_enabled(True)
    _, summary, records, names = train(False)
    assert not any(summary["counters"].values())
    assert not summary["completed_group_size_histogram"]
    assert not records["groups"]
    assert not names


def test_profiling_is_independent_and_bounded():
    met.set_concatenation_profiling_enabled(True, max_samples=2, max_types=1)
    _, summary, records, _ = train(False)
    assert not any(summary["counters"].values())
    assert not records["groups"]
    assert not met.is_enabled()
    timing = met.get_metric_data("Concatenation.MergeTime")
    assert timing["total_samples"] > 0
    profiles = torch_neuronx.get_concatenation_profiles()
    assert len(profiles) == 1
    profile = next(iter(profiles.values()))
    assert 0 < len(profile["merge_times_ns"]) <= 2
    retained = len(profile["merge_times_ns"])
    assert profile["dropped_samples"] == profile["invocation_count"] - retained
    assert met.get_concatenation_profiling_status()["dropped_types"] > 0


def test_invalid_configuration_preserves_state():
    met.set_concatenation_metrics_enabled(True)
    with pytest.raises(ValueError, match="record limit is zero"):
        met.set_concatenation_metrics_enabled(False, max_records=0)
    assert met.get_concatenation_metrics()["enabled"]


def test_framework_switch_preserves_concat_compatibility():
    met.set_enabled(True)
    assert met.get_concatenation_metrics()["enabled"]
    met.set_enabled(False)
    assert not met.get_concatenation_metrics()["enabled"]


def test_duplicate_group_switches_are_removed():
    assert not hasattr(met, "set_concatenation_group_tracking_enabled")
    assert not hasattr(torch_neuronx._C, "_set_concatenation_group_tracking_enabled")
    assert not hasattr(torch_neuronx._C, "_clear_concatenation_group_metrics")


@pytest.mark.parametrize(
    ("framework", "concat", "profile", "expected"),
    [
        ("0", None, "0", False),
        ("1", None, "0", True),
        ("1", "0", "1", False),
        ("0", "1", "0", True),
    ],
)
def test_environment_defaults_and_benchmark_overrides(framework, concat, profile, expected):
    env = os.environ.copy()
    env["TORCH_NEURONX_METRICS_ENABLED"] = framework
    env["TORCH_NEURONX_CONCATENATION_PROFILING"] = profile
    env.pop("TORCH_NEURONX_CONCATENATION_METRICS_ENABLED", None)
    if concat is not None:
        env["TORCH_NEURONX_CONCATENATION_METRICS_ENABLED"] = concat
    script = f"""
import torch_neuronx.metrics as met
from tests.blocks.block_perf.metrics_config import configure_metrics
assert met.get_concatenation_metrics()["enabled"] == {expected}
assert met.get_concatenation_profiling_status()["enabled"] == {profile == "1"}
assert bool(configure_metrics()) == {framework == "1" or expected or profile == "1"}
assert met.get_concatenation_metrics()["enabled"] == {expected}
assert met.get_concatenation_profiling_status()["enabled"] == {profile == "1"}
assert not configure_metrics(False, False, False)
assert configure_metrics(True, False, False)
assert not met.get_concatenation_metrics()["enabled"]
"""
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=120)
