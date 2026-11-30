"""Unit tests for torch_neuronx.numa module.

Mocked — runs on any machine without Neuron hardware.
"""

import json
import os
from unittest import mock

import pytest

from torch_neuronx import numa

# Sample neuron-ls JSON for a trn2.48xlarge (4 of 16 devices shown)
_SAMPLE_TOPOLOGY = [
    {
        "neuron_device": 0,
        "bdf": "0000:cc:00.0",
        "cpu_affinity": "48-95,144-191",
        "numa_node": "1",
        "neuroncore_ids": [0, 1, 2, 3],
    },
    {
        "neuron_device": 1,
        "bdf": "0000:b5:00.0",
        "cpu_affinity": "48-95,144-191",
        "numa_node": "1",
        "neuroncore_ids": [4, 5, 6, 7],
    },
    {
        "neuron_device": 4,
        "bdf": "0000:6c:00.0",
        "cpu_affinity": "0-47,96-143",
        "numa_node": "0",
        "neuroncore_ids": [16, 17, 18, 19],
    },
    {
        "neuron_device": 5,
        "bdf": "0000:57:00.0",
        "cpu_affinity": "0-47,96-143",
        "numa_node": "0",
        "neuroncore_ids": [20, 21, 22, 23],
    },
]


@pytest.fixture(autouse=True)
def _reset_numa_state():
    """Reset module-level state and env vars between tests."""
    numa._state.numa_pinned = False
    numa._seeded_neuron_ls_output = numa._UNSEEDED
    numa._discover_topology.cache_clear()
    # Snapshot and restore NUMA-related env vars
    saved = {
        k: os.environ.get(k)
        for k in (
            "NEURON_NUMA_PIN",
            "NEURON_RT_VISIBLE_CORES",
            "NEURON_LOGICAL_NC_CONFIG",
        )
    }
    yield
    numa._state.numa_pinned = False
    numa._seeded_neuron_ls_output = numa._UNSEEDED
    numa._discover_topology.cache_clear()
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _mock_neuron_ls(sample=_SAMPLE_TOPOLOGY):
    """Mock subprocess.run to return sample topology."""
    result = mock.Mock()
    result.returncode = 0
    result.stdout = json.dumps(sample)
    result.stderr = ""
    return mock.patch("torch_neuronx.numa.subprocess.run", return_value=result)


# ---------------------------------------------------------------------------
# _parse_range_list
# ---------------------------------------------------------------------------


class TestParseRangeList:
    def test_simple_range(self):
        assert numa._parse_range_list("0-3") == [0, 1, 2, 3]

    def test_comma_separated(self):
        assert numa._parse_range_list("0,1,5") == [0, 1, 5]

    def test_mixed(self):
        assert numa._parse_range_list("0-2,5,7-9") == [0, 1, 2, 5, 7, 8, 9]

    def test_single_value(self):
        assert numa._parse_range_list("42") == [42]

    def test_empty_string(self):
        assert numa._parse_range_list("") == []

    def test_whitespace(self):
        assert numa._parse_range_list("  0-2 , 5 ") == [0, 1, 2, 5]

    def test_numa_cpulist(self):
        result = numa._parse_range_list("48-95,144-191")
        assert len(result) == 96
        assert result[0] == 48
        assert result[-1] == 191
        assert set(result) == set(range(48, 96)) | set(range(144, 192))


# ---------------------------------------------------------------------------
# _visible_core_to_device_index
# ---------------------------------------------------------------------------


class TestVisibleCoreToDeviceIndex:
    def test_lnc2_default(self):
        os.environ.pop("NEURON_LOGICAL_NC_CONFIG", None)
        assert numa._visible_core_to_device_index(0) == 0
        assert numa._visible_core_to_device_index(3) == 0
        assert numa._visible_core_to_device_index(4) == 1
        assert numa._visible_core_to_device_index(16) == 4

    def test_lnc1(self):
        with mock.patch.dict(os.environ, {"NEURON_LOGICAL_NC_CONFIG": "1"}):
            assert numa._visible_core_to_device_index(0) == 0
            assert numa._visible_core_to_device_index(7) == 0
            assert numa._visible_core_to_device_index(8) == 1

    def test_large_visible_core(self):
        """High visible core indices map correctly."""
        os.environ.pop("NEURON_LOGICAL_NC_CONFIG", None)
        # visible_core=63 (last on trn2) → device 15
        assert numa._visible_core_to_device_index(63) == 15


# ---------------------------------------------------------------------------
# _get_visible_core
# ---------------------------------------------------------------------------


class TestGetVisibleCore:
    def test_explicit_arg(self):
        assert numa._get_visible_core(42) == 42

    def test_from_env_single(self):
        with mock.patch.dict(os.environ, {"NEURON_RT_VISIBLE_CORES": "7"}):
            assert numa._get_visible_core(None) == 7

    def test_from_env_range(self):
        with mock.patch.dict(os.environ, {"NEURON_RT_VISIBLE_CORES": "4-7"}):
            assert numa._get_visible_core(None) == 4

    def test_none_when_unset(self):
        os.environ.pop("NEURON_RT_VISIBLE_CORES", None)
        assert numa._get_visible_core(None) is None

    def test_invalid_env(self):
        with mock.patch.dict(os.environ, {"NEURON_RT_VISIBLE_CORES": "abc"}):
            assert numa._get_visible_core(None) is None

    def test_from_env_comma_separated(self):
        with mock.patch.dict(os.environ, {"NEURON_RT_VISIBLE_CORES": "4,5,6,7"}):
            assert numa._get_visible_core(None) == 4


# ---------------------------------------------------------------------------
# _visible_core_of_local_rank
# ---------------------------------------------------------------------------


class TestVisibleCoreOfLocalRank:
    @pytest.mark.parametrize("visible_cores", [None, ""])
    def test_unset_is_the_local_rank(self, visible_cores):
        assert numa._visible_core_of_local_rank(visible_cores, 0) == 0
        assert numa._visible_core_of_local_rank(visible_cores, 5) == 5

    def test_range_offsets_the_local_rank(self):
        assert numa._visible_core_of_local_rank("16-31", 0) == 16
        assert numa._visible_core_of_local_rank("16-31", 5) == 21
        assert numa._visible_core_of_local_rank("16-31", 15) == 31

    def test_list_selects_the_local_rank(self):
        assert numa._visible_core_of_local_rank("24, 25,8,9", 0) == 24
        assert numa._visible_core_of_local_rank("24, 25,8,9", 1) == 25
        assert numa._visible_core_of_local_rank("24, 25,8,9", 2) == 8

    def test_single_core_for_every_local_rank(self):
        assert numa._visible_core_of_local_rank("7", 0) == 7
        assert numa._visible_core_of_local_rank("7", 3) == 7

    @pytest.mark.parametrize(
        ("visible_cores", "local_rank"), [("16-31", 16), ("4,5", 2), ("9-9", 1)]
    )
    def test_local_rank_past_the_cores_raises(self, visible_cores, local_rank):
        with pytest.raises(ValueError, match="exceeds available visible cores"):
            numa._visible_core_of_local_rank(visible_cores, local_rank)

    @pytest.mark.parametrize(
        ("visible_cores", "local_rank"), [("abc", 0), ("a-b", 0), ("4,x", 1), ("4,,6", 1)]
    )
    def test_malformed_value_raises(self, visible_cores, local_rank):
        with pytest.raises(ValueError):
            numa._visible_core_of_local_rank(visible_cores, local_rank)

    def test_only_the_selected_list_entry_is_checked(self):
        # The rule of _set_rt_visible_cores: a bad entry another rank selects is that rank's error.
        assert numa._visible_core_of_local_rank("4,x", 0) == 4
        assert numa._visible_core_of_local_rank("4,,6", 2) == 6
        assert numa._visible_core_of_local_rank("16,", 0) == 16

    def test_a_huge_range_costs_no_memory(self):
        # The cores of a range are not listed: under an address-space limit far below the size of
        # that list, the core still resolves, and a rank past the range still gets the error the
        # launcher falls back on. The child loads only this module's file (no torch import).
        import subprocess
        import sys

        script = f"""
import importlib.util, resource, sys
spec = importlib.util.spec_from_file_location("numa_under_test", {numa.__file__!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod  # dataclasses look the module up by name
spec.loader.exec_module(mod)
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
f = mod._visible_core_of_local_rank
assert f("1000000000-2000000000", 0) == 1000000000
assert f("1000000000-2000000000", 7) == 1000000007
try:
    f("5-1000000005", 1000000001)
except ValueError as e:
    assert "exceeds available visible cores" in str(e)
else:
    sys.exit("no ValueError")
"""
        r = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
        )
        assert r.returncode == 0, r.stderr[-2000:]


# ---------------------------------------------------------------------------
# _discover_topology
# ---------------------------------------------------------------------------


class TestDiscoverTopology:
    def test_success(self):
        with _mock_neuron_ls():
            topo = numa._discover_topology()
            assert topo is not None
            assert 0 in topo
            assert topo[0]["numa_node"] == 1
            assert topo[0]["bdf"] == "0000:cc:00.0"
            assert topo[4]["numa_node"] == 0

    def test_negative_numa_node_clamped_to_zero(self):
        """sysfs returns -1 for single-NUMA systems; we clamp to 0."""
        sample = [
            {
                "neuron_device": 0,
                "bdf": "0000:cc:00.0",
                "cpu_affinity": "0-3",
                "numa_node": "-1",
                "neuroncore_ids": [0, 1, 2, 3],
            }
        ]
        with _mock_neuron_ls(sample):
            topo = numa._discover_topology()
            assert topo[0]["numa_node"] == 0

    def test_neuron_ls_not_found(self):
        with mock.patch(
            "torch_neuronx.numa.subprocess.run",
            side_effect=FileNotFoundError("neuron-ls not found"),
        ):
            assert numa._discover_topology() is None

    def test_neuron_ls_failure(self):
        result = mock.Mock()
        result.returncode = 1
        result.stderr = "error"
        result.stdout = ""
        with mock.patch("torch_neuronx.numa.subprocess.run", return_value=result):
            assert numa._discover_topology() is None

    def test_caching(self):
        with _mock_neuron_ls() as mock_run:
            numa._discover_topology()
            numa._discover_topology()
            assert mock_run.call_count == 1

    def test_seeded_output_skips_neuron_ls(self):
        with mock.patch("torch_neuronx.numa.subprocess.run") as mock_run:
            numa.seed_topology(json.dumps(_SAMPLE_TOPOLOGY))
            topo = numa._discover_topology()
            mock_run.assert_not_called()
        assert topo[0]["bdf"] == "0000:cc:00.0"
        assert topo[4]["numa_node"] == 0

    def test_seeded_failure_gives_no_topology(self):
        with mock.patch("torch_neuronx.numa.subprocess.run") as mock_run:
            numa.seed_topology(None)
            assert numa._discover_topology() is None
            mock_run.assert_not_called()

    def test_seed_replaces_cached_result(self):
        with _mock_neuron_ls():
            assert 4 in numa._discover_topology()
        numa.seed_topology(json.dumps(_SAMPLE_TOPOLOGY[:1]))
        assert 4 not in numa._discover_topology()

    def test_invalid_output_gives_no_topology(self):
        numa.seed_topology("not json")
        assert numa._discover_topology() is None

    def test_run_neuron_ls_returns_stdout(self):
        with _mock_neuron_ls():
            assert json.loads(numa._run_neuron_ls())[0]["bdf"] == "0000:cc:00.0"


# ---------------------------------------------------------------------------
# pin_to_numa
# ---------------------------------------------------------------------------


class TestPinToNuma:
    def test_pins_to_correct_cpus(self):
        with (
            _mock_neuron_ls(),
            mock.patch.dict(
                os.environ,
                {"NEURON_RT_VISIBLE_CORES": "0"},
                clear=False,
            ),
            mock.patch("torch_neuronx.numa._pin_all_threads", return_value=5) as mock_pin,
        ):
            os.environ.pop("NEURON_NUMA_PIN", None)
            numa.pin_to_numa()
            mock_pin.assert_called_once()
            cpulist = mock_pin.call_args[0][0]
            # Device 0 → NUMA 1 → CPUs 48-95,144-191
            assert cpulist[0] == 48
            assert len(cpulist) == 96
            assert set(cpulist) == set(range(48, 96)) | set(range(144, 192))

    def test_noop_when_disabled(self):
        with (
            mock.patch.dict(os.environ, {"NEURON_NUMA_PIN": "0"}, clear=False),
            mock.patch("torch_neuronx.numa._pin_all_threads") as mock_pin,
        ):
            numa.pin_to_numa(0)
            mock_pin.assert_not_called()

    def test_idempotent(self):
        with (
            _mock_neuron_ls(),
            mock.patch.dict(
                os.environ,
                {"NEURON_RT_VISIBLE_CORES": "0"},
                clear=False,
            ),
            mock.patch("torch_neuronx.numa._pin_all_threads", return_value=1) as mock_pin,
        ):
            os.environ.pop("NEURON_NUMA_PIN", None)
            numa.pin_to_numa()
            numa.pin_to_numa()
            assert mock_pin.call_count == 1

    def test_explicit_visible_core_numa0(self):
        with (
            _mock_neuron_ls(),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch("torch_neuronx.numa._pin_all_threads", return_value=1) as mock_pin,
        ):
            os.environ.pop("NEURON_NUMA_PIN", None)
            # visible_core=16 → device 4 → NUMA 0
            numa.pin_to_numa(16)
            cpulist = mock_pin.call_args[0][0]
            assert cpulist[0] == 0  # NUMA 0 starts at CPU 0


# ---------------------------------------------------------------------------
# get_numa_status
# ---------------------------------------------------------------------------


class TestGetNumaStatus:
    def test_returns_expected_keys(self):
        with _mock_neuron_ls():
            status = numa.get_numa_status()
            expected_keys = {
                "numa_pin_enabled",
                "numa_pinned",
                "current_affinity",
                "topology_available",
                "num_devices",
            }
            assert set(status.keys()) == expected_keys

    def test_values_reflect_state(self):
        with _mock_neuron_ls():
            status = numa.get_numa_status()
            assert status["numa_pinned"] is False
            assert status["numa_pin_enabled"] is True
            assert status["topology_available"] is True
            assert status["num_devices"] == 4
            assert isinstance(status["current_affinity"], list)


# ---------------------------------------------------------------------------
# numa_launch_main
# ---------------------------------------------------------------------------


class TestNumaLaunchMain:
    def test_skips_numactl_when_no_topology(self):
        with (
            mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}, clear=False),
            mock.patch("shutil.which", return_value="/usr/bin/numactl"),
            mock.patch("torch_neuronx.numa._get_device_info", return_value=None),
            mock.patch("torch_neuronx.numa.os.execvp") as mock_exec,
        ):
            numa.numa_launch_main()
            # Should fall back to plain python
            mock_exec.assert_called_once()
            assert mock_exec.call_args[0][0] == "python"

    def test_uses_numactl_when_topology_available(self):
        info = {"numa_node": 1, "bdf": "0000:cc:00.0", "cpu_affinity": "48-95"}
        with (
            mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}, clear=False),
            mock.patch("shutil.which", return_value="/usr/bin/numactl"),
            mock.patch("torch_neuronx.numa._get_device_info", return_value=info),
            mock.patch("torch_neuronx.numa.os.execvp") as mock_exec,
            mock.patch("sys.argv", ["neuron-numa-launch", "train.py", "--lr=1e-4"]),
        ):
            numa.numa_launch_main()
            mock_exec.assert_called_once()
            args = mock_exec.call_args[0]
            assert args[0] == "numactl"
            assert "--membind=1" in args[1]
            assert "--cpunodebind=1" in args[1]
            assert "train.py" in args[1]

    def test_no_numactl_falls_back(self):
        with (
            mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}, clear=False),
            mock.patch("shutil.which", return_value=None),
            mock.patch("torch_neuronx.numa.os.execvp") as mock_exec,
        ):
            numa.numa_launch_main()
            assert mock_exec.call_args[0][0] == "python"


# neuron-ls JSON for 8 devices with 8 NeuronCore IDs each. Each device is on its
# own NUMA node, so the node that numactl gets names the device.
_TOPOLOGY_OF_8_DEVICES = [
    {
        "neuron_device": device,
        "bdf": f"0000:{device:02x}:00.0",
        "cpu_affinity": f"{device * 12}-{device * 12 + 11}",
        "numa_node": str(device),
        "neuroncore_ids": list(range(device * 8, device * 8 + 8)),
    }
    for device in range(8)
]


def _launch(local_rank, visible_cores):
    """Run numa_launch_main on the 8-device topology with LNC 2; return the execvp args."""
    env = {"LOCAL_RANK": str(local_rank), "NEURON_LOGICAL_NC_CONFIG": "2"}
    if visible_cores is not None:
        env["NEURON_RT_VISIBLE_CORES"] = visible_cores
    with (
        _mock_neuron_ls(_TOPOLOGY_OF_8_DEVICES),
        mock.patch.dict(os.environ, env, clear=False),
        mock.patch("shutil.which", return_value="/usr/bin/numactl"),
        mock.patch("torch_neuronx.numa.os.execvp") as mock_exec,
        mock.patch("sys.argv", ["neuron-numa-launch", "train.py"]),
    ):
        if visible_cores is None:
            os.environ.pop("NEURON_RT_VISIBLE_CORES", None)
        numa.numa_launch_main()
    mock_exec.assert_called_once()
    return mock_exec.call_args[0]


class TestNumaLaunchMainVisibleCores:
    """neuron-numa-launch binds a local rank to the node of its visible core."""

    @pytest.mark.parametrize(("local_rank", "device"), [(0, 4), (5, 5), (15, 7)])
    def test_range_binds_to_the_device_of_the_visible_core(self, local_rank, device):
        """A job on visible cores 16-31 (LNC 2) binds each rank to its own device."""
        args = _launch(local_rank, "16-31")
        assert args[0] == "numactl"
        assert f"--membind={device}" in args[1]
        assert f"--cpunodebind={device}" in args[1]
        assert args[1][-1] == "train.py"

    def test_list_binds_to_the_device_of_the_visible_core(self):
        # Local rank 2 has core 8, on device 2.
        args = _launch(2, "24,25,8,9")
        assert args[0] == "numactl"
        assert "--membind=2" in args[1]
        assert "--cpunodebind=2" in args[1]

    def test_unset_binds_to_the_device_of_the_local_rank(self):
        # Local rank 5 is core 5, on device 1.
        args = _launch(5, None)
        assert args[0] == "numactl"
        assert "--membind=1" in args[1]
        assert "--cpunodebind=1" in args[1]

    @pytest.mark.parametrize(
        ("local_rank", "visible_cores"), [(16, "16-31"), (4, "24,25,8,9"), (0, "abc")]
    )
    def test_no_visible_core_falls_back_to_python(self, caplog, local_rank, visible_cores):
        with caplog.at_level("WARNING", logger="torch_neuronx.numa"):
            args = _launch(local_rank, visible_cores)
        assert args == ("python", ["python", "-u", "train.py"])
        assert f"no visible core for local rank {local_rank}" in caplog.text
