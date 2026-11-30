"""Unit tests for torch_neuronx.distributed.core_reset and its use in _neuron_runtime_setup."""

import os
import subprocess
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest

import torch_neuronx.numa
from torch_neuronx.distributed import backend, core_reset
from torch_neuronx.distributed.utils import local_agent_id

_ENV = (
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "NEURON_RT_VISIBLE_CORES",
    "NEURON_RT_RESET_CORES",
    "NEURON_LOGICAL_NC_CONFIG",
    "NEURON_NUMA_PIN",
    "TORCHELASTIC_RESTART_COUNT",
    core_reset.ENABLE_ENV,
)


@pytest.fixture(autouse=True)
def _clean_env(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(core_reset, "_pending_reset", None)
    saved = {k: os.environ.pop(k, None) for k in _ENV}
    torch_neuronx.numa._seeded_neuron_ls_output = torch_neuronx.numa._UNSEEDED
    torch_neuronx.numa._discover_topology.cache_clear()
    yield
    torch_neuronx._C._set_core_reset_wait("", 0, 0)
    for k, v in saved.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v
    torch_neuronx.numa._seeded_neuron_ls_output = torch_neuronx.numa._UNSEEDED
    torch_neuronx.numa._discover_topology.cache_clear()


class TestDeviceResetPlan:
    def test_unset_visible_cores_groups_four_lnc2_ranks(self):
        assert core_reset.device_reset_plan(None, 5, 64) == "4-7"
        assert core_reset.device_reset_plan(None, 4, 64) == "4-7"

    def test_range_with_offset(self):
        assert core_reset.device_reset_plan("32-63", 0, 32) == "32-35"
        assert core_reset.device_reset_plan("32-63", 31, 32) == "60-63"

    def test_partial_device(self):
        assert core_reset.device_reset_plan("0-5", 5, 6) == "4-5"

    def test_lnc1_groups_eight_cores(self):
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = "1"
        assert core_reset.device_reset_plan("0-15", 9, 16) == "8-15"

    def test_contiguous_comma_list(self):
        assert core_reset.device_reset_plan("8,9,10,11", 2, 4) == "8-11"

    def test_single_identifier_is_not_planned(self):
        assert core_reset.device_reset_plan("3", 0, 4) is None

    def test_one_rank_per_device_is_not_planned(self):
        assert core_reset.device_reset_plan("0,4,8,12", 1, 4) is None

    def test_non_contiguous_group_is_not_planned(self):
        assert core_reset.device_reset_plan("0,2", 0, 2) is None

    def test_too_few_cores_is_not_planned(self):
        assert core_reset.device_reset_plan("0-1", 0, 4) is None

    def test_bad_range_is_not_planned(self):
        assert core_reset.device_reset_plan("a-b", 0, 2) is None


class TestVisibleCoreForRank:
    @pytest.mark.parametrize(
        "spec,rank,core",
        [(None, 3, "3"), ("", 2, "2"), ("8-15", 2, "10"), ("4, 5,6", 1, "5"), ("12", 3, "12")],
    )
    def test_core_of_rank(self, spec, rank, core):
        assert core_reset.visible_core_for_rank(spec, rank) == core

    def test_resolve_visible_cores_sets_the_env(self):
        backend.resolve_visible_cores("8-15", 2)
        assert os.environ["NEURON_RT_VISIBLE_CORES"] == "10"

    def test_rank_beyond_cores_raises(self):
        with pytest.raises(RuntimeError):
            core_reset.visible_core_for_rank("0-1", 2)


def _proc(returncode=0, err=""):
    proc = MagicMock()
    proc.returncode = returncode
    proc.communicate.return_value = (None, err)
    return proc


class TestResetHelper:
    def test_helper_env_and_command(self):
        os.environ["NEURON_RT_NUM_CORES"] = "64"
        os.environ["NEURON_RT_ROOT_COMM_ID"] = "localhost:1234"
        try:
            with patch.object(core_reset.subprocess, "Popen", return_value=_proc()) as popen:
                proc = core_reset.start_reset_helper("4-7", "/claim")
        finally:
            os.environ.pop("NEURON_RT_NUM_CORES")
            os.environ.pop("NEURON_RT_ROOT_COMM_ID")
        assert core_reset.wait_reset_helper(proc, "4-7")
        cmd, env = popen.call_args.args[0], popen.call_args.kwargs["env"]
        assert cmd[1:3] == ["-I", "-c"]
        assert "libnrt" in cmd[-3]
        assert cmd[-2:] == [str(os.getpid()), "/claim"]
        assert env["NEURON_RT_VISIBLE_CORES"] == "4-7"
        for key in ("NEURON_RT_NUM_CORES", "NEURON_RT_ROOT_COMM_ID", "NEURON_RT_RESET_CORES"):
            assert key not in env

    def test_helper_failure(self):
        assert not core_reset.wait_reset_helper(_proc(1, "nrt_init failed"), "0-3")

    def test_helper_did_not_start(self):
        with patch.object(core_reset.subprocess, "Popen", side_effect=OSError("no python")):
            assert core_reset.start_reset_helper("0-3", "/claim") is None
        assert not core_reset.wait_reset_helper(None, "0-3")

    def test_helper_timeout_kills_it(self):
        proc = _proc()
        proc.communicate.side_effect = [subprocess.TimeoutExpired("python", 300), (None, "")]
        assert not core_reset.wait_reset_helper(proc, "0-3")
        proc.kill.assert_called_once()


class TestHelperProcess:
    def test_helper_exits_when_parent_pid_differs(self):
        # The helper checks its parent PID first, so a wrong PID makes it exit before nrt_init.
        result = subprocess.run(
            [sys.executable, "-I", "-c", core_reset._HELPER, "libnrt-not-loaded.so", "1", "/c"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 1
        assert "exited before the helper started" in result.stderr


def _claim_path(cores, attempt="0"):
    claims = os.path.join(tempfile.gettempdir(), f"torch_neuronx_core_reset_{os.getuid()}")
    return os.path.join(claims, f"{local_agent_id()}_{attempt}_{cores}".replace("/", "_"))


def _write_claim(cores, rank_pid, helper_pid, done=False):
    path = _claim_path(cores)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    rank_start = core_reset._process_start(rank_pid) or 1
    helper_start = core_reset._process_start(helper_pid) or 1
    with open(path, "w") as f:
        f.write(f"{rank_pid} {rank_start} {helper_pid} {helper_start}" + (" ok" if done else ""))


def _exited_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _helper(pid):
    proc = MagicMock()
    proc.pid = pid
    return proc


class TestCoalescedCoreReset:
    def _start(self, local_rank="6", helper_pid=None):
        os.environ.update(LOCAL_RANK=local_rank, LOCAL_WORLD_SIZE="64")
        proc = _helper(helper_pid or os.getpid())
        with (
            patch.object(core_reset, "start_reset_helper", return_value=proc) as start,
            patch.object(core_reset, "_device_present", return_value=True),
        ):
            core_reset.start_core_reset_at_import()
        return start, proc

    def test_first_rank_starts_helper_and_waits_before_init(self):
        start, proc = self._start()
        start.assert_called_once_with("4-7", _claim_path("4-7"))
        with patch.object(core_reset, "wait_reset_helper", return_value=True) as wait:
            assert core_reset.wait_core_reset("6")
        wait.assert_called_once_with(proc, "4-7")
        assert not core_reset.wait_core_reset("6")

    def test_runtime_init_waits_for_own_helper(self):
        with patch.object(core_reset, "_set_runtime_wait") as runtime_wait:
            _, proc = self._start(helper_pid=os.getpid())
            runtime_wait.assert_called_once_with(
                _claim_path("4-7"), os.getpid(), core_reset._process_start(os.getpid())
            )
            with patch.object(core_reset, "wait_reset_helper", return_value=True):
                core_reset.wait_core_reset("6")
        runtime_wait.assert_called_with("", 0, 0)

    def test_runtime_init_waits_for_peer_helper(self):
        _write_claim("4-7", os.getpid(), os.getpid(), done=True)
        claim = core_reset._read_claim(_claim_path("4-7"))
        with patch.object(core_reset, "_set_runtime_wait") as runtime_wait:
            self._start(local_rank="5")
        runtime_wait.assert_called_once_with(_claim_path("4-7"), claim[2], claim[3])

    def test_rank_core_outside_the_reset_is_not_skipped(self):
        self._start()
        with patch.object(core_reset, "wait_reset_helper", return_value=True):
            assert not core_reset.wait_core_reset("9")

    @pytest.mark.parametrize("done,expected", [(True, True), (False, False)])
    def test_peer_reads_helper_result(self, done, expected):
        _write_claim("4-7", os.getpid(), os.getpid() if done else _exited_pid(), done)
        start, _ = self._start(local_rank="5")
        start.assert_not_called()
        assert core_reset.wait_core_reset("5") is expected

    def test_claim_of_exited_rank_is_replaced(self):
        _write_claim("4-7", _exited_pid(), _exited_pid(), done=True)
        start, _ = self._start()
        start.assert_called_once()
        assert core_reset._read_claim(_claim_path("4-7"))[0] == os.getpid()

    def test_live_claim_of_earlier_job_is_not_used(self, monkeypatch):
        monkeypatch.setattr(core_reset, "_CLAIM_WINDOW_S", -1)
        _write_claim("4-7", os.getpid(), os.getpid(), done=True)
        start, _ = self._start(local_rank="5")
        start.assert_not_called()
        assert not core_reset.wait_core_reset("5")

    def test_restart_uses_a_new_claim(self):
        _write_claim("4-7", os.getpid(), os.getpid(), done=True)
        os.environ["TORCHELASTIC_RESTART_COUNT"] = "2"
        start, _ = self._start()
        start.assert_called_once_with("4-7", _claim_path("4-7", attempt="2"))

    @pytest.mark.parametrize("text", ["", "12 34", "a b c d", "1 2 3"])
    def test_bad_claim_is_no_claim(self, text):
        path = _claim_path("4-7")
        os.makedirs(os.path.dirname(path), mode=0o700)
        with open(path, "w") as f:
            f.write(text)
        start, _ = self._start()
        start.assert_called_once()
        assert core_reset._read_claim(path)[0] == os.getpid()

    @pytest.mark.parametrize("error", [IndexError, ValueError, OSError])
    def test_claim_error_leaves_the_rank_reset(self, error):
        os.environ.update(LOCAL_RANK="6", LOCAL_WORLD_SIZE="64")
        with (
            patch.object(core_reset, "_device_present", return_value=True),
            patch.object(core_reset, "_claim_device", side_effect=error("bad")),
        ):
            core_reset.start_core_reset_at_import()
        assert not core_reset.wait_core_reset("6")

    def test_failed_claim_write_stops_the_helper(self):
        with patch.object(core_reset, "_write_claim", side_effect=OSError("disk full")):
            _, proc = self._start()
        proc.kill.assert_called_once()
        assert not core_reset.wait_core_reset("6")

    def test_failed_claim_move_leaves_no_temp_file(self):
        with patch.object(os, "replace", side_effect=OSError("io error")):
            _, proc = self._start()
        proc.kill.assert_called_once()
        path = _claim_path("4-7")
        assert os.listdir(os.path.dirname(path)) == [os.path.basename(path) + ".lock"]

    def test_exited_helper_records_no_helper(self):
        with patch.object(core_reset, "_set_runtime_wait") as runtime_wait:
            self._start(helper_pid=_exited_pid())
        runtime_wait.assert_called_once_with(_claim_path("4-7"), 0, 0)
        assert core_reset._read_claim(_claim_path("4-7"))[2:4] == (0, 0)

    @pytest.mark.parametrize("mode", [0o755, 0o770, 0o707])
    def test_shared_claim_dir_is_not_used(self, mode):
        directory = os.path.dirname(_claim_path("4-7"))
        os.mkdir(directory)
        os.chmod(directory, mode)
        start, _ = self._start()
        start.assert_not_called()
        assert not os.listdir(directory)
        assert not core_reset.wait_core_reset("6")

    def test_symlinked_claim_dir_is_not_used(self, tmp_path):
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        os.symlink(target, os.path.dirname(_claim_path("4-7")))
        start, _ = self._start()
        start.assert_not_called()
        assert not os.listdir(target)

    def test_symlinked_claim_file_is_not_followed(self, tmp_path):
        path = _claim_path("4-7")
        os.makedirs(os.path.dirname(path), mode=0o700)
        victim = tmp_path / "victim"
        victim.write_text("keep")
        os.symlink(victim, path)
        start, _ = self._start()
        start.assert_called_once()
        assert victim.read_text() == "keep"
        assert not os.path.islink(path)

    def test_symlinked_lock_file_is_not_followed(self, tmp_path):
        path = _claim_path("4-7")
        os.makedirs(os.path.dirname(path), mode=0o700)
        victim = tmp_path / "victim"
        victim.write_text("keep")
        os.symlink(victim, f"{path}.lock")
        start, _ = self._start()
        start.assert_not_called()
        assert victim.read_text() == "keep"
        assert not core_reset.wait_core_reset("6")

    def test_absent_device_starts_no_helper(self):
        os.environ.update(LOCAL_RANK="6", LOCAL_WORLD_SIZE="64")
        with (
            patch.object(core_reset, "start_reset_helper") as start,
            patch.object(os.path, "exists", return_value=False),
        ):
            core_reset.start_core_reset_at_import()
        start.assert_not_called()
        assert not core_reset.wait_core_reset("6")

    def test_device_present_checks_the_device_node(self):
        os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
        with patch.object(os.path, "exists", return_value=True) as exists:
            assert core_reset._device_present("4-7")
        exists.assert_called_once_with("/dev/neuron1")

    @pytest.mark.parametrize(
        "env",
        [
            {core_reset.ENABLE_ENV: "0"},
            {"NEURON_RT_RESET_CORES": "1"},
            {"LOCAL_WORLD_SIZE": "1", "LOCAL_RANK": "0"},
            {"NEURON_RT_VISIBLE_CORES": "3"},
        ],
    )
    def test_no_reset_planned(self, env):
        os.environ.update(LOCAL_RANK="0", LOCAL_WORLD_SIZE="4")
        os.environ.update(env)
        with patch.object(core_reset, "start_reset_helper") as start:
            core_reset.start_core_reset_at_import()
        start.assert_not_called()
        assert not os.listdir(tempfile.gettempdir())
        assert not core_reset.wait_core_reset("0")

    def test_plain_import_starts_no_helper(self, tmp_path):
        env = {k: v for k, v in os.environ.items() if k not in _ENV}
        env["TMPDIR"] = str(tmp_path)
        code = "import torch_neuronx.distributed.core_reset as c; print(c._pending_reset)"
        result = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip().splitlines()[-1] == "None"
        assert not os.listdir(tmp_path)

    def test_rank_reset_skipped_restores_env(self):
        with core_reset.rank_reset_skipped():
            assert os.environ["NEURON_RT_RESET_CORES"] == "0"
        assert "NEURON_RT_RESET_CORES" not in os.environ


class TestLazyInitWaits:
    def test_runtime_init_waits_for_the_reset(self, monkeypatch):
        order = []
        monkeypatch.setattr(torch_neuronx, "_initialized", False)
        monkeypatch.setattr(torch_neuronx, "_is_in_bad_fork", False)
        monkeypatch.setattr(core_reset, "_pending_reset", ("4-7", lambda: order.append("wait")))

        def neuron_init():
            order.append("init")
            raise RuntimeError("stop")

        with (
            patch.object(torch_neuronx._C, "_neuron_init", side_effect=neuron_init),
            pytest.raises(RuntimeError, match="stop"),
        ):
            torch_neuronx._lazy_init()
        assert order == ["wait", "init"]
        assert core_reset._pending_reset is None


class TestInitRuntime:
    def test_skips_rank_reset_after_helper(self):
        seen = []

        def lazy_init():
            seen.append(os.environ.get("NEURON_RT_RESET_CORES"))

        with patch.object(torch_neuronx, "_lazy_init", side_effect=lazy_init):
            backend._init_runtime(True)
        assert seen == ["0"]
        assert "NEURON_RT_RESET_CORES" not in os.environ

    def test_retries_with_reset_when_init_fails(self):
        seen = []

        def lazy_init():
            seen.append(os.environ.get("NEURON_RT_RESET_CORES"))
            if len(seen) == 1:
                raise RuntimeError("Failed to initialize Neuron Runtime: status code 1")

        with (
            patch.object(torch_neuronx, "_lazy_init", side_effect=lazy_init),
            patch.object(torch_neuronx, "is_neuron_runtime_initialized", return_value=False),
        ):
            backend._init_runtime(True)
        assert seen == ["0", None]

    def test_no_retry_when_runtime_came_up(self):
        with (
            patch.object(torch_neuronx, "_lazy_init", side_effect=RuntimeError("late")) as init,
            patch.object(torch_neuronx, "is_neuron_runtime_initialized", return_value=True),
            pytest.raises(RuntimeError, match="late"),
        ):
            backend._init_runtime(True)
        init.assert_called_once()

    def test_rank_resets_when_helper_did_not_run(self):
        with patch.object(torch_neuronx, "_lazy_init") as lazy_init:
            backend._init_runtime(False)
        lazy_init.assert_called_once()
        assert "NEURON_RT_RESET_CORES" not in os.environ


class TestRuntimeSetupOrder:
    def test_wait_for_reset_is_just_before_init(self):
        os.environ.update(LOCAL_RANK="1", LOCAL_WORLD_SIZE="4", NEURON_NUMA_PIN="0")
        order = []

        def wait(rank_core):
            order.append(("wait", rank_core))
            return True

        with (
            patch.object(torch_neuronx, "is_neuron_runtime_initialized", return_value=False),
            patch.object(backend, "wait_core_reset", side_effect=wait),
            patch.object(backend, "_set_root_comm_id", side_effect=lambda *a: order.append("root")),
            patch.object(backend, "_init_runtime", side_effect=lambda skip: order.append(skip)),
            patch.object(torch_neuronx._C, "_set_world_size"),
            patch.object(torch_neuronx._C, "_set_rank"),
            patch.object(torch_neuronx._C, "_set_local_world_size"),
            patch.object(torch_neuronx._C, "_set_local_device_start_index"),
            patch.object(torch_neuronx._C, "_vnc_count", return_value=1),
            patch.object(torch_neuronx._C, "_nrt_barrier"),
        ):
            backend._neuron_runtime_setup(rank=1, size=4, store=MagicMock())
        assert order == ["root", ("wait", "1"), True]
