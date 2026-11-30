"""Regression tests for the stall detector.

Each test starts two ranks with torchrun. Rank 1 does not join a collective, so
rank 0 stalls. The stall detector fails the stream after
TORCH_NEURONX_STALL_TIMEOUT (5 seconds here), and synchronize() raises the stall
error instead of a hang.
"""

import contextlib
import os
import re
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from tests.distributed.utils import get_free_port
from tests.utils.neuron_test_utils import get_core_start_index

pytestmark = [
    pytest.mark.skipif(
        not os.path.exists("/dev/neuron0"),
        reason="Requires Neuron hardware (/dev/neuron0)",
    ),
    pytest.mark.needs_process_isolation("The test spawns external ranks that hold Neuron cores."),
]


@pytest.fixture(autouse=True)
def _pinned_stream_env(monkeypatch):
    # Do not depend on the CI defaults. A test can set its own values.
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_STREAMS", "1")
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_HOST_CC", "0")
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "0")


# Rank 0 runs all_reduce. Rank 1 does not join, so the collective stalls and
# synchronize() must raise the stall error.
MISMATCHED_COLLECTIVE_WORKER = textwrap.dedent("""\
    import os, signal, sys, torch, torch.distributed as dist
    import torch_neuronx

    def _sigterm_handler(signum, frame):
        torch_neuronx._C._neuron_close()
        os._exit(0)
    signal.signal(signal.SIGTERM, _sigterm_handler)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    start_core = int(os.environ.get("NEURON_CORE_START", 0))
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(start_core + local_rank)

    dist.init_process_group("neuron")
    rank = dist.get_rank()
    t = torch.ones(128, device="neuron")

    if rank == 0:
        dist.all_reduce(t)
        try:
            torch_neuronx.synchronize()
        except Exception as e:
            print(f"[rank {rank}] SYNC_ERROR: {type(e).__name__}: {e}", flush=True)
        print(f"[rank {rank}] DONE", flush=True)
    else:
        # Stay alive but do not join, so rank 0's collective stalls.
        print(f"[rank {rank}] WAITING", flush=True)
        import time
        time.sleep(300)  # Sleep long enough for stall detection to fire on rank 0

    torch_neuronx._C._neuron_close()
    os._exit(0)
""")


def _kill_proc_tree(proc, script_path):
    """Kill the process tree and wait for neuron cores to be released."""
    import subprocess as _sp

    # Send SIGTERM to interrupt sleeps, then SIGKILL if the process is still alive.
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        pass  # Expected if the process/group already exited

    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass  # Expected if the process/group already exited
        proc.wait()

    _sp.run(["pkill", "-9", "-f", script_path], timeout=5, capture_output=True, check=False)

    for _ in range(10):
        result = _sp.run(["pgrep", "-f", script_path], timeout=2, capture_output=True)
        if result.returncode != 0:
            break
        time.sleep(0.5)

    # SIGKILL and os._exit skip nrt_close(), so the driver releases the cores
    # asynchronously.
    time.sleep(5)


def _run_torchrun(tmp_path, script_content, marker, timeout_s=90, stall_timeout_s=5):
    """Launch torchrun with 2 ranks, wait for marker in output."""
    script_path = str(tmp_path / "_worker.py")
    log_path = str(tmp_path / "_worker.log")
    master_port = get_free_port()

    with open(script_path, "w") as f:
        f.write(script_content)

    env = os.environ.copy()
    env["TORCH_NEURONX_STALL_TIMEOUT"] = str(stall_timeout_s)
    env["NEURON_CORE_START"] = str(get_core_start_index())

    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node",
                "2",
                "--master_addr",
                "localhost",
                "--master_port",
                master_port,
                script_path,
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

    try:
        start = time.monotonic()
        found = False
        while time.monotonic() - start < timeout_s:
            try:
                with open(log_path) as f:
                    if marker in f.read():
                        found = True
                        break
            except FileNotFoundError:
                # Subprocess hasn't created the log file yet; retry.
                pass
            time.sleep(1)
        elapsed = time.monotonic() - start
    finally:
        _kill_proc_tree(proc, script_path)

    with open(log_path) as f:
        log_content = f.read()

    return found, elapsed, log_content


class TestStallDetection:
    @pytest.mark.timeout(120)
    def test_mismatched_collective_unblocks(self, tmp_path):
        """Mismatched collectives should be detected as stalled and removed.

        Without stall detection: both ranks hang forever.
        With stall detection: RuntimeWorker detects the stuck op after
        TORCH_NEURONX_STALL_TIMEOUT, removes it, and synchronize() throws.
        """
        found, elapsed, log = _run_torchrun(
            tmp_path, MISMATCHED_COLLECTIVE_WORKER, "DONE", stall_timeout_s=5
        )

        assert found, (
            f"Ranks never reached DONE. stall detection may not have fired.\n"
            f"Log (last 2000 chars):\n{log[-2000:]}"
        )
        # The stall timeout is 5 s. The poll interval and the recheck add a few
        # seconds, so the run ends well before 60 s.
        assert elapsed < 60, f"Took {elapsed:.0f}s. expected <60s"

        # Assert on the specific stall error text so a regression that raises
        # a different exception here doesn't silently satisfy the check.
        assert "SYNC_ERROR: RuntimeError: Neuron operation timed out after 5s:" in log, (
            f"Expected synchronize() to raise a stall RuntimeError.\n" f"Log:\n{log[-2000:]}"
        )
        assert re.search(
            r"Neuron operation timed out after 5s: "
            r"op=allreduce, stream=\d+, phase=pre_sequence, sequence=none\.",
            log,
        ), f"Stall message missing op/stream/ms.\nLog:\n{log[-2000:]}"

        for line in log.splitlines():
            if "stall" in line.lower() or "SYNC_ERROR" in line or "DONE" in line:
                print(line)

    @pytest.mark.timeout(180)
    def test_normal_exit_after_stall_does_not_deadlock(self, tmp_path):
        """Interpreter teardown after a stalled collective must not deadlock.

        Rank 0 stalls on a mismatched collective, synchronize() throws, then
        the script falls off the end. The interpreter teardown runs Shutdown()
        while the inline collective schedule call is still blocked in NRT. The
        standby retires that runtime worker, so Shutdown must not wait for it.
        """
        worker = textwrap.dedent("""\
            import os, time, torch, torch.distributed as dist
            import torch_neuronx

            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            start_core = int(os.environ.get("NEURON_CORE_START", 0))
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(start_core + local_rank)

            dist.init_process_group("neuron")
            rank = dist.get_rank()
            t = torch.ones(128, device="neuron")

            if rank == 0:
                dist.all_reduce(t)
                try:
                    torch_neuronx.synchronize()
                except Exception as e:
                    print(f"[rank {rank}] SYNC_ERROR: {type(e).__name__}: {e}", flush=True)
                print("REACHED_END_OF_SCRIPT", flush=True)
                # Do not call os._exit. Let the interpreter tear down normally.
            else:
                time.sleep(120)
                torch_neuronx._C._neuron_close()
                os._exit(0)
        """)

        script_path = str(tmp_path / "_worker.py")
        log_path = str(tmp_path / "_worker.log")
        with open(script_path, "w") as f:
            f.write(worker)

        env = os.environ.copy()
        env["TORCH_NEURONX_STALL_TIMEOUT"] = "5"
        env["NEURON_CORE_START"] = str(get_core_start_index())
        master_port = get_free_port()

        with open(log_path, "w") as log_f:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--nproc_per_node",
                    "2",
                    "--master_addr",
                    "localhost",
                    "--master_port",
                    master_port,
                    script_path,
                ],
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )

        def _rank0_pid():
            out = subprocess.run(["pgrep", "-f", script_path], capture_output=True, text=True)
            for pid in out.stdout.split():
                try:
                    with open(f"/proc/{pid}/environ", "rb") as f:
                        if "LOCAL_RANK=0\x00" in f.read().decode(errors="replace"):
                            return pid
                except OSError:
                    # process exits between pgrep and the read; skip and continue.
                    pass
            return None

        try:
            deadline = time.time() + 90
            while time.time() < deadline:
                with open(log_path) as f:
                    if "REACHED_END_OF_SCRIPT" in f.read():
                        break
                assert proc.poll() is None, "torchrun died before the stall fired"
                time.sleep(0.5)
            else:
                pytest.fail("rank 0 never reached end of script")

            # Rank 0 must exit. A deadlocked Shutdown() would leave it alive.
            time.sleep(15)
            leaked = _rank0_pid()
            assert leaked is None, (
                f"rank 0 (pid {leaked}) still alive 15s after end of script. "
                f"Shutdown() deadlocked on the runtime worker that is blocked "
                f"in the collective schedule call."
            )
        finally:
            _kill_proc_tree(proc, script_path)

    @pytest.mark.timeout(120)
    def test_two_streams_stall_independently(self, tmp_path):
        """Simultaneous stalls on two streams must both fire and both surface."""
        worker = textwrap.dedent("""\
            import os, signal, sys, torch, torch.distributed as dist
            import torch_neuronx

            def _sigterm_handler(signum, frame):
                torch_neuronx._C._neuron_close()
                os._exit(0)
            signal.signal(signal.SIGTERM, _sigterm_handler)

            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            start_core = int(os.environ.get("NEURON_CORE_START", 0))
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(start_core + local_rank)

            dist.init_process_group("neuron")
            rank = dist.get_rank()

            if rank == 0:
                # Issue collectives on two streams; both stall because rank 1
                # never joins.
                s1 = torch.neuron.Stream()
                s2 = torch.neuron.Stream()
                with torch.neuron.stream(s1):
                    dist.all_reduce(torch.ones(128, device="neuron"))
                with torch.neuron.stream(s2):
                    dist.all_reduce(torch.ones(128, device="neuron"))
                for name, s in [("s1", s1), ("s2", s2)]:
                    try:
                        s.synchronize()
                        print(f"[rank {rank}] {name}_UNEXPECTED_OK", flush=True)
                    except Exception as e:
                        print(f"[rank {rank}] {name}_STALL: {type(e).__name__}", flush=True)
                print(f"[rank {rank}] DONE", flush=True)
            else:
                print(f"[rank {rank}] WAITING", flush=True)
                import time
                time.sleep(300)

            torch_neuronx._C._neuron_close()
            os._exit(0)
        """)

        found, elapsed, log = _run_torchrun(tmp_path, worker, "DONE", stall_timeout_s=5)

        assert found, f"Rank 0 never reached DONE.\nLog:\n{log[-2000:]}"
        assert elapsed < 60, f"Took {elapsed:.0f}s. expected <60s"
        assert "s1_STALL:" in log, f"Stream 1 stall did not surface.\nLog:\n{log[-2000:]}"
        assert "s2_STALL:" in log, f"Stream 2 stall did not surface.\nLog:\n{log[-2000:]}"

    @pytest.mark.timeout(120)
    def test_post_stall_alloc_fails_fast(self, tmp_path):
        """After a stall, submitting new device work must fail fast (not hang).
        The allocator's stream-errored check surfaces a clear RuntimeError
        instead of deadlocking on the alloc kernel that will never complete.
        """
        worker = textwrap.dedent("""\
            import os, signal, sys, time, torch, torch.distributed as dist
            import torch_neuronx

            def _sigterm_handler(signum, frame):
                torch_neuronx._C._neuron_close()
                os._exit(0)
            signal.signal(signal.SIGTERM, _sigterm_handler)

            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            start_core = int(os.environ.get("NEURON_CORE_START", 0))
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(start_core + local_rank)

            dist.init_process_group("neuron")
            rank = dist.get_rank()

            if rank == 0:
                dist.all_reduce(torch.ones(128, device="neuron"))
                try:
                    torch_neuronx.synchronize()
                except Exception as e:
                    root_error = str(e)
                    print(f"[rank {rank}] STALL: {type(e).__name__}", flush=True)

                # Any new device work must fail fast, not hang.
                start = time.monotonic()
                try:
                    _ = torch.ones(64, device="neuron") + 1
                    torch_neuronx.synchronize()
                    outcome = "UNEXPECTED_SUCCESS"
                except RuntimeError as e:
                    outcome = "REJECTED" if str(e) == root_error else f"OTHER: {e}"
                elapsed = time.monotonic() - start
                print(f"[rank {rank}] POST_STALL={outcome} in {elapsed:.2f}s", flush=True)
                print(f"[rank {rank}] DONE", flush=True)
            else:
                print(f"[rank {rank}] WAITING", flush=True)
                time.sleep(300)

            torch_neuronx._C._neuron_close()
            os._exit(0)
        """)

        found, elapsed, log = _run_torchrun(tmp_path, worker, "DONE", stall_timeout_s=5)

        assert found, f"Rank 0 never reached DONE.\nLog:\n{log[-2000:]}"
        assert "STALL:" in log, f"Stall did not fire.\nLog:\n{log[-2000:]}"

        m = re.search(r"POST_STALL=(\S+) in (\d+\.\d+)s", log)
        assert m, f"Missing POST_STALL marker.\nLog:\n{log[-2000:]}"
        outcome, post_stall_time = m.group(1), float(m.group(2))
        assert (
            outcome == "REJECTED"
        ), f"Post-stall op outcome was {outcome!r}, expected clear rejection.\nLog:\n{log[-2000:]}"
        assert post_stall_time < 2.0, (
            f"Post-stall op took {post_stall_time:.2f}s. should have fast-failed.\n"
            f"Log:\n{log[-2000:]}"
        )


class TestDoubleFinalizeCrash:
    """Peer-death-after-stall must not double-finalize the op.

    Uses manual rank spawning (not torchrun) because torchrun's elastic agent
    SIGTERMs the survivor the instant a peer dies, which kills rank 0 before
    its blocked collective schedule call returns.
    """

    @pytest.mark.timeout(180)
    def test_peer_death_after_stall_does_not_terminate(self, tmp_path):
        """After the stall detector finalizes a hung collective, a late NRT error
        from the blocked schedule call must not set the promise a second time
        (std::terminate) or decrement the counters a second time
        (EXECUTION_RUNTIME_CHECK).
        """
        worker = textwrap.dedent("""\
            import os, time, torch, torch.distributed as dist
            import torch_neuronx

            local_rank = int(os.environ["LOCAL_RANK"])
            start_core = int(os.environ.get("NEURON_CORE_START", 0))
            os.environ["NEURON_RT_VISIBLE_CORES"] = str(start_core + local_rank)

            dist.init_process_group("neuron")
            rank = dist.get_rank()
            t = torch.ones(128, device="neuron")

            if rank == 0:
                dist.all_reduce(t)
                try:
                    torch_neuronx.synchronize()  # the stall detector sets the promise
                except Exception as e:
                    print(f"SYNC_ERROR: {type(e).__name__}", flush=True)
                print("RANK0_AFTER_SYNC", flush=True)
                # The schedule call is still blocked in NRT. Wait for the peer to
                # exit, so NRT returns an error and the retired runtime worker
                # tries to finalize the operation a second time.
                for _ in range(30):
                    time.sleep(1)
                print("RANK0_SURVIVED", flush=True)
                os._exit(0)
            else:
                time.sleep(10)  # let the stall detector on rank 0 fire first
                os._exit(137)   # crash the peer -> breaks the NRT barrier
        """)

        script = str(tmp_path / "_worker.py")
        log0 = str(tmp_path / "_rank0.log")
        log1 = str(tmp_path / "_rank1.log")
        with open(script, "w") as f:
            f.write(worker)

        import socket

        s = socket.socket()
        s.bind(("localhost", 0))
        port = str(s.getsockname()[1])
        s.close()

        base = os.environ.copy()
        base["TORCH_NEURONX_STALL_TIMEOUT"] = "5"
        base["NEURON_CORE_START"] = str(get_core_start_index())
        base["MASTER_ADDR"] = "localhost"
        base["MASTER_PORT"] = port
        base["WORLD_SIZE"] = "2"

        def spawn(rank, logpath):
            e = base.copy()
            e["RANK"] = str(rank)
            e["LOCAL_RANK"] = str(rank)
            # Popen dups the fd for the child during __init__, so closing the
            # parent's handle after is safe; the child keeps writing to the file.
            with open(logpath, "w") as f:
                return subprocess.Popen(
                    [sys.executable, script],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=e,
                    start_new_session=True,
                )

        p0 = spawn(0, log0)
        p1 = spawn(1, log1)

        try:
            deadline = time.time() + 90
            rc0 = None
            while time.time() < deadline:
                rc0 = p0.poll()
                if rc0 is not None:
                    break
                with open(log0) as f:
                    survived = "RANK0_SURVIVED" in f.read()
                if survived:
                    rc0 = p0.wait(timeout=10)
                    break
                time.sleep(1)

            with open(log0) as f:
                log0_txt = f.read()
            # The stall path must run, or the test does not reach its scenario.
            assert (
                "RANK0_AFTER_SYNC" in log0_txt
            ), f"The stall detector did not fire; test scenario not reached:\n{log0_txt}"

            crashed = (
                "std::future_error" in log0_txt
                or "Promise already satisfied" in log0_txt
                or "terminate called" in log0_txt
                or (rc0 is not None and rc0 < 0)  # killed by signal (SIGABRT=-6)
            )
            assert not crashed, (
                f"rank 0 crashed after peer death (rc={rc0}). Unguarded second "
                f"promise.set_value on already-finalized op -> std::future_error "
                f"-> std::terminate.\nrank0 log:\n{log0_txt}"
            )
            assert (
                "RANK0_SURVIVED" in log0_txt
            ), f"rank 0 never reached RANK0_SURVIVED (rc={rc0}).\nlog:\n{log0_txt}"
        finally:
            for p in (p0, p1):
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            subprocess.run(["pkill", "-9", "-f", script], capture_output=True, check=False)
            time.sleep(5)


@pytest.mark.parametrize("submit_compute", [False, True])
@pytest.mark.timeout(120)
def test_compute_during_pre_sequence_stall(tmp_path, monkeypatch, submit_compute):
    """A blocked compute submission must leave the stall detector free to run."""
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_STREAMS", "1")
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_HOST_CC", "0")
    monkeypatch.setenv("TORCH_NEURONX_LOG_LEVEL", "0")
    worker = textwrap.dedent("""\
        import os, time
        import torch
        import torch.distributed as dist
        import torch_neuronx

        local_rank = int(os.environ["LOCAL_RANK"])
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(
            int(os.environ.get("NEURON_CORE_START", 0)) + local_rank)
        dist.init_process_group("neuron")
        rank = dist.get_rank()
        stream = torch.neuron.Stream()
        assert stream != torch.neuron.default_stream()
        with torch.neuron.stream(stream):
            x = torch.ones(128, device="neuron")
            y = torch.empty_like(x)
            torch.sin(x, out=y)
        stream.synchronize()
        t = torch.ones(128, device="neuron")
        dist.all_reduce(t)
        torch_neuronx.synchronize()
        print(f"RANK_{rank}_WARMED", flush=True)
        if rank == 1:
            time.sleep(300)
        else:
            dist.all_reduce(t)
            print("COLLECTIVE_SUBMITTED", flush=True)
            time.sleep(0.5)
            if SUBMIT_COMPUTE:
                with torch.neuron.stream(stream):
                    torch.sin(x, out=y)
                print("OTHER_STREAM_COMPUTE_SUBMITTED", flush=True)
            print("SYNC_STARTED", flush=True)
            try:
                torch_neuronx.synchronize()
            except RuntimeError as error:
                root_error = str(error)
                print(f"SYNC_ERROR: {error}", flush=True)
            else:
                raise AssertionError("The mismatched collective did not raise a stall error")
            if SUBMIT_COMPUTE:
                try:
                    stream.synchronize()
                except RuntimeError as error:
                    assert str(error) == root_error
                    print(f"OTHER_STREAM_ERROR: {error}", flush=True)
                else:
                    raise AssertionError("The shared compute queue remained usable")
            print("COMPUTE_STALL_DONE", flush=True)
        os._exit(0)
    """).replace("SUBMIT_COMPUTE", repr(submit_compute))
    found, elapsed, log = _run_torchrun(
        tmp_path, worker, "COMPUTE_STALL_DONE", timeout_s=75, stall_timeout_s=5
    )
    assert "RANK_0_WARMED" in log and "RANK_1_WARMED" in log, log[-6000:]
    assert "COLLECTIVE_SUBMITTED" in log and "SYNC_STARTED" in log, log[-6000:]
    if submit_compute:
        assert "OTHER_STREAM_COMPUTE_SUBMITTED" in log, log[-6000:]
    assert found, f"Stall detector did not return after {elapsed:.1f}s:\n{log[-6000:]}"
    assert "Neuron operation timed out after 5s:" in log, log[-6000:]
    assert "phase=pre_sequence" in log, log[-6000:]
    if submit_compute:
        assert "OTHER_STREAM_ERROR:" in log, log[-6000:]


@pytest.mark.timeout(180)
def test_worker_replacements_preserve_stall_progress(tmp_path, monkeypatch):
    """Blocked collectives on other streams must not postpone the stall poll."""
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_STREAMS", "1")
    monkeypatch.setenv("TORCH_NEURONX_ENABLE_HOST_CC", "1")
    worker = textwrap.dedent("""\
        import os, time
        import torch
        import torch.distributed as dist
        import torch.distributed._functional_collectives as funcol
        import torch_neuronx

        local_rank = int(os.environ["LOCAL_RANK"])
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(
            int(os.environ.get("NEURON_CORE_START", 0)) + local_rank)
        dist.init_process_group("neuron")
        rank = dist.get_rank()
        def collective(tensor):
            return funcol.wait_tensor(funcol.all_reduce(tensor, "sum", dist.group.WORLD))
        collective = torch.compile(collective, backend="neuron", fullgraph=True)
        streams = [torch.neuron.default_stream(), torch.neuron.Stream()]
        tensors = []
        outputs = []
        for stream in streams:
            with torch.neuron.stream(stream):
                tensor = torch.ones(128, device="neuron")
                outputs.append(collective(tensor))
                tensors.append(tensor)
            stream.synchronize()
        print(f"RANK_{rank}_WARMED", flush=True)
        if rank == 1:
            time.sleep(300)
        else:
            start = time.monotonic()
            for index, (stream, tensor) in enumerate(zip(streams, tensors)):
                with torch.neuron.stream(stream):
                    outputs[index] = collective(tensor)
            print("BOTH_STREAMS_SUBMITTED", flush=True)
            try:
                while time.monotonic() - start < 40:
                    for stream in streams:
                        stream.query()
                    time.sleep(0.01)
            except RuntimeError as error:
                print(f"SYNC_ERROR: {error}", flush=True)
            else:
                raise AssertionError("The mismatched collective did not report a stall")
            print(f"REPLACEMENT_STALL_SECONDS: {time.monotonic() - start:.3f}", flush=True)
            print("REPLACEMENT_STALL_DONE", flush=True)
        os._exit(0)
    """)
    found, elapsed, log = _run_torchrun(
        tmp_path, worker, "REPLACEMENT_STALL_DONE", timeout_s=150, stall_timeout_s=5
    )
    assert "RANK_0_WARMED" in log and "RANK_1_WARMED" in log, log[-6000:]
    assert "BOTH_STREAMS_SUBMITTED" in log, log[-6000:]
    assert found, f"The stall poll did not make progress after {elapsed:.1f}s:\n{log[-6000:]}"
    assert "Neuron operation timed out after 5s:" in log, log[-6000:]
    assert "phase=pre_sequence" in log, log[-6000:]
    match = re.search(r"REPLACEMENT_STALL_SECONDS: ([\d.]+)", log)
    assert match, log[-6000:]
    assert 5 <= float(match.group(1)) < 8, log[-6000:]
