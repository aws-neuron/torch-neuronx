"""Test fail-fast error propagation after a stalled operation.

Harness design: each test starts two ranks as external processes. Rank 1
deliberately never joins the collective (it sleeps), so rank 0 stalls in one
of the three detector phases. The parent asserts on printed markers and on
the exact stall error text. TORCH_NEURONX_STALL_TIMEOUT=5 keeps each case
short. The cleanup stops both ranks. The normal-exit tests also check that a
new process can use the core of rank 0.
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

from tests.distributed.utils import _get_worker_port
from tests.utils.neuron_test_utils import get_core_start_index

pytestmark = [
    pytest.mark.skipif(
        not os.path.exists("/dev/neuron0"),
        reason="This test requires Neuron hardware.",
    ),
    pytest.mark.needs_process_isolation("The test spawns external ranks that hold Neuron cores."),
]

_STALL_TIMEOUT_SECONDS = 5
_PARENT_TIMEOUT_SECONDS = 180
# Budget for the two _stop_process calls and the core release poll.
_CLEANUP_BUDGET_SECONDS = 90


def _xdist_worker_index():
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    digits = "".join(character for character in worker if character.isdigit())
    return int(digits) if digits else 0


def _master_port():
    return _get_worker_port(_xdist_worker_index())


# Worker for the device stall phases. STALL_CASE picks how rank 0 stalls:
# pre_sequence (first collective blocks before NRT returns a sequence) or
# device_incomplete (a published sequence never completes). The worker also
# proves that an Event propagates the stall error.
_STALL_WORKER = textwrap.dedent(
    """\
    import os
    import time

    import torch
    import torch.distributed as dist

    import torch_neuronx


    def fail(message):
        print(f"WORKER_FAILURE={message}", flush=True)
        os._exit(1)


    rank = int(os.environ["RANK"])
    stall_case = os.environ["STALL_CASE"]
    dist.init_process_group("neuron")

    if rank == 1:
        print(f"PEER_WAITS_FOR_{stall_case.upper()}", flush=True)
        time.sleep(300)
        fail("The peer sleep ended.")

    tensor = torch.ones(128, device="neuron")
    producer_stream = torch_neuronx.default_stream()
    if stall_case == "pre_sequence":
        dist.all_reduce(tensor)
        synchronize_stall = torch_neuronx.synchronize
    elif stall_case == "device_incomplete":
        stall_stream = torch.neuron.Stream()
        stall_stream.wait_stream(torch_neuronx.default_stream())
        with torch.neuron.stream(stall_stream):
            dist.all_reduce(tensor)
        producer_stream = stall_stream
        synchronize_stall = stall_stream.synchronize
    else:
        fail(f"Unknown stall case: {stall_case}")

    dependent_stream = torch.neuron.Stream()
    event = torch.neuron.Event()
    event.record(producer_stream)
    dependent_stream.wait_event(event)
    print(f"STALL_SUBMITTED={stall_case}", flush=True)

    stall_start = time.monotonic()
    try:
        synchronize_stall()
    except Exception as error:
        root_error = str(error)
    else:
        fail("The stalled operation completed.")
    stall_elapsed = time.monotonic() - stall_start
    print(f"ROOT_ERROR={root_error}", flush=True)
    print(f"STALL_ELAPSED={stall_elapsed:.3f}", flush=True)

    dependent_start = time.monotonic()
    try:
        dependent_stream.synchronize()
    except Exception as error:
        dependent_error = str(error)
    else:
        fail("The dependent stream did not fail.")
    dependent_elapsed = time.monotonic() - dependent_start

    if dependent_error != root_error:
        fail(f"The dependent stream error differs: {dependent_error}")
    if dependent_elapsed >= 2:
        fail(f"The dependent stream failed after {dependent_elapsed:.3f} seconds.")

    print("EVENT_FAILURE_MATCH=1", flush=True)
    print(f"DEPENDENT_STREAM_FAILURE_ELAPSED={dependent_elapsed:.3f}", flush=True)

    os._exit(0)
    """
)

_REGRESSION_WORKER_PREFIX = textwrap.dedent(
    """\
    import os
    import time

    import torch
    import torch.distributed as dist

    import torch_neuronx


    def fail(message):
        print(f"WORKER_FAILURE={message}", flush=True)
        os._exit(1)


    def wait_for_stall():
        try:
            torch_neuronx.synchronize()
        except Exception as error:
            return str(error)
        fail("The stalled operation completed.")


    rank = int(os.environ["RANK"])
    dist.init_process_group("neuron")

    """
)


def _make_regression_worker(body):
    return _REGRESSION_WORKER_PREFIX + textwrap.dedent(body)


def _stop_process(process):
    """Stop one worker. Never raise: a raise here can skip the peer cleanup."""
    if process.poll() is not None:
        return

    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=3)
        return

    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=30)


def _stop_workers(*processes):
    """Stop every worker and wait until the runtime can reclaim the cores."""
    for process in processes:
        with contextlib.suppress(Exception):
            _stop_process(process)

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if all(process.poll() is not None for process in processes):
            break
        time.sleep(1)

    live_processes = [str(process.pid) for process in processes if process.poll() is None]
    if live_processes:
        raise RuntimeError(f"Worker processes did not stop: {', '.join(live_processes)}.")

    # The driver reclaims a killed process's cores asynchronously.
    time.sleep(5)


def _start_worker(script_path, log_path, base_environment, rank):
    environment = base_environment.copy()
    environment["RANK"] = str(rank)
    environment["LOCAL_RANK"] = str(rank)
    environment["NEURON_RT_VISIBLE_CORES"] = str(get_core_start_index() + rank)

    with log_path.open("w") as log_file:
        return subprocess.Popen(
            [sys.executable, str(script_path)],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )


def _run_stall_case(tmp_path, stall_case, host_cc_enabled=False):
    script_path = tmp_path / "stall_worker.py"
    rank_zero_log_path = tmp_path / "rank_zero.log"
    rank_one_log_path = tmp_path / "rank_one.log"
    script_path.write_text(_STALL_WORKER)

    environment = os.environ.copy()
    environment.update(
        {
            "LOCAL_WORLD_SIZE": "2",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": _master_port(),
            "NEURON_DYN_NKI_COLLECTIVES": "0",
            "NEURON_RT_NUM_CORES": "1",
            "STALL_CASE": stall_case,
            "TORCH_NEURONX_ENABLE_CONCATENATION": "0",
            "TORCH_NEURONX_ENABLE_HOST_CC": "1" if host_cc_enabled else "0",
            "TORCH_NEURONX_ENABLE_STREAMS": "1",
            "TORCH_NEURONX_STALL_TIMEOUT": str(_STALL_TIMEOUT_SECONDS),
            "WORLD_SIZE": "2",
        }
    )
    rank_zero = _start_worker(script_path, rank_zero_log_path, environment, rank=0)
    rank_one = _start_worker(script_path, rank_one_log_path, environment, rank=1)
    start = time.monotonic()
    rank_zero_status = None
    rank_zero_elapsed = _PARENT_TIMEOUT_SECONDS
    try:
        rank_zero_status = rank_zero.wait(timeout=_PARENT_TIMEOUT_SECONDS)
        rank_zero_elapsed = time.monotonic() - start
    except subprocess.TimeoutExpired:
        # Cleanup runs below. The status assertions report the timeout.
        pass
    finally:
        _stop_workers(rank_zero, rank_one)

    rank_zero_log = rank_zero_log_path.read_text()
    rank_one_log = rank_one_log_path.read_text()
    log_tail = rank_zero_log[-4000:]

    # Rank 0 exits with 0 only when every in-worker check passed. The worker
    # calls os._exit(1) after it prints WORKER_FAILURE.
    assert rank_zero_status == 0, f"Rank 0 failed or exceeded the hard deadline.\n{log_tail}"
    assert rank_zero_elapsed < _PARENT_TIMEOUT_SECONDS
    assert f"PEER_WAITS_FOR_{stall_case.upper()}" in rank_one_log
    assert f"STALL_SUBMITTED={stall_case}" in rank_zero_log
    # The dependent stream must receive the same error through the Event.
    assert "EVENT_FAILURE_MATCH=1" in rank_zero_log

    root_error = re.search(r"^ROOT_ERROR=(.+)$", rank_zero_log, re.MULTILINE)
    assert root_error, f"The root error is missing.\n{log_tail}"

    stall_elapsed = re.search(r"^STALL_ELAPSED=(\d+\.\d+)$", rank_zero_log, re.MULTILINE)
    assert stall_elapsed
    # The detector must fail the operation near the timeout, not at the hard
    # deadline. The 15 second margin covers the poll interval and the recheck.
    assert float(stall_elapsed.group(1)) < _STALL_TIMEOUT_SECONDS + 15

    dependent_elapsed = re.search(
        r"^DEPENDENT_STREAM_FAILURE_ELAPSED=(\d+\.\d+)$",
        rank_zero_log,
        re.MULTILINE,
    )
    assert dependent_elapsed
    # A value below two seconds proves that the Event propagated the error.
    assert float(dependent_elapsed.group(1)) < 2
    return root_error.group(1), rank_zero_log


def _run_regression_case(
    tmp_path,
    worker,
    *,
    host_cc_enabled=False,
    wait_for_rank_one=False,
):
    script_path = tmp_path / "regression_worker.py"
    rank_zero_log_path = tmp_path / "rank_zero.log"
    rank_one_log_path = tmp_path / "rank_one.log"
    script_path.write_text(worker)

    environment = os.environ.copy()
    environment.update(
        {
            "LOCAL_WORLD_SIZE": "2",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": _master_port(),
            "NEURON_DYN_NKI_COLLECTIVES": "0",
            "NEURON_RT_NUM_CORES": "1",
            "TORCH_NEURONX_ENABLE_CONCATENATION": "0",
            "TORCH_NEURONX_ENABLE_HOST_CC": "1" if host_cc_enabled else "0",
            "TORCH_NEURONX_ENABLE_STREAMS": "1",
            "TORCH_NEURONX_STALL_TIMEOUT": str(_STALL_TIMEOUT_SECONDS),
            "WORLD_SIZE": "2",
        }
    )
    rank_zero = _start_worker(script_path, rank_zero_log_path, environment, rank=0)
    rank_one = _start_worker(script_path, rank_one_log_path, environment, rank=1)
    start = time.monotonic()
    rank_zero_status = None
    rank_one_status = None
    rank_zero_elapsed = _PARENT_TIMEOUT_SECONDS
    try:
        rank_zero_status = rank_zero.wait(timeout=_PARENT_TIMEOUT_SECONDS)
        rank_zero_elapsed = time.monotonic() - start
        if wait_for_rank_one:
            rank_one_status = rank_one.wait(timeout=30)
    except subprocess.TimeoutExpired:
        # Cleanup runs below. The status assertions report the timeout.
        pass
    finally:
        _stop_workers(rank_zero, rank_one)

    rank_zero_log = rank_zero_log_path.read_text()
    rank_one_log = rank_one_log_path.read_text()
    log_tail = rank_zero_log[-4000:]
    assert rank_zero_status == 0, f"Rank 0 failed or exceeded the hard deadline.\n{log_tail}"
    assert rank_zero_elapsed < _PARENT_TIMEOUT_SECONDS
    # The worker prints WORKER_FAILURE for each timing check that it failed,
    # for example a drain or a rejection that took 2 seconds or more.
    assert "WORKER_FAILURE=" not in rank_zero_log

    return rank_zero_log, rank_one_log, rank_one_status


def _run_normal_exit_case(tmp_path, worker, *, host_cc_enabled):
    script_path = tmp_path / "normal_exit_worker.py"
    rank_zero_log_path = tmp_path / "rank_zero.log"
    rank_one_log_path = tmp_path / "rank_one.log"
    script_path.write_text(worker)
    environment = os.environ.copy()
    environment.update(
        {
            "LOCAL_WORLD_SIZE": "2",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": _master_port(),
            "NEURON_DYN_NKI_COLLECTIVES": "0",
            "NEURON_RT_NUM_CORES": "1",
            "TORCH_NEURONX_ENABLE_CONCATENATION": "0",
            "TORCH_NEURONX_ENABLE_HOST_CC": "1" if host_cc_enabled else "0",
            "TORCH_NEURONX_ENABLE_STREAMS": "1",
            "TORCH_NEURONX_STALL_TIMEOUT": str(_STALL_TIMEOUT_SECONDS),
            "WORLD_SIZE": "2",
        }
    )
    rank_zero = _start_worker(script_path, rank_zero_log_path, environment, rank=0)
    rank_one = _start_worker(script_path, rank_one_log_path, environment, rank=1)
    root_seen_at = None
    rank_zero_status = None
    exit_latency = None
    try:
        deadline = time.monotonic() + _PARENT_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            rank_zero_log = rank_zero_log_path.read_text()
            if "ROOT_ERROR=" in rank_zero_log:
                root_seen_at = time.monotonic()
                break
            if rank_zero.poll() is not None:
                break
            time.sleep(0.1)

        assert root_seen_at is not None, rank_zero_log_path.read_text()[-4000:]
        try:
            rank_zero_status = rank_zero.wait(timeout=15)
            exit_latency = time.monotonic() - root_seen_at
        except subprocess.TimeoutExpired:
            # Cleanup runs below. The status assertions report the timeout.
            pass
    finally:
        _stop_workers(rank_zero, rank_one)

    rank_zero_log = rank_zero_log_path.read_text()
    assert rank_zero_status == 0, rank_zero_log[-4000:]
    assert exit_latency is not None
    assert exit_latency < 15
    return rank_zero_log


def _assert_core_reclaimed(tmp_path):
    script_path = tmp_path / "core_reclaim_worker.py"
    script_path.write_text(
        textwrap.dedent(
            """\
            import torch
            import torch_neuronx

            torch.ones(1, device="neuron")
            torch_neuronx.synchronize()
            print("CORE_RECLAIMED=1", flush=True)
            """
        )
    )
    environment = os.environ.copy()
    environment.update(
        {
            "NEURON_RT_NUM_CORES": "1",
            "NEURON_RT_VISIBLE_CORES": str(get_core_start_index()),
            "TORCH_NEURONX_ENABLE_STREAMS": "1",
        }
    )
    completed = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        env=environment,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "CORE_RECLAIMED=1" in completed.stdout


def _assert_regression_stall(rank_zero_log, *, host_cc_enabled=False):
    root_error = re.search(r"^ROOT_ERROR=(.+)$", rank_zero_log, re.MULTILINE)
    assert root_error, f"The root error is missing.\n{rank_zero_log[-4000:]}"
    if host_cc_enabled:
        assert re.search(
            r"Neuron operation timed out after 5s: op=allreduce, stream=\d+, "
            r"phase=device_incomplete, sequence=\d+\.",
            root_error.group(1),
        )
    else:
        assert re.search(
            r"Neuron operation timed out after 5s: op=allreduce, stream=\d+, "
            r"phase=pre_sequence, sequence=none\.",
            root_error.group(1),
        )
    return root_error.group(1)


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_matching_collective_completes_without_stall(tmp_path):
    """Verify that a matching collective completes without a false stall."""
    worker = _make_regression_worker(
        """\
        tensor = torch.ones(128).to("neuron")
        dist.all_reduce(tensor)
        torch_neuronx.synchronize()
        result = tensor.cpu()
        if not torch.equal(result, torch.full((128,), 2.0)):
            fail(f"The collective result is incorrect: {result[0].item()}")
        print(f"HAPPY_COLLECTIVE_RANK_{rank}=1", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, rank_one_log, rank_one_status = _run_regression_case(
        tmp_path,
        worker,
        wait_for_rank_one=True,
    )

    assert rank_one_status == 0
    assert "HAPPY_COLLECTIVE_RANK_0=1" in rank_zero_log
    assert "HAPPY_COLLECTIVE_RANK_1=1" in rank_one_log
    assert "Neuron operation timed out" not in rank_zero_log
    assert "Neuron operation timed out" not in rank_one_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_first_collective_stall_fails_stream(tmp_path):
    """Verify that a first collective stall fails its stream.

    Rank 1 never joins, so the first all_reduce blocks in the inline
    schedule call on the runtime worker. The error regex requires phase=pre_sequence and
    sequence=none. This proves the detector also owns a schedule call that
    did not return a sequence yet.
    """
    root_error, _ = _run_stall_case(tmp_path, "pre_sequence")

    assert re.search(
        r"Neuron operation timed out after 5s: op=allreduce, stream=\d+, "
        r"phase=pre_sequence, sequence=none\.",
        root_error,
    )


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_device_collective_stall_fails_stream(tmp_path):
    """Verify that an incomplete device collective fails its stream.

    Host CC lets the schedule call return a sequence, but rank 1 never joins.
    The sequence stays incomplete. The error regex requires
    phase=device_incomplete and a numeric sequence. This proves the detector
    owns the oldest incomplete device sequence.
    """
    root_error, _ = _run_stall_case(
        tmp_path,
        "device_incomplete",
        host_cc_enabled=True,
    )

    assert re.search(
        r"Neuron operation timed out after 5s: op=allreduce, stream=\d+, "
        r"phase=device_incomplete, sequence=\d+\.",
        root_error,
    )


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_p2p_stall_fails_synchronize(tmp_path):
    """Verify that synchronize() fails an unwaited P2P batch at the stall timeout.

    Rank 1 never sends. The post op does not hold the host worker, so the stall
    timeout limits the batch deadline. synchronize() waits for the batch and
    raises its timeout once.
    """
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        tensor = torch.ones(128, device="neuron")
        pending_work = dist.irecv(tensor, src=1)
        stall_start = time.monotonic()
        root_error = wait_for_stall()
        stall_elapsed = time.monotonic() - stall_start
        # The failure reports once, so the next synchronize returns.
        torch_neuronx.synchronize()
        print(f"ROOT_ERROR={root_error}", flush=True)
        print(f"STALL_ELAPSED={stall_elapsed:.3f}", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, _, _ = _run_regression_case(tmp_path, worker)

    root_error = re.search(r"^ROOT_ERROR=(.+)$", rank_zero_log, re.MULTILINE)
    assert root_error, rank_zero_log[-4000:]
    assert re.search(r"RDMA P2P timeout after 5000ms", root_error.group(1))
    stall_elapsed = re.search(r"^STALL_ELAPSED=(\d+\.\d+)$", rank_zero_log, re.MULTILINE)
    assert stall_elapsed
    # The stall timeout, not the process group timeout, must fail the batch.
    assert float(stall_elapsed.group(1)) < _STALL_TIMEOUT_SECONDS + 15


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_queued_operations_fail_after_one_stall_timeout(tmp_path):
    """Verify that queued operations add no stall timeout.

    Rank 0 queues four collectives. The second synchronize must fail in less
    than two seconds with the first timeout error.
    """
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        for index in range(4):
            dist.all_reduce(torch.ones(128, device="neuron") * (index + 1))
        print("QUEUED_OPERATIONS_SUBMITTED=4", flush=True)

        root_error = wait_for_stall()
        second_start = time.monotonic()
        try:
            torch_neuronx.synchronize()
        except Exception as error:
            second_error = str(error)
        else:
            fail("The second synchronize did not fail.")
        second_elapsed = time.monotonic() - second_start

        if second_error != root_error:
            fail(f"The second synchronize error differs: {second_error}")
        if second_elapsed >= 2:
            fail(f"The queued operations failed after {second_elapsed:.3f} seconds.")
        print(f"ROOT_ERROR={root_error}", flush=True)
        print(f"QUEUED_FAILURE_ELAPSED={second_elapsed:.3f}", flush=True)
        print("QUEUED_OPERATIONS_FAILED_FAST=1", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, _, _ = _run_regression_case(tmp_path, worker)

    _assert_regression_stall(rank_zero_log)
    assert "QUEUED_OPERATIONS_SUBMITTED=4" in rank_zero_log
    assert "QUEUED_OPERATIONS_FAILED_FAST=1" in rank_zero_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_failed_stream_rejects_new_work(tmp_path):
    """Verify that a failed stream rejects new work without another timeout.

    The failed stream rejects new work with the same error.
    """
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        def check_failure(label, submit, synchronize, root_error):
            start = time.monotonic()
            try:
                submit()
                synchronize()
            except Exception as error:
                observed_error = str(error)
            else:
                fail(f"{label} succeeded after the stream failure.")
            elapsed = time.monotonic() - start
            if observed_error != root_error:
                fail(f"{label} returned a different error: {observed_error}")
            if elapsed >= 2:
                fail(f"{label} failed after {elapsed:.3f} seconds.")
            print(f"{label}_FAILED_FAST=1", flush=True)

        dist.all_reduce(torch.ones(128, device="neuron"))
        root_error = wait_for_stall()

        check_failure(
            "POST_FAILURE",
            lambda: torch.ones(64, device="neuron") + 1,
            torch_neuronx.synchronize,
            root_error,
        )

        print(f"ROOT_ERROR={root_error}", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, _, _ = _run_regression_case(tmp_path, worker)

    _assert_regression_stall(rank_zero_log)
    assert "POST_FAILURE_FAILED_FAST=1" in rank_zero_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_queued_event_wait_fails_after_stream_failure(tmp_path):
    """Verify that a queued Event propagates the producer stream failure."""
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        consumer_stream = torch.neuron.Stream()
        event = torch.neuron.Event()
        dist.all_reduce(torch.ones(128, device="neuron"))
        event.record()
        consumer_stream.wait_event(event)
        print("EVENT_WAIT_QUEUED=1", flush=True)

        root_error = wait_for_stall()
        consumer_start = time.monotonic()
        try:
            consumer_stream.synchronize()
        except Exception as error:
            consumer_error = str(error)
        else:
            fail("The consumer event wait completed.")
        consumer_elapsed = time.monotonic() - consumer_start

        if consumer_error != root_error:
            fail(f"The consumer stream error differs: {consumer_error}")
        if consumer_elapsed >= 2:
            fail(f"The consumer stream failed after {consumer_elapsed:.3f} seconds.")

        print(f"ROOT_ERROR={root_error}", flush=True)
        print("EVENT_WAIT_FAILED_FAST=1", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, _, _ = _run_regression_case(tmp_path, worker)

    _assert_regression_stall(rank_zero_log)
    assert "EVENT_WAIT_QUEUED=1" in rank_zero_log
    assert "EVENT_WAIT_FAILED_FAST=1" in rank_zero_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_item_and_work_wait_raise_after_stall(tmp_path):
    """Verify that .item() and work.wait() raise the stall error.

    work.wait() does not block on the device. It raises after the watchdog stores the
    end event error on the Work, which takes one watchdog poll.
    """
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        tensor = torch.ones(128, device="neuron")
        work = dist.all_reduce(tensor, async_op=True)
        try:
            tensor[0].item()
        except Exception as error:
            root_error = str(error)
        else:
            fail("item() returned after the stall.")
        print(f"ROOT_ERROR={root_error}", flush=True)

        deadline = time.monotonic() + 2
        while True:
            try:
                work.wait()
            except Exception as error:
                wait_error = str(error)
                break
            if time.monotonic() >= deadline:
                fail("work.wait() did not raise after the stall.")
            time.sleep(0.1)
        if wait_error != root_error:
            fail(f"work.wait() returned a different error: {wait_error}")
        print("WORK_WAIT_FAILED=1", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, _, _ = _run_regression_case(tmp_path, worker)

    _assert_regression_stall(rank_zero_log)
    assert "WORK_WAIT_FAILED=1" in rank_zero_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_run_ahead_consumer_fails_with_collective_error(tmp_path):
    """Verify that a run-ahead consumer of a flattened collective gets the stall error.

    The collective runs on the default stream. The consumer stream waits on an event
    after it and submits compute in compute queue order, before the collective ends.
    """
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        tensor = torch.ones(128, device="neuron")
        consumer_stream = torch.neuron.Stream()
        dist.all_reduce(tensor)
        event = torch.neuron.Event()
        event.record()
        consumer_stream.wait_event(event)
        with torch.neuron.stream(consumer_stream):
            result = tensor * 2
        print("CONSUMER_SUBMITTED=1", flush=True)

        root_error = wait_for_stall()
        consumer_start = time.monotonic()
        try:
            consumer_stream.synchronize()
        except Exception as error:
            consumer_error = str(error)
        else:
            fail(f"The consumer completed with {result[0].item()}.")
        consumer_elapsed = time.monotonic() - consumer_start

        if consumer_error != root_error:
            fail(f"The consumer stream error differs: {consumer_error}")
        if consumer_elapsed >= 2:
            fail(f"The consumer stream failed after {consumer_elapsed:.3f} seconds.")

        print(f"ROOT_ERROR={root_error}", flush=True)
        print("RUN_AHEAD_CONSUMER_FAILED=1", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, _, _ = _run_regression_case(tmp_path, worker)

    _assert_regression_stall(rank_zero_log)
    assert "CONSUMER_SUBMITTED=1" in rank_zero_log
    assert "RUN_AHEAD_CONSUMER_FAILED=1" in rank_zero_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_pinned_block_of_stalled_copy_is_not_reused(tmp_path):
    """Verify that a pinned block with a stalled device-to-host copy is not reused.

    The copy waits behind the stalled collective. The caller frees its destination,
    so the allocator records an event that later completes with the stall error.
    """
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        # Control: a freed block with no pending copy returns to the pool.
        control = torch.empty(1024, pin_memory=True)
        free_block = control.data_ptr()
        del control
        control = torch.empty(1024, pin_memory=True)
        if control.data_ptr() != free_block:
            fail("The allocator did not reuse a free pinned block.")
        del control

        source = torch.ones(1024, device="neuron")
        dist.all_reduce(source)
        destination = torch.empty(1024, pin_memory=True)
        if not destination.is_pinned():
            fail("The destination is not pinned.")
        destination.copy_(source, non_blocking=True)
        stalled_block = destination.data_ptr()
        del destination
        print("PINNED_COPY_FREED=1", flush=True)

        root_error = wait_for_stall()
        print(f"ROOT_ERROR={root_error}", flush=True)
        reused = [torch.empty(1024, pin_memory=True) for _ in range(4)]
        if any(block.data_ptr() == stalled_block for block in reused):
            fail("The allocator reused the block of the stalled copy.")
        print("PINNED_BLOCK_NOT_REUSED=1", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, _, _ = _run_regression_case(tmp_path, worker)

    _assert_regression_stall(rank_zero_log)
    assert "PINNED_COPY_FREED=1" in rank_zero_log
    assert "PINNED_BLOCK_NOT_REUSED=1" in rank_zero_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_shorter_process_group_timeout_warns_once(tmp_path):
    """Verify the warning for a process group timeout below the stall timeout."""
    worker = _make_regression_worker(
        """\
        import datetime

        dist.new_group(ranks=[0, 1], timeout=datetime.timedelta(seconds=2))
        dist.new_group(ranks=[0, 1], timeout=datetime.timedelta(seconds=3))
        dist.barrier()
        print("GROUPS_CREATED=1", flush=True)
        os._exit(0)
        """
    )
    rank_zero_log, rank_one_log, _ = _run_regression_case(tmp_path, worker, wait_for_rank_one=True)

    assert "GROUPS_CREATED=1" in rank_zero_log
    warning = "The process group timeout is shorter than the stall timeout."
    assert rank_zero_log.count(warning) == 1
    assert warning not in rank_one_log


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_process_exits_normally_after_p2p_stall(tmp_path):
    """Verify normal exit after a P2P batch stalls."""
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        tensor = torch.ones(128, device="neuron")
        pending_work = dist.irecv(tensor, src=1)
        root_error = wait_for_stall()
        print(f"ROOT_ERROR={root_error}", flush=True)
        print("NORMAL_EXIT_AFTER_P2P_STALL=1", flush=True)
        """
    )
    rank_zero_log = _run_normal_exit_case(tmp_path, worker, host_cc_enabled=True)

    root_error = re.search(r"^ROOT_ERROR=(.+)$", rank_zero_log, re.MULTILINE)
    assert root_error, rank_zero_log[-4000:]
    assert re.search(r"RDMA P2P timeout after 5000ms", root_error.group(1))
    assert "NORMAL_EXIT_AFTER_P2P_STALL=1" in rank_zero_log
    _assert_core_reclaimed(tmp_path)


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_process_exits_normally_after_host_cc_device_incomplete_stall(tmp_path):
    """Verify normal exit with an incomplete HostCC device request."""
    worker = _make_regression_worker(
        """\
        tensor = torch.ones(128, device="neuron")
        collective_stream = torch.neuron.Stream()
        collective_stream.wait_stream(torch_neuronx.default_stream())
        with torch.neuron.stream(collective_stream):
            dist.all_reduce(tensor)
        collective_stream.synchronize()
        print("MATCHING_WARMUP_COMPLETED=1", flush=True)

        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        with torch.neuron.stream(collective_stream):
            dist.all_reduce(tensor)
        root_error = wait_for_stall()
        print(f"ROOT_ERROR={root_error}", flush=True)
        print("NORMAL_EXIT_AFTER_HOST_CC_DEVICE_INCOMPLETE=1", flush=True)
        """
    )
    rank_zero_log = _run_normal_exit_case(tmp_path, worker, host_cc_enabled=True)

    root_error = re.search(r"^ROOT_ERROR=(.+)$", rank_zero_log, re.MULTILINE)
    assert root_error, rank_zero_log[-4000:]
    assert re.search(
        r"Neuron operation timed out after 5s: op=allreduce, stream=\d+, "
        r"phase=device_incomplete, sequence=\d+\.",
        root_error.group(1),
    )
    assert "MATCHING_WARMUP_COMPLETED=1" in rank_zero_log
    assert "NORMAL_EXIT_AFTER_HOST_CC_DEVICE_INCOMPLETE=1" in rank_zero_log
    _assert_core_reclaimed(tmp_path)


@pytest.mark.timeout(_PARENT_TIMEOUT_SECONDS + _CLEANUP_BUDGET_SECONDS)
def test_process_exits_normally_after_stall(tmp_path):
    """Verify normal exit after a pre-sequence stall."""
    worker = _make_regression_worker(
        """\
        if rank == 1:
            time.sleep(300)
            fail("The peer sleep ended.")

        dist.all_reduce(torch.ones(128, device="neuron"))
        root_error = wait_for_stall()
        print(f"ROOT_ERROR={root_error}", flush=True)
        print("NORMAL_EXIT_AFTER_STALL=1", flush=True)
        """
    )
    rank_zero_log = _run_normal_exit_case(tmp_path, worker, host_cc_enabled=False)

    _assert_regression_stall(rank_zero_log)
    assert "NORMAL_EXIT_AFTER_STALL=1" in rank_zero_log
    _assert_core_reclaimed(tmp_path)
