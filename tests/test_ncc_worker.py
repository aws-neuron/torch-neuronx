"""Tests for the neuronx-cc worker of the compilation service
(torch_neuronx/compilation_service/ncc_worker.py).

The worker runs in a subprocess with a fake compile entry point and a fake neuronxcc package, so the
tests need no compiler and no device, and they do not import torch_neuronx.
"""

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

_WORKER_DIR = Path(__file__).resolve().parents[1] / "torch_neuronx" / "compilation_service"
sys.path.insert(0, str(_WORKER_DIR))
import ncc_worker  # noqa: E402

sys.path.pop(0)

# A worker with a fake compile entry point: the compile writes what it got to stdout and exits with
# its last argument. "kill" kills the compile with SIGKILL. "wait" waits until a "signal" compile
# creates the file "signal" in the cwd. "flood" forks a child that writes to stdout until the pipe
# closes. "sleep" forks a child, as a real compile does, writes both pids to the file "pid" and
# sleeps.
WORKER_SCRIPT = """
import json, os, signal, sys, time
sys.path.insert(0, os.environ["NCC_WORKER_DIR"])
import ncc_worker as CommandDriverWorker

def fake_compile_main():
  report = {"argv": sys.argv, "cwd": os.getcwd(), "value": os.environ.get("WORKER_TEST_VALUE")}
  print(json.dumps(report))
  print("fake compiler stderr", file=sys.stderr)
  mode = sys.argv[-1]
  if mode == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
  if mode == "wait":
    deadline = time.monotonic() + 30
    while not os.path.exists("signal") and time.monotonic() < deadline:
      time.sleep(0.01)
    sys.exit(0 if os.path.exists("signal") else 1)
  if mode == "signal":
    open("signal", "w").close()
    sys.exit(0)
  if mode == "orphan":
    child = os.fork()
    if child == 0:
      time.sleep(60)  # holds the stdout and stderr of the compile
      os._exit(0)
    with open("pid", "w") as f:
      f.write(str(child))
    sys.exit(0)
  if mode == "flood":
    child = os.fork()
    if child == 0:
      while True:  # writes until the worker closes the pipe
        os.write(1, b"x" * 65536)
    with open("pid", "w") as f:
      f.write(str(child))
    sys.exit(0)
  if mode == "sleep":
    child = os.fork()
    if child == 0:
      time.sleep(60)
      os._exit(0)
    with open("pid.tmp", "w") as f:
      f.write(f"{os.getpid()} {child}")
    os.rename("pid.tmp", "pid")
    time.sleep(60)
  sys.exit(int(mode))

# main of the worker, with the fake compile and without the compiler preload.
CommandDriverWorker.compile_main = fake_compile_main
CommandDriverWorker.preload = lambda: None
CommandDriverWorker.REQUEST_TIMEOUT_SECONDS = 2
owner = ["--owner-pid", sys.argv[2]] if len(sys.argv) > 2 else []
CommandDriverWorker.main(["--socket", sys.argv[1], *owner])
"""


@pytest.fixture(scope="session")
def fake_neuronxcc(tmp_path_factory):
    """A neuronxcc package with only a version, for the hello."""
    root = tmp_path_factory.mktemp("pkgs")
    (root / "neuronxcc").mkdir()
    (root / "neuronxcc" / "__init__.py").write_text('__version__ = "0.0"\n')
    return root


@pytest.fixture(autouse=True)
def worker_environment(fake_neuronxcc, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(fake_neuronxcc))
    monkeypatch.setenv("NCC_WORKER_DIR", str(_WORKER_DIR))


@pytest.fixture
def socket_path():
    # A short directory: a unix socket path must fit in sun_path (108 bytes).
    sock_dir = tempfile.mkdtemp(prefix="ncw")
    yield os.path.join(sock_dir, "worker.sock")
    shutil.rmtree(sock_dir, ignore_errors=True)


def start_worker(socket_path, env=None, script=WORKER_SCRIPT, stderr=None):
    process = subprocess.Popen([sys.executable, "-c", script, socket_path], env=env, stderr=stderr)
    deadline = time.monotonic() + 30
    while not os.path.exists(socket_path):
        assert process.poll() is None, "the worker exited at start"
        assert time.monotonic() < deadline, "the worker did not create its socket"
        time.sleep(0.01)
    return process


@pytest.fixture
def worker(socket_path):
    process = start_worker(socket_path)
    yield process
    process.terminate()
    assert process.wait(timeout=30) == 128 + signal.SIGTERM
    assert not os.path.exists(socket_path), "SIGTERM did not remove the socket"


def connect(socket_path):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(socket_path)
    return conn, conn.makefile("rb")


def send_request(conn, lines, argv, cwd):
    """Reads the hello, sends the request and returns the hello."""
    hello = json.loads(lines.readline())
    conn.sendall(json.dumps({"argv": argv, "cwd": str(cwd)}).encode() + b"\n")
    return hello


def request(socket_path, argv, cwd):
    """Returns (hello, exit code, stdout, stderr) of one compile."""
    conn, lines = connect(socket_path)
    hello = send_request(conn, lines, argv, cwd)
    output = {"stdout": "", "stderr": ""}
    for line in lines:
        message = json.loads(line)
        if message["type"] == "result":
            conn.close()
            return hello, message["exit_code"], output["stdout"], output["stderr"]
        output[message["type"]] += message["data"]
    pytest.fail("the worker closed the connection without a result")


def test_hello_names_the_protocol_and_the_compiler_version(worker, socket_path, tmp_path):
    hello, _, _, _ = request(socket_path, ["compile", "0"], str(tmp_path))
    assert hello == {"type": "hello", "protocol": 1, "version": "0.0"}


def test_compile_gets_argv_cwd_and_the_worker_environment(socket_path, tmp_path):
    process = start_worker(socket_path, env=dict(os.environ, WORKER_TEST_VALUE="from the worker"))
    try:
        _, exit_code, stdout, stderr = request(socket_path, ["compile", "0"], str(tmp_path))
    finally:
        process.kill()
        process.wait()
    report = json.loads(stdout)
    assert exit_code == 0
    assert report["argv"] == ["neuronx-cc", "compile", "0"]
    assert os.path.realpath(report["cwd"]) == os.path.realpath(tmp_path)
    assert report["value"] == "from the worker"
    assert stderr == "fake compiler stderr\n"


def test_exit_code_of_the_compile_is_returned(worker, socket_path, tmp_path):
    _, exit_code, _, _ = request(socket_path, ["compile", "3"], str(tmp_path))
    assert exit_code == 3


def test_result_comes_when_the_compile_exits_and_its_child_holds_the_output(
    worker, socket_path, tmp_path
):
    start = time.monotonic()
    _, exit_code, stdout, _ = request(socket_path, ["compile", "orphan"], str(tmp_path))
    assert exit_code == 0
    assert json.loads(stdout)["argv"][-1] == "orphan"
    assert time.monotonic() - start < 30
    os.kill(int((tmp_path / "pid").read_text()), signal.SIGKILL)


def test_result_comes_when_the_compile_exits_and_its_child_keeps_writing(
    worker, socket_path, tmp_path
):
    start = time.monotonic()
    _, exit_code, _, _ = request(socket_path, ["compile", "flood"], str(tmp_path))
    assert exit_code == 0
    assert time.monotonic() - start < 30
    with contextlib.suppress(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), signal.SIGKILL)


def test_failed_fork_closes_the_connection_unserved_and_the_worker_goes_on(socket_path, tmp_path):
    # The first fork, of the first handler, fails as under RLIMIT_NPROC.
    failing_fork = """
import errno, os
real_fork = os.fork
def fork():
  os.fork = real_fork
  raise OSError(errno.EAGAIN, "fork failed")
os.fork = fork
"""
    process = start_worker(socket_path, script=failing_fork + WORKER_SCRIPT)
    try:
        conn, lines = connect(socket_path)
        assert lines.readline() == b""  # no hello: the client can retry
        lines.close()
        conn.close()
        _, exit_code, _, _ = request(socket_path, ["compile", "0"], str(tmp_path))
        assert exit_code == 0
    finally:
        process.kill()
        process.wait()


def test_compile_killed_by_a_signal_returns_128_plus_the_signal(worker, socket_path, tmp_path):
    _, exit_code, _, _ = request(socket_path, ["compile", "kill"], str(tmp_path))
    assert exit_code == 128 + signal.SIGKILL


def test_compiles_run_at_the_same_time(worker, socket_path, tmp_path):
    # The first compile ends only after the second one has run.
    pending = [connect(socket_path) for _ in range(2)]
    for (conn, lines), mode in zip(pending, ["wait", "signal"], strict=True):
        send_request(conn, lines, ["compile", mode], tmp_path)
    codes = []
    for conn, lines in pending:
        codes.append([json.loads(line) for line in lines][-1]["exit_code"])
        conn.close()
    assert codes == [0, 0]


def wait_for_pids(pid_file):
    """Returns the pids of a "sleep" compile and of its child."""
    deadline = time.monotonic() + 30
    while not pid_file.exists():
        assert time.monotonic() < deadline, "the compile did not start"
        time.sleep(0.01)
    return [int(pid) for pid in pid_file.read_text().split()]


def wait_until_gone(pid):
    deadline = time.monotonic() + 30
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        assert time.monotonic() < deadline, f"the compile {pid} still runs"
        time.sleep(0.01)


def test_closing_the_connection_kills_the_compile(worker, socket_path, tmp_path):
    conn, lines = connect(socket_path)
    send_request(conn, lines, ["compile", "sleep"], tmp_path)
    pids = wait_for_pids(tmp_path / "pid")
    lines.close()  # the reader holds the socket open too
    conn.close()
    for pid in pids:
        wait_until_gone(pid)


def test_request_that_does_not_arrive_times_out(worker, socket_path):
    conn, lines = connect(socket_path)
    lines.readline()
    messages = [json.loads(line) for line in lines]
    conn.close()
    assert messages[-1] == {"type": "result", "exit_code": 1}
    assert "bad request" in messages[0]["data"]


def test_handler_stopped_by_sigterm_kills_the_compile(worker, socket_path, tmp_path):
    # A SIGTERM to the process group of the worker reaches the handler, not the compile.
    conn, lines = connect(socket_path)
    send_request(conn, lines, ["compile", "sleep"], tmp_path)
    pids = wait_for_pids(tmp_path / "pid")
    with open(f"/proc/{pids[0]}/stat") as f:
        handler_pid = int(f.read().rsplit(")", 1)[1].split()[1])
    os.kill(handler_pid, signal.SIGTERM)
    # Also the child of the compile: PR_SET_PDEATHSIG reaches only the compile.
    for pid in pids:
        wait_until_gone(pid)
    lines.close()
    conn.close()


def test_client_reset_during_the_request_prints_no_traceback(socket_path, tmp_path):
    process = start_worker(socket_path, stderr=subprocess.PIPE)
    try:
        conn, lines = connect(socket_path)
        conn.sendall(b'{"argv": ')
        conn.recv(1, socket.MSG_PEEK)  # waits for the hello and leaves it unread
        lines.close()
        conn.close()  # with unread data, so the next recv of the worker fails with ECONNRESET
        _, exit_code, _, _ = request(socket_path, ["compile", "0"], str(tmp_path))
    finally:
        process.terminate()
        _, stderr = process.communicate(timeout=30)
    assert exit_code == 0
    assert b"Traceback" not in stderr


@pytest.mark.parametrize(
    "body",
    [b"not json\n", b"[]\n", b'{"argv": "compile", "cwd": "/"}\n', b'{"argv": [], "cwd": 1}\n'],
)
def test_bad_request_exits_1(worker, socket_path, body):
    conn, lines = connect(socket_path)
    lines.readline()
    conn.sendall(body)
    messages = [json.loads(line) for line in lines]
    conn.close()
    assert messages[-1] == {"type": "result", "exit_code": 1}
    assert "bad request" in messages[0]["data"]


def test_listen_replaces_a_stale_socket_and_keeps_other_files(socket_path, tmp_path):
    ncc_worker.listen(socket_path).close()
    ncc_worker.listen(socket_path).close()
    assert os.stat(socket_path).st_mode & 0o777 == 0o600

    regular = tmp_path / "file"
    regular.write_text("keep")
    with pytest.raises(FileExistsError):
        ncc_worker.listen(str(regular))
    assert regular.read_text() == "keep"


def test_listen_refuses_a_socket_that_another_process_listens_on(worker, socket_path):
    with pytest.raises(FileExistsError):
        ncc_worker.listen(socket_path)
    # The running worker still owns the path.
    _, lines = connect(socket_path)
    assert json.loads(lines.readline())["type"] == "hello"


def test_threads_of_the_preload_block_the_stop_signals(socket_path):
    # A stop signal that another thread takes runs the handler of the main thread at any point, also
    # inside an at-fork callback, where it is lost.
    code = """
import signal, sys, threading
sys.path.insert(0, sys.argv[2])
import ncc_worker as w
masks = []
def preload():
  mask = lambda: masks.append(signal.pthread_sigmask(signal.SIG_BLOCK, []))
  thread = threading.Thread(target=mask)
  thread.start()
  thread.join()
w.preload = preload
w.serve = lambda *args: print(sorted(masks[0] & w.STOP_SIGNALS) == sorted(w.STOP_SIGNALS))
w.main(["--socket", sys.argv[1]])
"""
    result = subprocess.run(
        [sys.executable, "-c", code, socket_path, str(_WORKER_DIR)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "True"


def test_worker_exits_when_the_process_that_started_it_exits(socket_path):
    # The process that starts the worker writes the worker pid and exits at once.
    code = (
        "import os, subprocess, sys; "
        "args = [sys.executable, '-c', sys.argv[1], sys.argv[2], str(os.getpid())]; "
        "print(subprocess.Popen(args).pid)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, WORKER_SCRIPT, socket_path],
        capture_output=True,
        text=True,
        check=True,
    )
    worker_pid = int(result.stdout)
    deadline = time.monotonic() + 30
    while True:
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            break
        assert time.monotonic() < deadline, "the worker still runs"
        time.sleep(0.05)
    assert not os.path.exists(socket_path)


def test_preload_skips_what_the_compiler_does_not_have():
    # The neuronxcc of this test has a CommandDriverMain only: the other steps are skipped, not
    # fatal.
    code = """
import sys, types
sys.path.insert(0, sys.argv[1])
import ncc_worker
driver = types.ModuleType("neuronxcc.driver")
driver.CommandDriverMain = types.SimpleNamespace(CommandDriver=lambda: None)
sys.modules["neuronxcc.driver"] = driver
ncc_worker.preload()
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(_WORKER_DIR)], capture_output=True, text=True, check=True
    )
    assert "preload step skipped" in result.stderr


@pytest.mark.parametrize("preload_fails", [False, True])
def test_preload_preserves_the_stderr_of_a_direct_compile(
    socket_path, tmp_path, monkeypatch, preload_fails
):
    package = tmp_path / "neuronxcc"
    commands = package / "driver" / "commands"
    commands.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "0.0"\n')
    (package / "driver" / "__init__.py").touch()
    (commands / "__init__.py").touch()
    (commands / "CompileCommand.py").write_text(
        """
import logging

class CompileCommand:
    def __init__(self, parent_command):
        self.jobRegistry = self

    def loadAllJobs(self):
        logging.basicConfig(level=logging.INFO)
"""
        + ('        raise RuntimeError("preload failed")\n' if preload_fails else "")
    )
    (package / "driver" / "CommandDriverMain.py").write_text(
        """
import logging
import sys
from neuronxcc.driver.commands.CompileCommand import CompileCommand

class CommandDriver:
    pass

def main():
    logging.basicConfig(level=logging.ERROR, format="%(message)s")
    try:
        CompileCommand(parent_command="neuronx-cc").jobRegistry.loadAllJobs()
    except RuntimeError:
        pass
    print("hlo2penguin: invalid option", file=sys.stderr)
    logging.info("Subcommand returned with exitcode=70")
    sys.exit(70)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    direct = subprocess.run(
        [sys.executable, "-c", "from neuronxcc.driver.CommandDriverMain import main; main()"],
        capture_output=True,
        text=True,
    )
    process = start_worker(
        socket_path,
        script=(
            "import os, sys; sys.path.insert(0, os.environ['NCC_WORKER_DIR']); "
            "import ncc_worker; ncc_worker.main(['--socket', sys.argv[1]])"
        ),
        stderr=subprocess.PIPE,
    )
    try:
        _, exit_code, stdout, stderr = request(socket_path, ["compile"], tmp_path)
    finally:
        process.terminate()
        process.communicate(timeout=30)
    assert exit_code == direct.returncode == 70
    assert stdout == direct.stdout
    assert stderr == direct.stderr == "hlo2penguin: invalid option\n"
