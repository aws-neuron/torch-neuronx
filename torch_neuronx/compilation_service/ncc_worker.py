"""Long-lived neuronx-cc worker of the compilation service: it imports the compiler once and runs
each compile in a forked child.

  python ncc_worker.py --socket PATH [--owner-pid PID]

NeuronCompilationService starts one worker and sends each compile of its workers to it, so a
compile does not pay the Python import time of the compiler. The worker runs only the compiler
install of the neuronx-cc that it imports, and it takes no torch_neuronx import. A compile gets the
environment of the worker, which is the environment of the service when the service started.

The worker listens on a unix socket at PATH that only the current user can connect to. Each
connection carries one compile, in the JSONL protocol of the neuronx-cc CommandDriverSocket with a
hello first:
  Hello:    {"type": "hello", "protocol": 1, "version": "<neuronx-cc version>"}\n  (worker, first)
  Request:  {"argv": [...], "cwd": "/path"}\n
  Response: {"type": "stdout" | "stderr", "data": "..."}\n  (streamed)
            {"type": "result", "exit_code": N}\n  (last)
argv has no program name. exit_code is the one of a direct call, 128 + N for a compile killed by
signal N.

A forked handler serves each connection and forks the compile in its own process group, so
compiles run in parallel and isolated. The handler kills the compile group when the client closes
the connection, or only its write side, or when the handler stops; a SIGKILL to the handler kills
only the top process of the compile. A connection closed before the hello was not served and can
be retried. SIGTERM and the exit of the process that started the worker remove the socket;
running compiles finish first.
"""

import argparse
import codecs
import contextlib
import ctypes
import fcntl
import importlib
import json
import logging
import os
import selectors
import signal
import socket
import stat
import sys
import traceback

PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 64 << 20
REQUEST_TIMEOUT_SECONDS = 60
STOP_SIGNALS = {signal.SIGTERM, signal.SIGINT}
COMPILE_EXIT_POLL_SECONDS = 0.5
READ_BYTES = 1 << 16

# Modules that a compile imports after the commands and jobs are loaded, with most of the import
# time. To check the list after a compiler upgrade: run one real compile and save its sys.modules;
# in a fresh python, run preload() without this list; then import each saved module that is not in
# sys.modules yet, time each import, and sort. Add any module over about 20 ms (in 2.28, the three
# below took 468, 65 and 56 ms, and the next one 17 ms). A missing module costs only its import
# time in each compile, and preload() skips a module that a release no longer has.
PRELOAD_MODULES = (
    "neuronxcc.starfish.penguin.Compile",
    "neuronxcc.starfish.birpy.BasicBlock",
    "nki",
)


def compile_main():
    """Runs one compile with sys.argv set, as a direct neuronx-cc call does."""
    from neuronxcc.driver.CommandDriverMain import main

    main()


def main(argv):
    args = parse_args(argv)
    close_inherited_fds()
    # A parent that ignores SIGCHLD passes that on through exec, and waitpid then fails.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    # SystemExit runs the cleanup below, and in a connection handler it kills the compile.
    for signum in STOP_SIGNALS:
        signal.signal(signum, lambda signum, frame: sys.exit(128 + signum))
    # Blocked until the cleanup below covers the socket. The threads that the preload starts
    # inherit this mask, so a stop signal reaches the main thread, which blocks it around each fork.
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        listener = listen(args.socket)
    except OSError as e:  # FileExistsError, a path that is too long, a missing directory
        sys.exit(f"ncc_worker: cannot listen on {args.socket}: {e}")
    socket_id = file_id(args.socket)
    try:
        preload()
        unblock_stop_signals()
        serve(listener, args.socket, socket_id, args.owner_pid)
    finally:
        unlink_if_same(args.socket, socket_id)


def close_inherited_fds():
    """Closes every fd above stderr: the worker lives long, and every compile inherits its fds."""
    try:
        # Only the open ones: the fd limit can be very large, and closerange tries each number.
        open_fds = [int(name) for name in os.listdir("/proc/self/fd")]
    except OSError:
        os.closerange(3, os.sysconf("SC_OPEN_MAX"))
        return
    for fd in open_fds:
        if fd > 2:
            with contextlib.suppress(OSError):
                os.close(fd)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="ncc_worker",
        description="Import the compiler once and run each compile in a forked child.",
    )
    parser.add_argument("--socket", required=True, help="Path of the unix socket to listen on.")
    parser.add_argument(
        "--owner-pid",
        type=int,
        default=os.getppid(),
        help="Exit when this process, the parent of the worker, exits. Default: the parent now.",
    )
    return parser.parse_args(argv)


def listen(path):
    """Binds a socket at path that only the current user can connect to.

    Replaces a socket that no process listens on.
    """
    remove_stale_socket(path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        listener.bind(path)
    finally:
        os.umask(old_umask)
    listener.listen(socket.SOMAXCONN)
    return listener


def remove_stale_socket(path):
    try:
        if not stat.S_ISSOCK(os.lstat(path).st_mode):
            raise FileExistsError(f"{path} exists and is not a socket")
    except FileNotFoundError:
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        try:
            probe.connect(path)
        except ConnectionRefusedError:
            os.unlink(path)
            return
        except TimeoutError:
            pass  # a listener with a full backlog does not accept: it is alive
        except OSError as e:  # for example a socket of another user
            raise FileExistsError(f"cannot probe the socket {path}: {e}") from e
    raise FileExistsError(f"another process listens on {path}")


def file_id(path):
    st = os.lstat(path)
    return st.st_dev, st.st_ino


def unlink_if_same(path, expected_id):
    """Removes path if it is still the file with expected_id, so a newer worker keeps its socket."""
    with contextlib.suppress(FileNotFoundError):
        if file_id(path) == expected_id:
            os.unlink(path)


def preload():
    """Imports what a compile imports. Only an optimization: each step that a compiler release does
    not support is skipped, and the compile imports the rest itself."""
    root_logger = logging.getLogger()
    handlers = root_logger.handlers[:]
    level = root_logger.level
    try:
        from neuronxcc.driver import CommandDriverMain

        steps = [
            CommandDriverMain.CommandDriver,  # imports every command
            load_all_jobs,
            *(lambda name=name: importlib.import_module(name) for name in PRELOAD_MODULES),
        ]
        for step in steps:
            try:
                step()
            except Exception as e:
                print(f"ncc_worker: preload step skipped: {e!r}", file=sys.stderr)
    finally:
        # Job imports can add a handler. Let each compile configure its own logging.
        root_logger.handlers[:] = handlers
        root_logger.setLevel(level)


def load_all_jobs():
    from neuronxcc.driver.commands.CompileCommand import CompileCommand

    CompileCommand(parent_command="neuronx-cc").jobRegistry.loadAllJobs()


def serve(listener, path, socket_id, owner_pid):
    """Serves connections until the process with owner_pid exits."""
    sel = selectors.DefaultSelector()
    sel.register(listener, selectors.EVENT_READ)
    children = set()
    while True:
        if sel.select(timeout=1.0):
            with contextlib.suppress(ConnectionAbortedError):
                conn, _ = listener.accept()
                if pid := fork_connection_handler(listener, conn):
                    children.add(pid)
        reap(children)
        if os.getppid() != owner_pid:
            break
    # New clients get ENOENT; the queued ones are still served here.
    unlink_if_same(path, socket_id)
    serve_backlog_and_wait(listener, children)


def serve_backlog_and_wait(listener, children):
    listener.setblocking(False)
    with contextlib.suppress(BlockingIOError):
        while True:
            conn, _ = listener.accept()
            conn.setblocking(True)
            if pid := fork_connection_handler(listener, conn):
                children.add(pid)
    listener.close()
    for pid in children:
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)


def reap(children):
    for pid in list(children):
        try:
            done = os.waitpid(pid, os.WNOHANG)[0] == pid
        except ChildProcessError:
            done = True
        if done:
            children.discard(pid)


def fork_with_stop_signals_blocked():
    """Forks with SIGTERM and SIGINT blocked: a Python signal handler that runs inside an at-fork
    callback (logging registers some) is ignored, and the signal would be lost. The parent unblocks
    at once; the child must call unblock_stop_signals."""
    sys.stdout.flush()
    sys.stderr.flush()
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        pid = os.fork()
    except OSError:
        unblock_stop_signals()
        raise
    if pid != 0:
        unblock_stop_signals()
    return pid


def unblock_stop_signals():
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)


def fork_connection_handler(listener, conn):
    """Returns the pid of the handler, or None when the fork fails and conn is closed unserved."""
    try:
        pid = fork_with_stop_signals_blocked()
    except OSError:
        conn.close()
        return None
    if pid != 0:
        conn.close()
        return pid
    exit_code = 1
    try:
        unblock_stop_signals()
        listener.close()
        handle_connection(conn)
        exit_code = 0
    except SystemExit:
        pass  # a signal to the worker; handle_connection killed the compile
    # BaseException, not Exception: nothing may unwind out of a forked child into the serve loop
    # of the worker, so this child always reaches os._exit.
    except BaseException:
        with contextlib.suppress(BaseException):
            traceback.print_exc()
    finally:
        os._exit(exit_code)


def handle_connection(conn):
    import neuronxcc

    send(conn, {"type": "hello", "protocol": PROTOCOL_VERSION, "version": neuronxcc.__version__})
    try:
        request = read_request(conn)
    except (ValueError, TimeoutError) as e:
        send_error(conn, f"bad request: {e}")
        return
    except OSError:
        return  # the client is gone
    try:
        pid, out_r, err_r = start_compile(conn, request)
    except OSError as e:
        send_error(conn, f"cannot start the compile: {e}")
        return
    # The compile has a process group of its own, so a signal to the group of the worker does not
    # reach it: this handler kills it when the handler stops for any reason.
    try:
        if forward_output(conn, out_r, err_r, pid):
            kill_compile(pid)
        exit_code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    except BaseException:
        kill_compile(pid)
        raise
    send(conn, {"type": "result", "exit_code": exit_code if exit_code >= 0 else 128 - exit_code})


def start_compile(conn, request):
    """Forks the compile with its stdout and stderr on pipes. Returns its pid and the read ends."""
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    pid = fork_with_stop_signals_blocked()
    if pid == 0:
        run_compile(request, conn, (out_r, err_r), out_w, err_w)
    # Both processes set the group, so that kill_compile cannot run before the child sets it.
    with contextlib.suppress(OSError):
        os.setpgid(pid, pid)
    os.close(out_w)
    os.close(err_w)
    return pid, out_r, err_r


def kill_compile(pid):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def read_request(conn):
    conn.settimeout(REQUEST_TIMEOUT_SECONDS)
    # recv, not a file object: a signal during the finalizer of a file object prints a traceback.
    line = bytearray()
    while not line.endswith(b"\n") and len(line) <= MAX_REQUEST_BYTES:
        chunk = conn.recv(READ_BYTES)
        if not chunk:
            break
        line += chunk
    conn.settimeout(None)
    if not line.endswith(b"\n"):
        raise ValueError("the request is incomplete or too large")
    request = json.loads(line)
    if not isinstance(request, dict):
        raise ValueError("the request must be a JSON object")
    argv, cwd = request.get("argv"), request.get("cwd")
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        raise ValueError("argv must be a list of strings")
    if not isinstance(cwd, str):
        raise ValueError("cwd must be a string")
    return argv, cwd


def run_compile(request, conn, read_ends, out_w, err_w):
    """Runs in the compile child with stdout and stderr on the pipes. Never returns."""
    exit_code = 1
    try:
        conn.close()
        for fd in read_ends:
            os.close(fd)
        handler_pid = os.getppid()
        # A process group of its own, so a closed connection kills the compile and its children.
        os.setpgid(0, 0)
        die_with_parent()
        if os.getppid() != handler_pid:
            os._exit(128 + signal.SIGKILL)  # the handler died before die_with_parent
        for signum in STOP_SIGNALS:
            signal.signal(signum, signal.SIG_DFL)
        unblock_stop_signals()
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.close(devnull)
        os.dup2(out_w, 1)
        os.dup2(err_w, 2)
        os.close(out_w)
        os.close(err_w)
        argv, cwd = request
        os.chdir(cwd)
        sys.argv = ["neuronx-cc", *argv]
        compile_main()
        exit_code = 0
    except SystemExit as e:
        exit_code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, int | None):
            print(e.code, file=sys.stderr)  # as the interpreter does for sys.exit("message")
    # BaseException, not Exception: nothing may unwind out of the compile child into the code of
    # its handler, so the child always reaches os._exit.
    except BaseException:
        with contextlib.suppress(BaseException):
            traceback.print_exc()
    finally:
        with contextlib.suppress(BaseException):
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(exit_code & 0xFF)


def die_with_parent():
    """Makes the kernel kill this process when its parent dies, even by SIGKILL."""
    pr_set_pdeathsig = 1
    ctypes.CDLL(None).prctl(pr_set_pdeathsig, ctypes.c_ulong(signal.SIGKILL))


def forward_output(conn, out_r, err_r, pid):
    """Sends the compile output to conn until both pipes end or the compile exits.

    A process that the compile started can keep the pipes open, so the exit of pid also ends the
    output, after what the pipes hold. Returns True when the client closed the connection first.
    """
    sel = selectors.DefaultSelector()
    sel.register(conn, selectors.EVENT_READ)
    streams = {}
    for fd, stream in ((out_r, "stdout"), (err_r, "stderr")):
        streams[fd] = (stream, codecs.getincrementaldecoder("utf-8")(errors="backslashreplace"))
        sel.register(fd, selectors.EVENT_READ)

    def forward(fd, data):
        """Sends data read from fd; empty data ends fd."""
        stream, decoder = streams[fd]
        if text := decoder.decode(data, final=not data):
            send(conn, {"type": stream, "data": text})
        if not data:
            del streams[fd]
            sel.unregister(fd)
            os.close(fd)

    while streams:
        for key, _ in sel.select(timeout=COMPILE_EXIT_POLL_SECONDS):
            if key.fileobj is conn:
                if client_closed(conn):
                    return True
            else:
                forward(key.fd, os.read(key.fd, READ_BYTES))
        # WNOWAIT leaves the compile to the waitpid of the caller.
        if streams and os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            for fd in list(streams):
                # At most what the pipe holds: a process that the compile started can keep writing.
                os.set_blocking(fd, False)
                for _ in range(-(-fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ) // READ_BYTES)):
                    if not (data := read_available(fd)):
                        break
                    forward(fd, data)
                forward(fd, b"")
    return False


def read_available(fd):
    try:
        return os.read(fd, READ_BYTES)
    except BlockingIOError:
        return b""


def client_closed(conn):
    try:
        return not conn.recv(READ_BYTES)
    except OSError:
        return True


def send(conn, message):
    # A client that is gone is seen by forward_output, which kills the compile.
    with contextlib.suppress(OSError):
        conn.sendall(json.dumps(message).encode() + b"\n")


def send_error(conn, message):
    send(conn, {"type": "stderr", "data": f"ncc_worker: {message}\n"})
    send(conn, {"type": "result", "exit_code": 1})


if __name__ == "__main__":
    main(sys.argv[1:])
