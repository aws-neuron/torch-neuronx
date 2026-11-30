"""Reset the NeuronCores of a device once for all local ranks on that device.

``nrt_init`` resets the cores of the calling process. The driver merges the reset
requests of a device only while they wait in its queue. Ranks that share a device
reach ``nrt_init`` at different times, so the device gets two or more serial resets.
At ``import torch_neuronx``, the first local rank of each device to get there starts a
helper process that resets the cores of all its peers with one request. The helper runs
while the ranks do their other startup work. Every runtime init waits for the helper, and
the ranks in ``init_process_group`` then initialize the runtime without a reset.

Set ``TORCH_NEURONX_COALESCED_CORE_RESET=0`` to keep the per-rank reset. An
explicit ``NEURON_RT_RESET_CORES`` value always applies.
"""

import contextlib
import fcntl
import logging
import os
import stat
import subprocess
import sys
import tempfile
import time

from .utils import local_agent_id

logger = logging.getLogger(__name__)

ENABLE_ENV = "TORCH_NEURONX_COALESCED_CORE_RESET"
_RESET_ENV = "NEURON_RT_RESET_CORES"
_HELPER_TIMEOUT_S = 300
# The launcher starts the local ranks of one job within this time of each other.
_CLAIM_WINDOW_S = 60
_POLL_S = 0.05
_pending_reset = None

# Runs in a fresh interpreter: nrt_init resets the visible cores, nrt_close releases them.
# PR_SET_PDEATHSIG ends the helper with its rank, so a killed job does not keep the cores.
_HELPER = """
import ctypes, os, sys
ctypes.CDLL(None).prctl(1, 9)
if os.getppid() != int(sys.argv[2]):
    sys.exit("The rank process exited before the helper started.")
lib = ctypes.CDLL(sys.argv[1])
lib.nrt_init.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
status = lib.nrt_init(1, b"", b"")
if status != 0:
    sys.exit(f"nrt_init failed with status {status}.")
lib.nrt_close()
import fcntl
flags = os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC
lock = os.open(sys.argv[3] + ".lock", flags | os.O_CREAT, 0o600)
fcntl.flock(lock, fcntl.LOCK_EX)
claim = os.open(sys.argv[3], flags)
os.write(claim, b" ok")
"""


def visible_core_for_rank(visible_cores, local_rank):
    """Return the ``NEURON_RT_VISIBLE_CORES`` value a local rank uses.

    Args:
        visible_cores (str or None): The launcher's ``NEURON_RT_VISIBLE_CORES``.
        local_rank (int): Local process rank.

    Returns:
        str: The rank's core identifier (or the unchanged single identifier).

    Raises:
        RuntimeError: If ``local_rank`` exceeds the available core identifiers.
        ValueError: If a range endpoint is not an integer.
    """
    if not visible_cores:
        return str(local_rank)
    if "," in visible_cores:
        cores = [c.strip() for c in visible_cores.split(",")]
    elif "-" in visible_cores:
        start, end = visible_cores.split("-", 1)
        cores = [str(c) for c in range(int(start), int(end) + 1)]
    else:
        return visible_cores
    if local_rank >= len(cores):
        raise RuntimeError(
            f"local_rank {local_rank} exceeds available visible cores ({len(cores)})"
        )
    return cores[local_rank]


def device_reset_plan(visible_cores, local_rank, local_world_size):
    """Group the local ranks by device and return this rank's reset group.

    Args:
        visible_cores (str or None): The launcher's ``NEURON_RT_VISIBLE_CORES``.
        local_rank (int): Local process rank.
        local_world_size (int): Number of ranks on this host.

    Returns:
        str or None: The ``NEURON_RT_VISIBLE_CORES`` range that covers every
        local rank on the device of this rank. ``None`` when the plan does not
        apply: one rank per device, a single core identifier for every rank,
        or a group whose cores are not one contiguous range.
    """
    from torch_neuronx.numa import _visible_core_to_device_index

    if visible_cores and "," not in visible_cores and "-" not in visible_cores:
        return None
    try:
        cores = [int(visible_core_for_rank(visible_cores, r)) for r in range(local_world_size)]
    except (RuntimeError, ValueError):
        return None
    device = _visible_core_to_device_index(cores[local_rank])
    group = [
        r for r in range(local_world_size) if _visible_core_to_device_index(cores[r]) == device
    ]
    if len(group) < 2:
        return None
    group_cores = sorted(cores[r] for r in group)
    if group_cores != list(range(group_cores[0], group_cores[-1] + 1)):
        return None
    return f"{group_cores[0]}-{group_cores[-1]}"


def _libnrt_path():
    """Return the path of the libnrt this process loaded, or the soname."""
    with contextlib.suppress(OSError), open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split()[-1]
            if os.path.basename(path).startswith("libnrt.so"):
                return path
    return "libnrt.so.1"


def start_reset_helper(cores, claim_path):
    """Start a helper process that resets *cores*.

    Args:
        cores (str): ``NEURON_RT_VISIBLE_CORES`` value for the helper.
        claim_path (str): Claim file of the device. The helper marks it after the reset.

    Returns:
        subprocess.Popen or None: The helper process, or ``None`` if it did not start.
    """
    env = dict(os.environ)
    env["NEURON_RT_VISIBLE_CORES"] = cores
    for key in ("NEURON_RT_NUM_CORES", "NEURON_RT_ROOT_COMM_ID", _RESET_ENV):
        env.pop(key, None)
    try:
        return subprocess.Popen(
            [sys.executable, "-I", "-c", _HELPER, _libnrt_path(), str(os.getpid()), claim_path],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as exc:
        logger.warning("Core reset helper for cores %s did not start: %s", cores, exc)
        return None


def wait_reset_helper(proc, cores):
    """Wait for a helper from :func:`start_reset_helper` and return whether it succeeded.

    Args:
        proc (subprocess.Popen or None): The helper process.
        cores (str): The cores of the helper, for the log message.

    Returns:
        bool: ``True`` when the helper's ``nrt_init`` and ``nrt_close`` succeeded.
    """
    if proc is None:
        return False
    try:
        _, err = proc.communicate(timeout=_HELPER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        logger.warning(
            "Core reset helper for cores %s timed out. The ranks reset their cores.", cores
        )
        return False
    if proc.returncode != 0:
        logger.warning(
            "Core reset helper for cores %s exited with %d. The ranks reset their cores: %s",
            cores,
            proc.returncode,
            (err or "").strip()[-2000:],
        )
        return False
    return True


def _process_start(pid):
    """Return the start time of a running process, or ``None`` if it exited."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if fields[0] in "ZX" else int(fields[19])


def _read_claim(path):
    """Return ``(rank_pid, rank_start, helper_pid, helper_start, done)``, or ``None``."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        with os.fdopen(fd) as f:
            fields = f.read().split()
        if len(fields) < 4:
            return None
        return (*(int(v) for v in fields[:4]), fields[4:] == ["ok"])
    except (OSError, ValueError):
        return None


def _write_claim(path, text):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".claim-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _claim_dir():
    """Return this user's claim directory, or ``None`` if it is not private to the user."""
    directory = os.path.join(tempfile.gettempdir(), f"torch_neuronx_core_reset_{os.getuid()}")
    with contextlib.suppress(FileExistsError):
        os.mkdir(directory, 0o700)
    st = os.lstat(directory)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        logger.warning(
            "Core reset claim directory %s is not a private directory of this user. "
            "The rank resets its cores.",
            directory,
        )
        return None
    return directory


def _device_present(cores):
    from torch_neuronx.numa import _visible_core_to_device_index

    device = _visible_core_to_device_index(int(cores.split("-")[0]))
    return os.path.exists(f"/dev/neuron{device}")


def _set_runtime_wait(path, helper_pid, helper_start):
    import torch_neuronx

    torch_neuronx._C._set_core_reset_wait(path, helper_pid, helper_start)


def _wait_peer_reset(path, claim):
    deadline = time.monotonic() + _HELPER_TIMEOUT_S
    while time.monotonic() < deadline:
        helper_running = _process_start(claim[2]) == claim[3]
        current = _read_claim(path)
        if current is None or current[:4] != claim[:4]:
            return False
        if current[4] or not helper_running:
            return current[4]
        time.sleep(_POLL_S)
    logger.warning("Core reset helper of %s timed out. The rank resets its cores.", path)
    return False


def _claim_device(cores):
    """Start the reset of *cores* if this rank claims the device first.

    Returns:
        Callable[[], bool] or None: Wait for the reset. The function returns ``True``
        when the helper reset the cores. ``None`` when this rank resets its own cores.
    """
    directory = _claim_dir()
    if directory is None:
        return None
    attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    path = os.path.join(directory, f"{local_agent_id()}_{attempt}_{cores}".replace("/", "_"))
    own_start = _process_start(os.getpid())
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC
    with os.fdopen(os.open(f"{path}.lock", flags, 0o600), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        claim = _read_claim(path)
        if claim is not None and _process_start(claim[0]) == claim[1]:
            # A live claim from an earlier job does not reset the cores for this job.
            if abs(claim[1] - own_start) > _CLAIM_WINDOW_S * os.sysconf("SC_CLK_TCK"):
                return None
            _set_runtime_wait(path, claim[2], claim[3])
            return lambda: _wait_peer_reset(path, claim)
        proc = start_reset_helper(cores, path)
        helper_start = _process_start(proc.pid) if proc else None
        helper = (proc.pid, helper_start) if helper_start else (0, 0)
        try:
            _write_claim(path, f"{os.getpid()} {own_start} {helper[0]} {helper[1]}")
        except OSError:
            # Peers that find no claim start their own helper, so this one must not hold the cores.
            if proc is not None:
                proc.kill()
                proc.communicate()
            raise
    _set_runtime_wait(path, *helper)
    return lambda: wait_reset_helper(proc, cores)


def start_core_reset_at_import():
    """Start the coalesced reset of this rank's device. Return at once.

    The reset applies only when the launcher sets ``LOCAL_RANK`` and ``LOCAL_WORLD_SIZE``,
    :func:`device_reset_plan` groups two or more local ranks on the device, and the
    device exists on this host. Any error leaves the rank on its own core reset.
    """
    global _pending_reset
    if os.environ.get(ENABLE_ENV, "1") == "0" or _RESET_ENV in os.environ:
        return
    try:
        local_rank = int(os.environ["LOCAL_RANK"])
        local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    except (KeyError, ValueError):
        return
    if not 0 <= local_rank < local_world_size:
        return
    visible_cores = os.environ.get("NEURON_RT_VISIBLE_CORES")
    cores = device_reset_plan(visible_cores, local_rank, local_world_size)
    try:
        if cores is None or not _device_present(cores):
            return
        finish = _claim_device(cores)
    except (OSError, ValueError, IndexError) as exc:
        logger.warning(
            "Core reset claim for cores %s failed: %s. The rank resets its cores.", cores, exc
        )
        return
    if finish is not None:
        _pending_reset = (cores, finish)


def wait_core_reset(rank_core):
    """Wait for the reset from :func:`start_core_reset_at_import`.

    ``init_process_group`` and ``torch_neuronx._lazy_init`` call this function. Runtime inits
    from C++ wait in ``neuron_init`` for the helper that :func:`_set_runtime_wait` recorded.
    This function clears that record.

    Args:
        rank_core (str or None): The ``NEURON_RT_VISIBLE_CORES`` value of this rank.
            ``None`` waits only, and the rank resets its own cores.

    Returns:
        bool: ``True`` when the helper reset *rank_core*, so ``nrt_init`` can skip the reset.
    """
    global _pending_reset
    if _pending_reset is None:
        return False
    cores, finish = _pending_reset
    _pending_reset = None
    try:
        ok = finish()
    except (OSError, ValueError, IndexError) as exc:
        logger.warning("Core reset wait for cores %s failed: %s.", cores, exc)
        ok = False
    _set_runtime_wait("", 0, 0)
    start, end = (int(c) for c in cores.split("-"))
    return ok and rank_core is not None and rank_core.isdigit() and start <= int(rank_core) <= end


@contextlib.contextmanager
def rank_reset_skipped():
    """Run the body with ``NEURON_RT_RESET_CORES=0`` and restore the variable after."""
    os.environ[_RESET_ENV] = "0"
    try:
        yield
    finally:
        os.environ.pop(_RESET_ENV, None)
