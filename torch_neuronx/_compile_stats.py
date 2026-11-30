"""Per-rank compile stats file for a cold-start report.

Set ``TORCH_NEURONX_OP_TIMELINE=1`` to turn the stats on, together with the op timeline dump.
Each process writes ``compile_stats_rank<RANK>.json`` in ``TORCH_NEURONX_METRICS_DIR`` (default
``/tmp``) at exit, or ``compile_stats_<host>_<pid>.json`` when ``RANK`` is not set.

The file contains the native stats of ``_C._compile_stats_json()`` (milestones, own neuronx-cc
compiles, idle intervals of each stream that wait for a NEFF) and the Dynamo phases. A Dynamo phase
is a ``dynamo_timed`` span. ``dynamo_timed`` sends each span to ``ChromiumEventLogger`` also when no
profiler runs, so the stats wrap ``ChromiumEventLogger.log_event_end``. All times are Unix epoch
nanoseconds.

The ``metrics`` key holds ``torch_neuronx.metrics.get_metrics_dict()``: the totals of the per-phase
durations and the cache counters. It is empty when ``TORCH_NEURONX_METRICS_ENABLED`` is not 1.
"""

import atexit
import contextlib
import json
import logging
import os
import socket
import tempfile
import threading
import time

ENABLE_ENV = "TORCH_NEURONX_OP_TIMELINE"
SCHEMA_VERSION = 1
MAX_PHASES = 100000

logger = logging.getLogger(__name__)
_state = None


class _State:
    def __init__(self, version):
        self.version = version
        self.pid = os.getpid()
        self.hostname = socket.gethostname()
        self.lock = threading.Lock()
        self.phases = []
        self.dropped_phases = 0

    def add_phase(self, name, start_ns, end_ns):
        with self.lock:
            if len(self.phases) < MAX_PHASES:
                self.phases.append((name, start_ns, end_ns, threading.current_thread().name))
            else:
                self.dropped_phases += 1

    def file_name(self, rank):
        name = f"rank{rank}" if rank else f"{self.hostname}_{self.pid}"
        return f"compile_stats_{name}.json"

    def write(self):
        # A forked child has the copy of the parent data.
        if os.getpid() != self.pid:
            return
        try:
            self._write()
        except Exception as e:  # The stats must not stop the training process.
            logger.warning(
                "Cannot write the compile stats: %s. Unset %s to turn the stats and the op "
                "timeline dump off.",
                e,
                ENABLE_ENV,
            )

    def _write(self):
        from torch_neuronx import _C, metrics
        from torch_neuronx.neuron_dynamo_backend.metrics import METRICS_DIR_ENV, _get_metrics_dir

        native = json.loads(_C._compile_stats_json() or "{}")
        with self.lock:
            phases = list(self.phases)
            dropped = self.dropped_phases
        # A process without ops and phases writes no file. The torchrun launcher also imports
        # torch_neuronx, so its file can replace the file of a rank.
        if not native.get("ops") and not phases:
            return
        top, totals = _top_level_phases(phases)
        # Read RANK at write time: some launchers set it after the import of torch_neuronx.
        rank = os.environ.get("RANK") or None
        record = {
            "schema_version": SCHEMA_VERSION,
            "rank": rank,
            "local_rank": os.environ.get("LOCAL_RANK") or None,
            "world_size": os.environ.get("WORLD_SIZE") or None,
            "pid": self.pid,
            "hostname": self.hostname,
            "torch_neuronx_version": self.version,
            "written_unix_ns": time.time_ns(),
            **native,
            "dynamo_phases": top,
            "dynamo_phase_totals": totals,
            "dropped_dynamo_phases": dropped,
            "metrics": metrics.get_metrics_dict(),
        }
        directory = _get_metrics_dir()
        name = self.file_name(rank)
        path = os.path.join(directory, name)
        tmp = None
        try:
            os.makedirs(directory, exist_ok=True)
            # The directory can be the shared /tmp. mkstemp does not open the target of a symlink,
            # and os.replace replaces a symlink at the path, not its target.
            fd, tmp = tempfile.mkstemp(dir=directory, prefix=f"{name}.", suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                # mkstemp makes the file private. Keep the 0644 mode of the op timeline file.
                os.fchmod(f.fileno(), 0o644)
                json.dump(record, f)
            os.replace(tmp, path)
        except OSError as e:
            if tmp is not None:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
            logger.warning(
                "Cannot write the compile stats to %s: %s. Set %s to a writable directory.",
                path,
                e,
                METRICS_DIR_ENV,
            )


def _top_level_phases(phases):
    """Return the spans that no other span of the same thread contains, and totals by name."""
    totals = {}
    for name, start, end, _ in phases:
        count, total = totals.get(name, (0, 0))
        totals[name] = (count + 1, total + end - start)
    top = []
    open_end = {}
    for name, start, end, thread in sorted(phases, key=lambda p: (p[1], -p[2])):
        if end <= open_end.get(thread, -1):
            continue
        top.append({"name": name, "start_ns": start, "end_ns": end, "thread": thread})
        open_end[thread] = end
    return top, {name: {"count": c, "total_ns": t} for name, (c, t) in totals.items()}


def _wrap_chromium_logger(state):
    from torch._dynamo.utils import ChromiumEventLogger

    original = ChromiumEventLogger.log_event_end

    # Signature: (event_name, time_ns, metadata, start_time_ns, log_pt2_compile_event, compile_id).
    def log_event_end(self, *args, **kwargs):
        try:
            name = args[0] if args else kwargs["event_name"]
            end = args[1] if len(args) > 1 else kwargs["time_ns"]
            start = args[3] if len(args) > 3 else kwargs["start_time_ns"]
            state.add_phase(name, int(start), int(end))
        except (IndexError, KeyError, TypeError, ValueError):
            # A changed torch signature must not stop Dynamo. The stats lose this phase.
            logger.debug("Cannot record a Dynamo phase for the compile stats.", exc_info=True)
        return original(self, *args, **kwargs)

    ChromiumEventLogger.log_event_end = log_event_end


def install(version):
    """Start the compile stats. Call it once, when TORCH_NEURONX_OP_TIMELINE is 1."""
    global _state
    if _state is not None:
        return
    _state = _State(version)
    try:
        _wrap_chromium_logger(_state)
    except (ImportError, AttributeError) as e:
        logger.warning(
            "The compile stats have no Dynamo phases: %s. Use a torch version with "
            "ChromiumEventLogger.log_event_end.",
            e,
        )
    atexit.register(_state.write)
