"""NKI kernel support for torch-neuronx (free-function get_config)."""

import contextlib
import functools
import hashlib
import os
import sys
import warnings
from typing import Any

from filelock import Timeout
from nki.compiler.ncc_driver import FrameworkConfig
from nki.framework.compiled import CompileKernel
from torch.utils._filelock import FileLock

from torch_neuronx.python_ops.compilation.hlo_cache import CACHE_DIR


@functools.lru_cache(maxsize=1)
def _warn_trace_cache_once() -> None:
    """Emit a one-time (per-process) warning when the NKI trace cache is on."""
    if os.environ.get("NKI_ENABLE_TRACE_CACHE", "1") == "1":
        warnings.warn(
            "NKI_ENABLE_TRACE_CACHE=1: the NKI kernel compile cache is persisted "
            "across processes. The caching process may not capture all kernel "
            "environment dependencies or non-argument values and can yield stale "
            "cache hits; see the torch-neuronx environment variables documentation "
            "for details. Set NKI_ENABLE_TRACE_CACHE=0 to disable.",
            stacklevel=2,
        )


def return_types_of(config: FrameworkConfig) -> list[tuple]:
    """Extract output dtype and shape pairs from an NKI framework configuration.

    Args:
        config (FrameworkConfig): Compiled NKI framework configuration.

    Returns:
        list[tuple]: ``(dtype, shape)`` pair for each output specification.
    """
    return [(s.dtype, s.shape) for s in config.output_specs]


def backend_config_str(config: FrameworkConfig) -> str:
    """Convert an NKI framework configuration's ASCII payload to text.

    Args:
        config (FrameworkConfig): Configuration containing an ASCII payload.

    Returns:
        str: ASCII text stored in ``backend_config_b64``.

    Raises:
        UnicodeDecodeError: If the payload contains non-ASCII bytes.
    """
    return config.backend_config_b64.decode("ascii")


def _get_config_cache(kernel: CompileKernel) -> dict | None:
    """Return (or create) the per-kernel-func FrameworkConfig cache dict."""
    if kernel._get_compile_cache() is None:
        return None
    if not hasattr(kernel.func, "_config_cache"):
        kernel.func._config_cache = {}
    return kernel.func._config_cache


def _trace_cache_enabled() -> bool:
    try:
        from nki.compiler._trace_cache import is_trace_cache_enabled

        return is_trace_cache_enabled()
    except Exception:
        return False


def _trace_key(kernel: CompileKernel, kwargs: dict) -> str | None:
    """Return NKI's trace-free trace-cache key for this call, or None if NKI cannot build one."""
    try:
        inputs = kernel._convert_inputs(kernel._bind_args((), kwargs))
        key = kernel._generate_trace_cache_key(inputs, kernel._compile_opts())
    except Exception:
        return None
    if not isinstance(key, str):
        return None
    import nki

    return f"{getattr(nki, '__version__', '')}:{key}"


def _trace_cache_has(kernel: CompileKernel, kwargs: dict) -> bool:
    """True if NKI's persistent trace cache holds a valid entry for this call."""
    try:
        from nki.compiler._trace_cache import PersistentTraceCache

        inputs = kernel._convert_inputs(kernel._bind_args((), kwargs))
        key = kernel._generate_trace_cache_key(inputs, kernel._compile_opts())
        return key is not None and PersistentTraceCache().load(key) is not None
    except Exception:
        return False


def _trace(kernel: CompileKernel, kwargs: dict) -> FrameworkConfig:
    """Run an NKI trace that misses the trace cache.

    NKI's trace dependency collector returns sys.monitoring.DISABLE for each function it
    sees, so a later trace in this process records too few files. Re-arm those events first.
    """
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        monitoring.restart_events()
    return kernel.compile(**kwargs)[0]


def _write_marker(path: str) -> None:
    with open(path, "w"):
        pass


def _compile_one_rank_at_a_time(kernel: CompileKernel, kwargs: dict, trace_key: str):
    if _trace_cache_has(kernel, kwargs):
        return kernel.compile(**kwargs)[0]
    from nki.compiler._trace_cache import get_trace_cache_dir

    digest = hashlib.sha256(trace_key.encode()).hexdigest()
    lock_path = os.path.join(CACHE_DIR, digest + ".lock")
    # The marker is per trace-cache dir, so a new trace cache starts without it.
    scope = hashlib.sha256(f"{trace_key}\0{get_trace_cache_dir()}".encode()).hexdigest()
    uncached_marker = os.path.join(CACHE_DIR, scope + ".not_trace_cached")
    if not os.path.exists(uncached_marker):
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(FileLock(lock_path, timeout=1800))
                locked = True
            except Timeout:
                locked = False
            if locked and _trace_cache_has(kernel, kwargs):
                return kernel.compile(**kwargs)[0]
            if locked and not os.path.exists(uncached_marker):
                # A failed trace also writes the marker, so the waiters do not retry it in turn.
                try:
                    config = _trace(kernel, kwargs)
                except Exception:
                    _write_marker(uncached_marker)
                    raise
                if not _trace_cache_has(kernel, kwargs):
                    _write_marker(uncached_marker)
                return config
    # The trace cache cannot hold this kernel, or the lock timed out: trace without the lock.
    return _trace(kernel, kwargs)


def get_config(kernel: CompileKernel, **kwargs: Any) -> FrameworkConfig:
    """Compile an NKI kernel and return its framework configuration.

    Args:
        kernel (CompileKernel): NKI kernel specialization to compile.
        **kwargs (Any): Kernel arguments and metadata forwarded to NKI.

    Returns:
        FrameworkConfig: Configuration returned by ``kernel.compile``.

    Note:
        This serves the HOP and flex-attention lowering paths. It checks an
        in-memory cache first. With NKI's trace cache on, ranks that compile
        the same kernel take a cross-rank file lock keyed by NKI's trace-free
        key before the trace, so one rank traces and the others load the
        result from the trace cache. A call whose trace is already in that
        cache loads it without the lock. If that cache cannot hold the kernel, a
        marker file sends the other ranks to trace it in parallel. Otherwise,
        and for kernels without a trace-free key, the lock is keyed by
        ``kernel.get_cache_key``, which traces before the lock. A process
        warning describes stale trace-cache risks when ``NKI_ENABLE_TRACE_CACHE=1``.
    """
    _warn_trace_cache_once()

    dc_cache = _get_config_cache(kernel)
    trace_key = _trace_key(kernel, kwargs) if _trace_cache_enabled() else None
    if trace_key is not None:
        if dc_cache is not None and trace_key in dc_cache:
            return dc_cache[trace_key]
        config = _compile_one_rank_at_a_time(kernel, kwargs, trace_key)
        if dc_cache is not None:
            dc_cache[trace_key] = config
        return config

    cache_key = kernel.get_cache_key(**kwargs)

    if dc_cache is not None and cache_key is not None and cache_key in dc_cache:
        return dc_cache[cache_key]

    # kernel.get_cache_key() has already traced here, so this lock only serializes
    # the second compile() call, which NKI's in-process cache answers.
    if cache_key is not None:
        lock_path = os.path.join(
            CACHE_DIR, hashlib.sha256(cache_key.encode()).hexdigest() + ".lock"
        )
        with FileLock(lock_path, timeout=1800):
            config, _ = kernel.compile(**kwargs)
    else:
        config, _ = kernel.compile(**kwargs)

    if dc_cache is not None and cache_key is not None:
        dc_cache[cache_key] = config
    return config
