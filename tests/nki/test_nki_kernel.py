"""Tests for nki kernel integration."""

import importlib.util
import sys
from unittest.mock import MagicMock

import nki
import nki.isa as nisa
import nki.language as nl
import pytest
import torch

from torch_neuronx.python_ops.compilation import hlo_cache as _hlo_cache_mod


@pytest.fixture(autouse=True)
def _disable_hlo_disk_cache():
    """Disable HLO persistent cache for inline NKI kernel tests.

    Inline @nki.jit kernels get kernel_idx assigned at runtime, which
    can differ across forked test workers sharing the same disk cache.
    """
    orig = _hlo_cache_mod._enabled
    _hlo_cache_mod._enabled = False
    yield
    _hlo_cache_mod._enabled = orig


class TestBasicExecution:
    """Test basic kernel execution functionality."""

    def test_simple_dma_copy(self):
        """Test a simple DMA copy kernel."""

        @nki.jit
        def dma_copy(x):
            x_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sbuf, src=x)

            out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=x_sbuf)
            return out

        x = torch.randn(1, 128, device="neuron")

        result = dma_copy(x)

        assert torch.allclose(result, x)

    def test_tensor_scale(self):
        """Test scaling a tensor by a constant."""

        @nki.jit
        def tensor_scale(x, scale):
            x_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sbuf, src=x)

            y_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=y_sbuf, data=x_sbuf, op0=nl.multiply, operand0=scale)

            out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=y_sbuf)
            return out

        x = torch.randn(1, 128, device="neuron")
        scale = 2.5

        result = tensor_scale(x, scale)

        expected = x * scale
        assert torch.allclose(result, expected)

    def test_element_wise_add(self):
        """Test element-wise addition of two tensors."""

        @nki.jit
        def tensor_add(x1, x2):
            x1_sbuf = nl.ndarray(x1.shape, dtype=x1.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x1_sbuf, src=x1)

            x2_sbuf = nl.ndarray(x2.shape, dtype=x2.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x2_sbuf, src=x2)

            y_sbuf = nl.ndarray(x1.shape, dtype=x1.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=y_sbuf, data1=x1_sbuf, data2=x2_sbuf, op=nl.add)

            out = nl.ndarray(x1.shape, dtype=x1.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=y_sbuf)
            return out

        x1 = torch.randn(1, 128, device="neuron")
        x2 = torch.randn(1, 128, device="neuron")

        result = tensor_add(x1, x2)

        expected = x1 + x2
        assert torch.allclose(result, expected)

    def test_different_shapes(self):
        """Test kernels with different tensor shapes."""

        @nki.jit
        def copy_2d(x):
            x_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sbuf, src=x)

            out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=x_sbuf)
            return out

        shapes = [(10, 10), (16, 32), (128, 64)]

        for shape in shapes:
            x = torch.randn(*shape, device="neuron")
            result = copy_2d(x)
            assert torch.allclose(result, x)

    def test_different_dtypes(self):
        """Test kernels with different data types."""

        @nki.jit
        def copy_kernel(x):
            x_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sbuf, src=x)

            out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=x_sbuf)
            return out

        dtypes = [torch.float32, torch.float16, torch.int32]

        for dtype in dtypes:
            if dtype in [torch.int32]:
                x = torch.randint(0, 100, (1, 64), device="neuron", dtype=dtype)
            else:
                x = torch.randn(1, 64, device="neuron", dtype=dtype)

            result = copy_kernel(x)
            assert torch.equal(result, x)


class TestGetConfigCache:
    """Test in-memory FrameworkConfig caching in get_config."""

    def _make_kernel(self):
        """Create a mock TorchNativeKernel with mocked compile() and get_cache_key()."""
        from nki.framework.torch_native import TorchNativeKernel

        kernel = MagicMock(spec=TorchNativeKernel)
        # Use a plain object for func so hasattr/_config_cache behaves like a real attribute.
        kernel.func = type("FakeFunc", (), {})()

        mock_config = MagicMock()
        mock_config.output_specs = [MagicMock(dtype="float32", shape=(1, 128))]
        mock_config.backend_config_b64 = b"dGVzdA=="
        mock_config.operand_output_aliases = {}
        kernel.compile = MagicMock(return_value=(mock_config, "key1"))
        kernel.get_cache_key = MagicMock(return_value="key1")
        kernel._get_compile_cache = MagicMock(return_value={})

        return kernel

    def test_cache_hit_skips_recompilation(self):
        """Second call with same key returns cached result without recompiling."""
        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()

        result1 = get_config(kernel, x=torch.randn(1, 128))
        result2 = get_config(kernel, x=torch.randn(1, 128))

        assert result1 is result2
        assert kernel.compile.call_count == 1

    def test_cache_miss_on_different_key(self):
        """Different cache key triggers a new compile despite existing cache entry."""
        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()

        # Populate cache for key1
        get_config(kernel, x=torch.randn(1, 128))
        kernel.compile.reset_mock()

        # Same key → cache hit, no compile
        get_config(kernel, x=torch.randn(1, 128))
        kernel.compile.assert_not_called()

        # Different key → cache miss, must compile
        kernel.get_cache_key.return_value = "key2"
        get_config(kernel, x=torch.randn(2, 128))
        kernel.compile.assert_called_once()

    def test_no_cache_when_compile_cache_disabled(self):
        """When _get_compile_cache returns None, every call compiles."""
        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel._get_compile_cache.return_value = None

        get_config(kernel, x=torch.randn(1, 128))
        get_config(kernel, x=torch.randn(1, 128))

        assert kernel.compile.call_count == 2

    def test_cache_stored_on_func(self):
        """Cache dict is stored as kernel.func._config_cache."""
        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()

        result = get_config(kernel, x=torch.randn(1, 128))

        assert hasattr(kernel.func, "_config_cache")
        assert kernel.func._config_cache["key1"] is result

    def test_none_cache_key_bypasses_cache(self):
        """When get_cache_key returns None, cache is bypassed and compile runs every time."""
        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel.get_cache_key.return_value = None

        get_config(kernel, x=torch.randn(1, 128))
        get_config(kernel, x=torch.randn(1, 128))

        assert kernel.compile.call_count == 2
        assert not hasattr(kernel.func, "_config_cache") or None not in kernel.func._config_cache

    def test_file_lock_acquired_around_compile(self):
        """Compilation for a given cache key is guarded by a cross-rank FileLock."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()

        with patch("torch_neuronx.nki_kernel.FileLock") as mock_lock:
            get_config(kernel, x=torch.randn(1, 128))

        # Lock file path is derived from the cache key; the lock must be
        # entered before compile() runs.
        mock_lock.assert_called_once()
        mock_lock.return_value.__enter__.assert_called_once()
        kernel.compile.assert_called_once()

    def test_no_file_lock_when_cache_key_is_none(self):
        """Unhashable args (cache_key=None) compile directly without a lock."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel.get_cache_key.return_value = None

        with patch("torch_neuronx.nki_kernel.FileLock") as mock_lock:
            get_config(kernel, x=torch.randn(1, 128))

        mock_lock.assert_not_called()
        kernel.compile.assert_called_once()

    def test_concurrent_compiles_serialize_on_lock(self, tmp_path):
        """Two ranks compiling the same key never run compile() concurrently.

        Uses a real (OS-level) FileLock over a shared cache dir and two
        threads. compile() records how many callers are inside it at once;
        the lock must keep that at 1. The in-memory cache is disabled
        (_get_compile_cache -> None) so both threads bypass the pre-lock
        shortcut and genuinely contend on the same lock file.
        """
        import threading
        import time
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel._get_compile_cache.return_value = None  # force both threads past the cache
        kernel.get_cache_key.return_value = "shared_key"  # same key -> same lock file

        inside = 0
        max_concurrent = 0
        state_lock = threading.Lock()
        mock_config = kernel.compile.return_value[0]

        def fake_compile(**_kwargs):
            nonlocal inside, max_concurrent
            with state_lock:
                inside += 1
                max_concurrent = max(max_concurrent, inside)
            time.sleep(0.2)  # widen the window so an unlocked overlap would be caught
            with state_lock:
                inside -= 1
            return mock_config, "shared_key"

        kernel.compile = MagicMock(side_effect=fake_compile)

        with patch("torch_neuronx.nki_kernel.CACHE_DIR", str(tmp_path)):
            threads = [
                threading.Thread(target=lambda: get_config(kernel, x=torch.randn(1, 128)))
                for _ in range(2)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert kernel.compile.call_count == 2  # both ranks reached compile
        assert max_concurrent == 1  # but never at the same time — the lock serialized them


class TestGetConfigTraceKeyLock:
    """With the trace cache on, get_config takes the cross-rank lock before the NKI trace."""

    def _make_kernel(self, trace_key="tkey1"):
        from nki.framework.torch_native import TorchNativeKernel

        kernel = MagicMock(spec=TorchNativeKernel)
        kernel.func = type("FakeFunc", (), {})()
        kernel.compile = MagicMock(return_value=(MagicMock(), "bir1"))
        kernel.get_cache_key = MagicMock(return_value="bir1")
        kernel._get_compile_cache = MagicMock(return_value={})
        kernel._convert_inputs = MagicMock(return_value={"x": ((1, 128), "torch.float32")})
        kernel._bind_args = MagicMock(return_value={})
        kernel._compile_opts = MagicMock(return_value=MagicMock())
        kernel._generate_trace_cache_key = MagicMock(return_value=trace_key)
        return kernel

    @pytest.fixture(autouse=True)
    def _trace_cache_on(self, tmp_path):
        from unittest.mock import patch

        with (
            patch("torch_neuronx.nki_kernel.CACHE_DIR", str(tmp_path)),
            patch("torch_neuronx.nki_kernel._trace_cache_enabled", return_value=True),
        ):
            yield

    def test_lock_before_trace_and_no_get_cache_key(self):
        """The trace runs once, inside the lock, and get_cache_key (a second trace) never runs."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        order = []

        def fake_compile(**_kw):
            order.append("compile")
            return MagicMock(), "bir1"

        kernel.compile.side_effect = fake_compile
        with (
            patch("torch_neuronx.nki_kernel._trace_cache_has", side_effect=[False, False, True]),
            patch("torch_neuronx.nki_kernel.FileLock") as mock_lock,
        ):
            mock_lock.return_value.__enter__.side_effect = lambda *a: order.append("lock")
            get_config(kernel, x=torch.randn(1, 128))
            get_config(kernel, x=torch.randn(1, 128))
        assert order == ["lock", "compile"]
        kernel.get_cache_key.assert_not_called()

    def test_waiters_serialize_on_trace_key(self):
        """Two ranks with the same trace key never trace at the same time."""
        import threading
        import time
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel("shared")
        kernel._get_compile_cache.return_value = None
        inside, peak = [0], [0]
        guard = threading.Lock()

        def fake_compile(**_kw):
            with guard:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            time.sleep(0.2)
            with guard:
                inside[0] -= 1
            return MagicMock(), "bir"

        cached = threading.Event()

        def compile_then_cache(**kw):
            out = fake_compile(**kw)
            cached.set()
            return out

        kernel.compile = MagicMock(side_effect=compile_then_cache)
        with patch(
            "torch_neuronx.nki_kernel._trace_cache_has", side_effect=lambda *_a: cached.is_set()
        ):
            threads = [
                threading.Thread(target=lambda: get_config(kernel, x=torch.randn(1, 128)))
                for _ in range(2)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert kernel.compile.call_count == 2
        assert peak[0] == 1

    def test_uncacheable_kernel_waiters_trace_in_parallel(self, tmp_path):
        """When the trace cache cannot hold the kernel, a rank that waited on the lock traces
        after releasing it, so later traces run in parallel instead of one at a time."""
        import threading
        import time
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel("uncacheable")
        kernel._get_compile_cache.return_value = None
        inside, peak = [0], [0]
        guard = threading.Lock()
        started = threading.Event()

        def fake_compile(**_kw):
            started.set()
            with guard:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            time.sleep(0.3)
            with guard:
                inside[0] -= 1
            return MagicMock(), "bir"

        kernel.compile = MagicMock(side_effect=fake_compile)
        with patch("torch_neuronx.nki_kernel._trace_cache_has", return_value=False):
            first = threading.Thread(target=lambda: get_config(kernel, x=torch.randn(1, 128)))
            first.start()
            started.wait()
            rest = [
                threading.Thread(target=lambda: get_config(kernel, x=torch.randn(1, 128)))
                for _ in range(3)
            ]
            for t in rest:
                t.start()
            for t in [first, *rest]:
                t.join()
        assert kernel.compile.call_count == 4
        assert peak[0] >= 2
        assert len(list(tmp_path.glob("*.not_trace_cached"))) == 1

    def test_failed_trace_waiters_trace_in_parallel(self, tmp_path):
        """When the locked trace raises, the waiters trace in parallel and do not retry it one at a
        time under the lock."""
        import threading
        import time
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel("fails")
        kernel._get_compile_cache.return_value = None
        inside, peak, errors = [0], [0], []
        guard = threading.Lock()
        started = threading.Event()

        def fake_compile(**_kw):
            started.set()
            with guard:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            time.sleep(0.3)
            with guard:
                inside[0] -= 1
            raise RuntimeError("allocation failed")

        def call():
            try:
                get_config(kernel, x=torch.randn(1, 128))
            except RuntimeError as e:
                errors.append(e)

        kernel.compile = MagicMock(side_effect=fake_compile)
        with patch("torch_neuronx.nki_kernel._trace_cache_has", return_value=False):
            first = threading.Thread(target=call)
            first.start()
            started.wait()
            rest = [threading.Thread(target=call) for _ in range(3)]
            for t in rest:
                t.start()
            for t in [first, *rest]:
                t.join()
        assert len(errors) == 4
        assert peak[0] >= 2
        assert len(list(tmp_path.glob("*.not_trace_cached"))) == 1

    def _marker(self, tmp_path, kernel, trace_dir):
        import hashlib

        from torch_neuronx import nki_kernel

        key = nki_kernel._trace_key(kernel, {})
        scope = hashlib.sha256(f"{key}\0{trace_dir}".encode()).hexdigest()
        return tmp_path / f"{scope}.not_trace_cached"

    def test_marker_skips_the_lock(self, tmp_path):
        """A marker for this trace cache sends the rank to trace without the lock."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel._get_compile_cache.return_value = None
        self._marker(tmp_path, kernel, "/trace/a").write_text("")
        with (
            patch("nki.compiler._trace_cache.get_trace_cache_dir", return_value="/trace/a"),
            patch("torch_neuronx.nki_kernel._trace_cache_has", return_value=False),
            patch("torch_neuronx.nki_kernel.FileLock") as mock_lock,
        ):
            get_config(kernel, x=torch.randn(1, 128))
        mock_lock.assert_not_called()
        kernel.compile.assert_called_once()

    def test_marker_of_another_trace_cache_is_ignored(self, tmp_path):
        """A marker written for another trace-cache dir does not skip the lock."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel._get_compile_cache.return_value = None
        self._marker(tmp_path, kernel, "/trace/old").write_text("")
        with (
            patch("nki.compiler._trace_cache.get_trace_cache_dir", return_value="/trace/new"),
            patch("torch_neuronx.nki_kernel._trace_cache_has", side_effect=[False, False, True]),
            patch("torch_neuronx.nki_kernel.FileLock") as mock_lock,
        ):
            get_config(kernel, x=torch.randn(1, 128))
        mock_lock.assert_called_once()
        assert not self._marker(tmp_path, kernel, "/trace/new").exists()

    def test_trace_cache_hit_takes_no_lock(self):
        """A call whose trace is already in the persistent trace cache loads it without the lock."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel._get_compile_cache.return_value = None
        with (
            patch("torch_neuronx.nki_kernel._trace_cache_has", return_value=True),
            patch("torch_neuronx.nki_kernel.FileLock") as mock_lock,
        ):
            get_config(kernel, x=torch.randn(1, 128))
        mock_lock.assert_not_called()
        kernel.compile.assert_called_once()

    def test_lock_timeout_traces_without_lock(self):
        """A lock that times out does not fail the compile."""
        from unittest.mock import patch

        from filelock import Timeout

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        with patch("torch_neuronx.nki_kernel.FileLock") as mock_lock:
            mock_lock.return_value.__enter__.side_effect = Timeout("lock")
            get_config(kernel, x=torch.randn(1, 128))
        kernel.compile.assert_called_once()

    def test_timeout_inside_the_trace_is_not_retried(self):
        """A Timeout raised by the trace itself propagates; it is not taken for a lock timeout."""
        from unittest.mock import patch

        from filelock import Timeout

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        kernel.compile.side_effect = Timeout("inner")
        with patch("torch_neuronx.nki_kernel.FileLock") as mock_lock, pytest.raises(Timeout):
            mock_lock.return_value.__exit__.return_value = False
            get_config(kernel, x=torch.randn(1, 128))
        kernel.compile.assert_called_once()

    def test_restart_events_only_before_a_trace(self, monkeypatch):
        """Only a call that traces re-arms sys.monitoring: not a trace-cache hit, not a waiter
        that finds the entry after the lock, and not an in-memory hit."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        restarts = MagicMock()
        monkeypatch.setattr(sys, "monitoring", MagicMock(restart_events=restarts), raising=False)
        kernel = self._make_kernel()
        with (
            patch("torch_neuronx.nki_kernel._trace_cache_has", side_effect=[False, False, True]),
            patch("torch_neuronx.nki_kernel.FileLock"),
        ):
            get_config(kernel, x=torch.randn(1, 128))
            get_config(kernel, x=torch.randn(1, 128))
        assert restarts.call_count == 1
        assert kernel.compile.call_count == 1

        waiter = self._make_kernel("tkey2")
        with (
            patch("torch_neuronx.nki_kernel._trace_cache_has", side_effect=[False, True]),
            patch("torch_neuronx.nki_kernel.FileLock"),
        ):
            get_config(waiter, x=torch.randn(1, 128))
        hit = self._make_kernel("tkey3")
        with patch("torch_neuronx.nki_kernel._trace_cache_has", return_value=True):
            get_config(hit, x=torch.randn(1, 128))
        assert restarts.call_count == 1
        waiter.compile.assert_called_once()
        hit.compile.assert_called_once()

    def test_trace_cache_off_uses_bir_key_path(self):
        """With the trace cache off, the lock stays keyed by get_cache_key."""
        from unittest.mock import patch

        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel()
        with patch("torch_neuronx.nki_kernel._trace_cache_enabled", return_value=False):
            get_config(kernel, x=torch.randn(1, 128))
        kernel.get_cache_key.assert_called_once()
        kernel._generate_trace_cache_key.assert_not_called()

    def test_no_trace_key_falls_back(self):
        """A kernel without a trace-free key (unhashable args) keeps the get_cache_key path."""
        from torch_neuronx.nki_kernel import get_config

        kernel = self._make_kernel(trace_key=None)
        get_config(kernel, x=torch.randn(1, 128))
        kernel.get_cache_key.assert_called_once()


class TestCacheKeyInvalidation:
    """Test that get_cache_key changes when kernel source is modified."""

    _KERNEL_SOURCE = """\
import nki
import nki.isa as nisa
import nki.language as nl

@nki.jit
def scale_kernel(x):
    x_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sbuf, src=x)
    y_sbuf = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=y_sbuf, data=x_sbuf, op0=nl.multiply, operand0={operand})
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y_sbuf)
    return out
"""

    def _load_kernel(self, tmp_path, operand):
        """Write kernel source to file, import it, return the @nki.jit kernel."""
        import importlib.util
        import pathlib

        source = self._KERNEL_SOURCE.format(operand=operand)
        module_file = tmp_path / "scale_kernel_mod.py"
        module_file.write_text(source)

        # CPython reuses a .pyc when the source size and the whole-second mtime match.
        # Both sources are the same length and get written inside the same second.
        pyc = pathlib.Path(importlib.util.cache_from_source(str(module_file)))
        pyc.unlink(missing_ok=True)

        spec = importlib.util.spec_from_file_location("scale_kernel_mod", str(module_file))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.scale_kernel

    def test_cache_key_changes_on_source_modification(self, tmp_path):
        """Editing a kernel source file and reloading produces a different cache key."""
        from nki.framework.torch_native import TorchNativeKernel

        inp = torch.randn(1, 128, device="neuron")

        # Write kernel with operand0=2.0, import, get cache key
        kernel_jit = self._load_kernel(tmp_path, "2.0")
        assert (
            2.0 in kernel_jit.func.__code__.co_consts
        ), "stale import: the module does not hold operand0=2.0"
        key_v1 = TorchNativeKernel(kernel_jit.func).get_cache_key(x=inp)

        # Overwrite same file with operand0=3.0, reimport, get cache key
        kernel_jit = self._load_kernel(tmp_path, "3.0")
        # A stale import keeps operand0=2.0, which would make the keys match and
        # blame the cache key below.
        assert (
            3.0 in kernel_jit.func.__code__.co_consts
        ), "stale import: the reloaded module still holds the old operand"
        key_v2 = TorchNativeKernel(kernel_jit.func).get_cache_key(x=inp)

        assert key_v1 != key_v2, (
            "get_cache_key must differ when kernel source is modified "
            f"(operand0=2.0 vs 3.0). Both produced: {key_v1}"
        )


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="needs sys.monitoring")
class TestTraceCacheDependencies:
    """Every NKI trace in a process records its dependency files, so the trace cache stores it."""

    _KERNEL_SOURCE = TestCacheKeyInvalidation._KERNEL_SOURCE.format(operand="2.0")

    def _load(self, tmp_path, name):
        path = tmp_path / f"{name}.py"
        path.write_text(self._KERNEL_SOURCE)
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, path

    def test_second_collection_sees_the_same_files(self, tmp_path):
        """After a re-arm, a second collector records a function the first one already saw."""
        from nki.compiler._trace_cache import ExecutedFileCollector

        from torch_neuronx.nki_kernel import _trace

        src = tmp_path / "dep_helper_mod.py"
        src.write_text("def helper():\n    return 1\n")
        spec = importlib.util.spec_from_file_location("dep_helper_mod", str(src))
        helper_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper_mod)

        def run():
            with ExecutedFileCollector() as collector:
                helper_mod.helper()
            return collector.files

        seen = []
        kernel = MagicMock()
        kernel.compile.side_effect = lambda **_kw: (seen.append(run()), "bir")
        assert str(src) in run()
        assert str(src) not in run()
        _trace(kernel, {})
        assert str(src) in seen[0]

    def test_two_kernel_traces_both_stored(self, tmp_path, monkeypatch):
        """Two shapes of one kernel in one process give two trace-cache entries."""
        from nki.framework.torch_native import TorchNativeKernel

        from torch_neuronx.nki_kernel import get_config

        trace_dir = tmp_path / "trace"
        monkeypatch.setenv("NKI_ENABLE_TRACE_CACHE", "1")
        monkeypatch.setenv("NKI_TRACE_CACHE_URL", str(trace_dir))
        monkeypatch.setenv("NKI_COMPILE_CACHE_URL", str(tmp_path / "compile"))
        mod, _ = self._load(tmp_path, "trace_deps_kernel_mod")
        kernel = TorchNativeKernel(mod.scale_kernel.func)[1]
        for rows in (1, 2):
            get_config(kernel, x=torch.empty(rows, 128, device="meta"))
        entries = list(trace_dir.rglob("entry.json"))
        assert len(entries) == 2, f"expected 2 stored trace-cache entries, found {len(entries)}"


class TestNkiHloCacheSourceInvalidation:
    """Test that NKI HLO cache key includes backend_config for invalidation."""

    def test_different_backend_config_produces_different_cache_key(self):
        """_generate_unified_cache_key must produce different keys when
        backend_config differs, even with same kernel_idx and qualname.

        backend_config changes when the kernel source changes, so including it
        in the cache key ensures stale HLO is not reused.
        """

        from nki.framework.torch_native import TorchNativeKernel

        from torch_neuronx.nki_hop import kernel_registry
        from torch_neuronx.python_ops.torch_mlir.nki_op_impl import NkiKernel

        mock_k = MagicMock(spec=TorchNativeKernel)
        mock_k.func = MagicMock()
        mock_k.func.__qualname__ = "scale_kernel"
        idx = kernel_registry.add_kernel(mock_k, ["x"])

        nki_kernel = NkiKernel(
            op_name="nki_test",
            torch_fn=lambda *a, **kw: None,
            static_argnums=(),
            static_argnames=("kernel_idx", "constant_args_key", "grid", "backend_config"),
        )

        dummy_input = torch.randn(1, 128, device="neuron")
        inputs = (dummy_input,)
        base_kwargs = {"kernel_idx": idx, "constant_args_key": 0, "grid": ()}

        key_v1 = nki_kernel._generate_unified_cache_key(
            inputs, {**base_kwargs, "backend_config": "compiled_bir_v1_multiply_by_1"}
        )
        key_v2 = nki_kernel._generate_unified_cache_key(
            inputs, {**base_kwargs, "backend_config": "compiled_bir_v2_multiply_by_2"}
        )

        assert key_v1 != key_v2, (
            f"HLO cache keys must differ when backend_config changes. " f"Both produced: {key_v1}"
        )
