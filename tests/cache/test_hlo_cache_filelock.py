"""Tests for HLO generation file lock in TorchMlirKernel._get_or_compile_hlo.

Verifies that only one process traces/lowers HLO on a cache miss, while the others
wait on the lock and read the entry it stored. This holds even when an entry is
already on disk in a form the reader declines.
"""

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import filelock
import pytest
import torch

from torch_neuronx.python_ops.compilation import hlo_cache as _hlo_cache_mod
from torch_neuronx.python_ops.compilation.hlo_cache import put as _hlo_cache_put


@pytest.fixture(autouse=True)
def _enable_hlo_cache(tmp_path, monkeypatch):
    # Point the on-disk HLO cache at a fresh, per-test directory. The disk
    # cache (C++-backed, keyed on cache_key) persists across processes at the
    # default /tmp/hlo_cache, so without isolation a cache_key written by one
    # test — or one earlier run in a reused CI runner — turns a later run into
    # a disk hit, and _generate_hlo is never called (generate_count == 0). The
    # C++ backend re-reads TORCH_NEURONX_HLO_CACHE_DIR on every call, so setting
    # it here guarantees a cold cache; CACHE_DIR (captured at import for the
    # lock-file path) is repointed to match.
    cache_dir = str(tmp_path / "hlo_cache")
    os.makedirs(cache_dir, exist_ok=True)
    monkeypatch.setenv("TORCH_NEURONX_HLO_CACHE_DIR", cache_dir)
    monkeypatch.setattr(_hlo_cache_mod, "CACHE_DIR", cache_dir)
    monkeypatch.setattr("torch_neuronx.python_ops.torch_mlir.kernel.CACHE_DIR", cache_dir)

    original = _hlo_cache_mod._enabled
    _hlo_cache_mod._enabled = True
    yield
    _hlo_cache_mod._enabled = original


def _make_dummy_entry():
    """A CachedHLO matching _generate_hlo's return, also accepted by hlo_cache.put."""
    from torch_neuronx.neuron_dynamo_backend.utils.stablehlo_utils import FunctionIO, TensorSpec
    from torch_neuronx.python_ops.compilation.hlo_cache import CachedHLO

    return CachedHLO(
        hlo_bytes=b"module @test { func.func @main(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> }",
        io_spec=FunctionIO(
            inputs=(TensorSpec(shape=(4, 8), dtype=torch.float32),),
            outputs=(TensorSpec(shape=(4, 8), dtype=torch.float32),),
        ),
        kept_input_indices=[0],
        kept_output_indices=[0],
        downcasted_outputs=torch.empty(4, 8, dtype=torch.float32, device="meta"),
        original_outputs=torch.empty(4, 8, dtype=torch.float32, device="meta"),
        passthrough_mappings={},
    )


# _generate_hlo and hlo_cache.put now take the same type.
_make_generate_hlo_result = _make_dummy_entry


def _make_kernel():
    """Create a TorchMlirKernel with mocked internals."""
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    kernel = TorchMlirKernel(lambda x: x, "test_op")
    return kernel


POLL_S = 0.02
TIMEOUT_S = 0.3

# The holder releases the lock after 60 s. This puts a time limit on a waiter that does not poll.
_HOLD_LOCK_SCRIPT = """
import select
import sys

import filelock

lock = filelock.FileLock(sys.argv[1])
lock.acquire()
print("locked", flush=True)
select.select([sys.stdin], [], [], 60)
lock.release()
"""


@contextlib.contextmanager
def _lock_held_by_other_process(lock_path):
    """Hold the lock at ``lock_path`` in a child process, as the rank that does the lowering."""
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK_SCRIPT, lock_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline() == "locked\n", "The lock holder process did not start"
        yield proc
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)


def _lock_is_held(lock_path):
    """Return True if a different lock object holds ``lock_path``."""
    probe = filelock.FileLock(lock_path)
    try:
        probe.acquire(timeout=0)
    except filelock.Timeout:
        return True
    probe.release()
    return False


def _kernel_lock_path(cache_key):
    return os.path.join(
        _hlo_cache_mod.CACHE_DIR, hashlib.sha256(cache_key.encode()).hexdigest() + ".lock"
    )


class TestHloFileLockSingleGeneration:
    """Only one thread should call _generate_hlo on concurrent cache misses."""

    def test_only_one_thread_generates_hlo(self):
        kernel = _make_kernel()
        generate_count = 0
        generate_lock = threading.Lock()
        cache_key = "test_concurrent_key"
        generate_result = _make_generate_hlo_result()

        def slow_generate_hlo(*args, **kwargs):
            nonlocal generate_count
            with generate_lock:
                generate_count += 1
            time.sleep(0.2)
            return generate_result

        def run_get_or_compile():
            return kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)

        num_threads = 5
        results = [None] * num_threads
        errors = [None] * num_threads

        # Clear any existing cache for this key
        kernel.hlo_cache.clear()

        threads = []
        for i in range(num_threads):

            def target(idx=i):
                try:
                    results[idx] = run_get_or_compile()
                except Exception as e:
                    errors[idx] = e

            t = threading.Thread(target=target)
            threads.append(t)

        # Patch the shared kernel ONCE, around the whole thread lifecycle. Doing this
        # inside each thread's own `with` block races: one thread's patch.object __exit__
        # delattr's the method off the shared instance while another thread is still
        # calling it, giving a transient AttributeError. A single __enter__/__exit__ pair
        # on the shared instance — entered before any thread starts, exited only after all
        # have joined — removes that race while preserving the shared-kernel/shared-cache
        # intent this test checks.
        with (
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo", side_effect=slow_generate_hlo),
        ):
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)

        # No errors
        for i, err in enumerate(errors):
            assert err is None, f"Thread {i} raised: {err}"

        # Only one thread should have called _generate_hlo
        assert generate_count == 1

        # All threads should get a valid result (8-tuple from _get_or_compile_hlo)
        for i, r in enumerate(results):
            assert r is not None, f"Thread {i} got None result"
            assert len(r) == 8  # hlo_bytes, io_spec, kept_in, kept_out, down, orig, pt, cache_key

    def test_disk_cache_hit_skips_lock(self):
        """When disk cache has the entry, no lock or _generate_hlo should be used."""
        kernel = _make_kernel()
        cache_key = "test_disk_hit_key"
        entry = _make_dummy_entry()

        # Pre-populate disk cache
        _hlo_cache_put(cache_key, entry)

        # Clear in-memory cache
        kernel.hlo_cache.clear()

        with (
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo") as mock_generate,
            # kernel binds FileLock at import, so patch the name it actually calls.
            patch("torch_neuronx.python_ops.torch_mlir.kernel.FileLock") as mock_filelock,
        ):
            result = kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)

        mock_generate.assert_not_called()
        mock_filelock.assert_not_called()
        assert result is not None

    def test_in_memory_cache_hit_skips_everything(self):
        """When in-memory cache has the entry, nothing else is called."""
        kernel = _make_kernel()
        cache_key = "test_mem_hit_key"

        # Pre-populate in-memory cache with a CachedHLO, as _get_or_compile_hlo stores.
        kernel.hlo_cache[cache_key] = _make_generate_hlo_result()

        with (
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo") as mock_generate,
            patch("torch_neuronx.python_ops.compilation.hlo_cache.get") as mock_disk_get,
        ):
            result = kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)

        mock_generate.assert_not_called()
        mock_disk_get.assert_not_called()
        assert result is not None

    def test_read_is_repeated_under_the_lock(self):
        """A miss re-reads inside the lock before generating.

        The unlocked read can only be stale: another process may store the entry
        between it and the lock being acquired.
        """
        kernel = _make_kernel()
        cache_key = "test_reread_under_lock_key"
        generate_result = _make_generate_hlo_result()

        kernel.hlo_cache.clear()

        with (
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo", return_value=generate_result) as mock_generate,
            patch("torch_neuronx.python_ops.compilation.hlo_cache.get") as mock_get,
            patch("torch_neuronx.python_ops.compilation.hlo_cache.put"),
        ):
            mock_get.return_value = None

            kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)

        assert mock_get.call_count == 2
        assert mock_generate.call_count == 1

    def test_stored_entry_is_read_by_a_later_call(self):
        """What the generating call stores under the lock is readable, so a later
        call reads it instead of lowering again."""
        kernel = _make_kernel()
        cache_key = "test_second_reader_key"
        generate_result = _make_generate_hlo_result()

        kernel.hlo_cache.clear()

        with (
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo", return_value=generate_result) as mock_generate,
        ):
            kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)
            # Drop the in-memory entry so the second call has to consult the disk.
            kernel.hlo_cache.clear()
            kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)

        assert mock_generate.call_count == 1

    def test_unreadable_entry_still_generates_once(self):
        """An entry the reader will not accept costs one lowering, not one per caller.

        Such a blob used to send every caller down an unsynchronized fallback, so N
        processes lowered the same graph concurrently on every run.
        """
        kernel = _make_kernel()
        cache_key = "test_declined_entry_key"
        generate_result = _make_generate_hlo_result()
        generate_count = 0
        generate_lock = threading.Lock()

        _hlo_cache_put(cache_key, _make_dummy_entry())

        def slow_generate_hlo(*args, **kwargs):
            nonlocal generate_count
            with generate_lock:
                generate_count += 1
            time.sleep(0.2)
            return generate_result

        kernel.hlo_cache.clear()
        errors = [None] * 5
        threads = []

        with (
            patch.object(_hlo_cache_mod, "_SCHEMA_VERSION", 999),
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo", side_effect=slow_generate_hlo),
        ):
            for i in range(5):

                def target(idx=i):
                    try:
                        kernel.hlo_cache.clear()
                        kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)
                    except Exception as e:
                        errors[idx] = e

                t = threading.Thread(target=target)
                threads.append(t)
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)

        for i, err in enumerate(errors):
            assert err is None, f"Thread {i} raised: {err}"
        assert generate_count == 1


class TestAcquireOrGet:
    """The kernel waits for the per-key lock with acquire_or_get."""

    def test_free_lock_is_acquired(self, tmp_path):
        lock = filelock.FileLock(str(tmp_path / "key.lock"))
        try:
            assert _hlo_cache_mod.acquire_or_get(lock, "free_lock_key", POLL_S, TIMEOUT_S) is None
            assert lock.is_locked
            assert _lock_is_held(lock.lock_file)
        finally:
            lock.release()

    def test_entry_stored_by_lock_holder_is_returned_without_the_lock(self, tmp_path):
        """The waiter gets the entry a short time after the write. Another process has the lock."""
        lock_path = str(tmp_path / "key.lock")
        cache_key = "stored_while_held_key"
        poll_s = 0.05
        stored_at = []

        def store():
            time.sleep(0.3)
            _hlo_cache_put(cache_key, _make_dummy_entry())
            stored_at.append(time.monotonic())

        lock = filelock.FileLock(lock_path)
        with _lock_held_by_other_process(lock_path):
            writer = threading.Thread(target=store)
            writer.start()
            entry = _hlo_cache_mod.acquire_or_get(lock, cache_key, poll_s, 10)
            returned_at = time.monotonic()
            writer.join()
            assert _lock_is_held(lock_path)

        assert entry is not None
        assert entry.hlo_bytes == _make_dummy_entry().hlo_bytes
        assert not lock.is_locked
        assert returned_at - stored_at[0] < 20 * poll_s

    def test_lock_released_without_an_entry_is_acquired(self, tmp_path):
        """The holder releases the lock and stores nothing. The waiter then holds the lock."""
        lock_path = str(tmp_path / "key.lock")
        lock = filelock.FileLock(lock_path)
        with _lock_held_by_other_process(lock_path) as holder:
            threading.Timer(0.2, holder.stdin.close).start()
            try:
                assert _hlo_cache_mod.acquire_or_get(lock, "released_key", POLL_S, 10) is None
                assert lock.is_locked
            finally:
                lock.release()

    def test_times_out_when_the_entry_is_not_stored(self, tmp_path):
        lock_path = str(tmp_path / "key.lock")
        lock = filelock.FileLock(lock_path)
        with _lock_held_by_other_process(lock_path):
            start = time.monotonic()
            with pytest.raises(filelock.Timeout):
                _hlo_cache_mod.acquire_or_get(lock, "never_stored_key", POLL_S, TIMEOUT_S)
            elapsed = time.monotonic() - start

        assert not lock.is_locked
        assert TIMEOUT_S <= elapsed < TIMEOUT_S + 5

    @pytest.mark.parametrize("partial", ["payload_only", "hash_mismatch"])
    def test_partial_entry_is_not_returned(self, tmp_path, partial):
        """An entry that is not complete is a miss. put writes the manifest last."""
        cache_key = f"partial_{partial}_key"
        backend = _hlo_cache_mod._get_backend()
        backend._put_hlo_cache(
            _hlo_cache_mod._blob_key(cache_key, "hlo"), _make_dummy_entry().hlo_bytes
        )
        if partial == "hash_mismatch":
            manifest = {"hlo_sha256": hashlib.sha256(b"a different payload").hexdigest()}
            backend._put_hlo_cache(
                _hlo_cache_mod._blob_key(cache_key, "meta"), json.dumps(manifest).encode()
            )
        assert _hlo_cache_mod.get(cache_key) is None

        lock_path = str(tmp_path / "key.lock")
        lock = filelock.FileLock(lock_path)
        with (
            _lock_held_by_other_process(lock_path),
            patch.object(_hlo_cache_mod, "get", wraps=_hlo_cache_mod.get) as spy_get,
            pytest.raises(filelock.Timeout),
        ):
            _hlo_cache_mod.acquire_or_get(lock, cache_key, POLL_S, TIMEOUT_S)

        assert spy_get.call_count >= 2
        assert not lock.is_locked


class TestHloFileLockPolling:
    """Tests for the cache poll in _get_or_compile_hlo."""

    def test_read_is_repeated_under_the_lock(self):
        """The read under the lock finds an entry that another process wrote after the first read.

        Thus the kernel does not do the lowering again.
        """
        kernel = _make_kernel()
        cache_key = "test_poll_reread_under_lock_key"
        lock_path = _kernel_lock_path(cache_key)
        stored = _make_dummy_entry()
        held_at_read = []

        def get_entry(key, **kwargs):
            held_at_read.append(_lock_is_held(lock_path))
            return None if len(held_at_read) == 1 else stored

        kernel.hlo_cache.clear()

        with (
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo") as mock_generate,
            patch("torch_neuronx.python_ops.compilation.hlo_cache.get", side_effect=get_entry),
        ):
            result = kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)

        mock_generate.assert_not_called()
        assert held_at_read == [False, True]
        assert result[0] == stored.hlo_bytes
        assert not _lock_is_held(lock_path)

    def test_waiter_reads_the_entry_without_the_lock(self):
        kernel = _make_kernel()
        cache_key = "test_poll_waiter_key"
        lock_path = _kernel_lock_path(cache_key)
        writer = threading.Timer(0.3, _hlo_cache_put, args=(cache_key, _make_dummy_entry()))

        kernel.hlo_cache.clear()

        with (
            _lock_held_by_other_process(lock_path),
            patch.object(kernel, "_generate_unified_cache_key", return_value=cache_key),
            patch.object(kernel, "_generate_hlo") as mock_generate,
        ):
            writer.start()
            result = kernel._get_or_compile_hlo((torch.empty(4, 8, device="meta"),), {}, None)
            writer.join()
            assert _lock_is_held(lock_path)

        mock_generate.assert_not_called()
        assert result[0] == _make_dummy_entry().hlo_bytes
