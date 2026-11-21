"""
Tests for multi device with Neuron backend
"""

import contextlib
import os
import unittest

import pytest
import torch

import torch_neuronx  # This registers the neuron device
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    assert_raises,
    requires_nrt_streams_with_host_cc,
    track_neuron_ops,
)
from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import (
    _EXECUTOR_INPUT_TRANSFORMS,
    IOMutation,
    MutationKind,
    PassMutations,
    apply_input_mutations,
)


@pytest.mark.multi_device
class TestNeuronDevice(unittest.TestCase):
    """Test multi-device creation and operations"""

    def setup_method(self, method):
        os.environ["NEURON_RT_NUM_CORES"] = "8"

    def test_multiple_devices(self):
        """Test if multiple devices can be created"""
        device_count = torch_neuronx.device_count()
        assert device_count > 1
        for i in range(device_count):
            device = torch.device(f"neuron:{i}")
            self.assertEqual(device.type, "neuron")
            self.assertEqual(device.index, i)

    @pytest.mark.xfail(
        reason="Test fails after setting TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1, "
        "issue with add"
    )
    def test_multiple_device_execution(self):
        """Test execution done on multiple devices"""
        # need to separate the execution of different devices
        t0 = torch.tensor([2.0]).to("neuron:0")
        out0 = t0 + 2
        assert out0.device.index == 0
        assert torch.allclose(out0.cpu(), torch.tensor([4.0]))

        t1 = torch.tensor([2.0]).to("neuron:1")
        out1 = t1 + 2
        assert out1.device.index == 1
        assert torch.allclose(out1.cpu(), torch.tensor([4.0]))

    @assert_raises(
        RuntimeError,
        match="Device index 20 is out of range. Valid range is 0 to 7 for this process",
    )
    def test_accessing_device_out_of_range(self):
        """Test execution done on multiple devices"""
        _ = torch.tensor([2.0]).to("neuron:20")

    def test_resize_zero_preserves_device(self):
        """Test that resize_(0) preserves device across multiple devices."""
        device_count = torch_neuronx.device_count()
        if device_count < 2:
            pytest.skip("Need at least 2 neuron devices")

        for device_idx in range(min(device_count, 4)):  # Test up to 4 devices
            device = f"neuron:{device_idx}"

            # Create tensor on specific device
            x = torch.randn(5, 3, device=device)

            # Verify initial state
            assert x.device.index == device_idx
            assert x.storage().device.index == device_idx

            # Resize to zero (this triggers the bug)
            x._typed_storage()._resize_(0)

            # Device should be preserved
            assert x.device.index == device_idx
            assert (
                x.storage().device.index == device_idx
            ), f"Device {device_idx}: Storage device changed to {x.storage().device}"

    def test_complex_conj_copy_across_devices(self):
        """A peer complex copy_ keeps the D2H/H2D route: the on-device path would
        reach GetTargetDeviceId, which rejects a mismatched device index."""
        device_count = torch_neuronx.device_count()
        if device_count < 2:
            pytest.skip("Need at least 2 neuron devices")

        src_cpu = torch.randn(8, 4, dtype=torch.complex64)
        dst = torch.empty(8, 4, dtype=torch.complex64, device="neuron:1")
        dst.copy_(src_cpu.to("neuron:0").conj())
        torch.testing.assert_close(dst.cpu(), src_cpu.conj().resolve_conj())

    def test_narrow_int_cast_to_another_device(self):
        """A narrow-int cast to another device lands on that device."""
        if torch_neuronx.device_count() < 2:
            pytest.skip("Need at least 2 neuron devices")

        cases = [
            (torch.int16, torch.int8),
            (torch.int32, torch.int8),
            (torch.int8, torch.int16),
            (torch.int8, torch.float32),
        ]
        for src, dst in cases:
            x = torch.tensor([300, -300, 127, -128, 0], dtype=torch.int32).to(src)
            got = x.to("neuron:0").to("neuron:1", dst)
            assert got.device == torch.device("neuron:1"), (src, dst, got.device)
            assert torch.equal(got.cpu(), x.to(dst)), (src, dst)

    def test_shard_index_tensor_per_device(self):
        """Test that each device gets its own cached shard index tensor.

        Stream ids repeat across devices, so the cache key must include the device index.
        The shard index is injected as the executor injects it, with the cached transform.
        """
        device_count = torch_neuronx.device_count()
        if device_count < 2:
            pytest.skip("Need at least 2 neuron devices")

        mutation = IOMutation(
            kind=MutationKind.ADD,
            indices=[2],
            transform_key="shard_index",
            transform_params={"shard_index": 5},
            pass_name="P",
        )
        passes = [PassMutations(pass_name="P", input_mutations=[mutation])]
        tensors = [
            apply_input_mutations(["a", "b"], passes, f"neuron:{d}", _EXECUTOR_INPUT_TRANSFORMS)[2]
            for d in (0, 1)
        ]
        assert tensors[0] is not tensors[1]
        for d, tensor in enumerate(tensors):
            assert (
                apply_input_mutations(
                    ["a", "b"], passes, f"neuron:{d}", _EXECUTOR_INPUT_TRANSFORMS
                )[2]
                is tensor
            )
            assert tensor.device == torch.device("neuron", d) and tensor.item() == 5

    def test_ones_explicit_device_index(self):
        """Test that explicit device argument is respected, not overridden by current device."""
        device_count = torch_neuronx.device_count()
        if device_count < 2:
            pytest.skip("Need at least 2 neuron devices")

        with track_neuron_ops():
            x0 = torch.ones((2, 2), device="neuron:1")
            assert x0.device.index == 1, f"Expected device index 1, got {x0.device.index}"
            assert_op_runs_on_neuron("aten::ones")


def _require_devices(n):
    if torch_neuronx.device_count() < n:
        pytest.skip(f"Need at least {n} neuron devices")


def _case_name(x):
    if isinstance(x, torch.Tensor):
        return f"{str(x.dtype).removeprefix('torch.')}{list(x.shape)}"
    return getattr(x, "__name__", repr(x))


def _check_all(cases, check):
    """Run check on each case. Then fail once with the list of the failed cases."""
    failures = []
    for case in cases:
        try:
            check(*case)
        except Exception as e:
            failures.append(f"({', '.join(map(_case_name, case))}) {type(e).__name__}: {e}")
    assert not failures, f"{len(failures)} of {len(cases)} cases failed:\n" + "\n".join(failures)


def _same(t):
    return t


def _t(t):
    return t.t()


def _every_other_column(t):
    return t[:, ::2]


def _every_other_row(t):
    return t[::2]


def _odd_columns(t):
    return t[:, 1::2]


def _conj_every_other_column(t):
    return t[:, ::2].conj()


def _expand_rows(t):
    return t.expand(3, 4)


@pytest.fixture
def int64_cpu_bounce(monkeypatch):
    """Run the test with int64 in cpu_bounce mode, where the device copy has no int64 lowering."""
    from torch_neuronx import _C
    from torch_neuronx.int64_policy import init_cpp_policy, reset_int64_mode_cache
    from torch_neuronx.utils import global_version_hash

    def sync():
        reset_int64_mode_cache()
        global_version_hash.cache_clear()
        init_cpp_policy()

    monkeypatch.setenv("TORCH_NEURONX_INT64_MODE", "cpu_bounce")
    _C._set_int64_mode_for_testing("cpu_bounce")
    sync()
    yield
    monkeypatch.undo()
    _C._reset_int64_mode_from_env()
    sync()


@pytest.fixture
def strided_gather_calls(monkeypatch):
    from torch_neuronx.python_ops.nki_kernels import stride2_gather

    calls = []
    run_strided_gather = stride2_gather.run_strided_gather

    def counting_gather(*args, **kwargs):
        calls.append(args)
        return run_strided_gather(*args, **kwargs)

    monkeypatch.setattr(stride2_gather, "run_strided_gather", counting_gather)
    return calls


_TO_CASES = [
    (torch.randn(4, 4), _same, {}),
    (torch.randn(4, 4), _same, {"dtype": torch.bfloat16}),
    (torch.randn(4, 4), _same, {"dtype": torch.float64}),
    (torch.randn(4, 4), _same, {"non_blocking": True}),
    (torch.randn(4, 6), _t, {}),
    (torch.randn(4, 6), _t, {"dtype": torch.bfloat16}),
    (torch.randn(4, 6), _t, {"memory_format": torch.contiguous_format}),
    (torch.randn(4, 6), _every_other_column, {}),
    (torch.randn(2, 3, 4, 5), _same, {"memory_format": torch.channels_last}),
    (torch.arange(8), _same, {}),
    (torch.arange(8, dtype=torch.int32), _same, {}),
    (torch.arange(8, dtype=torch.int32), _same, {"dtype": torch.int8}),
    (torch.randn(4, 6), _t, {"dtype": torch.float64}),
    (torch.randn(4, 6), _every_other_column, {"dtype": torch.float64}),
    (torch.randn(4, 6), _every_other_column, {"dtype": torch.bfloat16}),
    (torch.randn(4, 6) * 20, _t, {"dtype": torch.int8}),
    (torch.randn(4, 6, dtype=torch.complex64), _same, {}),
    (torch.randn(4, 6, dtype=torch.complex64), _t, {"dtype": torch.complex128}),
    (torch.randn(4, 6), _same, {"dtype": torch.complex64}),
    (torch.randn(4, 6, dtype=torch.complex64), torch.conj, {}),
    (torch.randn(4), _expand_rows, {}),
    (torch.empty(0, 3), _same, {}),
    (torch.tensor(3.5), _same, {}),
]

_COPY_CASES = [
    ((4, 4), torch.float32, torch.randn(4, 4), _same),
    ((4, 4), torch.bfloat16, torch.randn(4, 4), _same),
    ((4, 4), torch.float32, torch.randn(4, 4), _t),
    ((4, 4), torch.float32, torch.randn(4), _same),
    ((4, 4), torch.float64, torch.randn(4, 4, dtype=torch.float64), _same),
    ((4, 4), torch.float64, torch.randn(4, 4), _t),
    ((4, 4), torch.float32, torch.randn(4, 8), _every_other_column),
    ((4, 4), torch.float64, torch.randn(4, 8, dtype=torch.float64), _every_other_column),
    ((4, 4), torch.complex64, torch.randn(4, 8, dtype=torch.complex64), _odd_columns),
    ((4, 4), torch.int8, torch.randn(4, 4) * 20, _same),
    ((4, 4), torch.complex64, torch.randn(4, 4, dtype=torch.complex64), _t),
    ((4, 4), torch.complex64, torch.randn(4, 4), _same),
    ((4, 4), torch.complex64, torch.randn(4, 4, dtype=torch.complex64), torch.conj),
    ((8,), torch.int8, torch.arange(8, dtype=torch.int8), _same),
]

_GAPPED_CASES = [
    (torch.float32, _every_other_column, torch.float64, "mlir"),
    (torch.int8, _every_other_column, torch.int8, "nki"),
    (torch.int8, _every_other_row, torch.int8, "host"),
    (torch.float64, _every_other_column, torch.float64, "host"),
    (torch.float64, _every_other_row, torch.float64, "host"),
    (torch.float64, _odd_columns, torch.float64, "host"),
    (torch.complex64, _every_other_column, torch.complex64, "host"),
    (torch.complex64, _every_other_row, torch.complex64, "host"),
    (torch.complex64, _every_other_column, torch.complex128, "host"),
    (torch.complex64, _conj_every_other_column, torch.complex64, "host"),
    (torch.float64, _same, torch.float64, "contiguous"),
]


@pytest.mark.multi_device
class TestCrossDeviceCopy:
    """A copy from one Neuron device to another lands on the target device."""

    @pytest.mark.parametrize("src_idx, dst_idx", [(0, 1), (1, 0), (0, 3), (0, 4)])
    def test_to_other_device(self, src_idx, dst_idx):
        _require_devices(max(src_idx, dst_idx) + 1)

        def check(base, view, kwargs):
            src = view(base.to(f"neuron:{src_idx}"))
            same_device = src.to(**kwargs)
            got = src.to(f"neuron:{dst_idx}", **kwargs)
            cpu_kwargs = {k: v for k, v in kwargs.items() if k != "non_blocking"}
            expected = view(base).to(copy=True, **cpu_kwargs).resolve_conj()
            assert got.device == torch.device(f"neuron:{dst_idx}")
            assert got.dtype == expected.dtype
            assert got.stride() == expected.stride()
            assert torch.equal(got.cpu(), same_device.cpu())
            torch.testing.assert_close(got.cpu(), expected)
            if src.numel():
                assert torch.equal(src.cpu(), view(base))

        _check_all(_TO_CASES, check)

    @pytest.mark.parametrize("dst_layout", ["contiguous", "transposed", "strided"])
    @pytest.mark.parametrize("dst_idx", [1, 4])
    def test_copy_into_other_device(self, dst_layout, dst_idx):
        _require_devices(dst_idx + 1)
        dev = torch.device(f"neuron:{dst_idx}")

        def check(dst_shape, dst_dtype, src_base, src_view, non_blocking):
            src = src_view(src_base.to("neuron:0"))
            if dst_layout == "transposed":
                dst = torch.zeros(dst_shape[::-1], dtype=dst_dtype, device=dev).t()
            elif dst_layout == "strided":
                rows, cols = dst_shape
                storage_cpu = torch.arange(rows * cols * 2).reshape(rows, cols * 2).to(dst_dtype)
                storage = storage_cpu.to(dev)
                dst = storage[:, 1::2]
            else:
                dst = torch.zeros(dst_shape, dtype=dst_dtype, device=dev)
            assert dst.is_contiguous() == (dst_layout == "contiguous")
            out = dst.copy_(src, non_blocking=non_blocking)
            assert out is dst
            assert dst.device == dev
            expected = src_view(src_base).to(dst_dtype).expand(dst_shape)
            torch.testing.assert_close(dst.cpu(), expected)
            assert torch.equal(src.cpu(), src_view(src_base))
            if dst_layout == "strided":
                assert torch.equal(storage.cpu()[:, ::2], storage_cpu[:, ::2])

        cases = [
            (*case, non_blocking)
            for case in _COPY_CASES
            if dst_layout == "contiguous" or len(case[0]) == 2
            for non_blocking in (False, True)
        ]
        _check_all(cases, check)

    def test_copy_complex_into_conj_dst_on_other_device(self):
        _require_devices(2)
        cpu = torch.randn(8, 4, dtype=torch.complex64)
        dst = torch.zeros(8, 4, dtype=torch.complex64, device="neuron:1").conj()
        dst.copy_(cpu.to("neuron:0"))
        torch.testing.assert_close(dst.resolve_conj().cpu(), cpu)

    def test_copy_into_neg_dst_on_other_device(self):
        _require_devices(2)
        base = torch.zeros(8, 4, dtype=torch.complex64, device="neuron:1")
        dst = base.conj().imag
        assert dst.is_neg()
        cpu = torch.randn(8, 4)
        dst.copy_(cpu.to("neuron:0"))
        torch.testing.assert_close(base.imag.cpu(), -cpu)

    @pytest.mark.parametrize("dst_idx", [1, 4])
    def test_out_of_range_float_to_int_matches_between_to_and_copy(self, dst_idx):
        _require_devices(dst_idx + 1)
        cpu = torch.tensor([300.5, -300.5, 1e10, -1e10, 3e9, -129.7, 255.9, 0.5])
        src = cpu.to("neuron:0")
        dev = torch.device(f"neuron:{dst_idx}")

        def check(dst_dtype):
            moved = src.to(dev, dst_dtype)
            copied = torch.empty(cpu.shape, dtype=dst_dtype, device=dev).copy_(src)
            assert moved.device == dev
            assert copied.device == dev
            assert torch.equal(moved.cpu(), copied.cpu())
            assert torch.equal(moved.cpu(), src.to(dst_dtype).cpu())

        _check_all([(torch.int8,), (torch.uint8,), (torch.int16,), (torch.int32,)], check)

    @pytest.mark.parametrize("op_name", ["aten::_to_copy", "aten::copy_"])
    def test_host_bounce_reported_under_its_own_name(self, op_name):
        _require_devices(2)
        src = torch.randn(4, 4, device="neuron:0")
        with track_neuron_ops():
            if op_name == "aten::_to_copy":
                out = src.to("neuron:1")
            else:
                out = torch.empty(4, 4, device="neuron:1").copy_(src)
            torch.neuron.synchronize()
            fallback_ops = torch_neuronx.get_fallback_ops()
            assert f"{op_name}[cross_device_host_bounce]" in fallback_ops
            assert op_name not in fallback_ops
            assert_op_runs_on_neuron(op_name)
        torch.testing.assert_close(out.cpu(), src.cpu())

    @pytest.mark.parametrize("op", ["to", "copy_"])
    @pytest.mark.parametrize("dst_idx", [1, 4])
    def test_gapped_source_route(self, strided_gather_calls, op, dst_idx):
        """Pack a gapped source with one device copy if possible. Else gather it on the host."""
        _require_devices(dst_idx + 1)

        def check(src_dtype, view, dst_dtype, route):
            self._check_gapped_source_route(
                strided_gather_calls, src_dtype, view, dst_dtype, route, op, dst_idx
            )

        _check_all(_GAPPED_CASES, check)

    @pytest.mark.parametrize("dst_idx", [1, 4])
    def test_gapped_int64_source_route(self, int64_cpu_bounce, strided_gather_calls, dst_idx):
        _require_devices(dst_idx + 1)

        def check(view, op):
            self._check_gapped_source_route(
                strided_gather_calls, torch.int64, view, torch.int64, "host", op, dst_idx
            )

        cases = [
            (view, op) for view in (_every_other_column, _every_other_row) for op in ("to", "copy_")
        ]
        _check_all(cases, check)

    @staticmethod
    def _check_gapped_source_route(gathers, src_dtype, view, dst_dtype, route, op, dst_idx):
        gathers.clear()
        if src_dtype == torch.int8:
            base = torch.randint(-128, 128, (64, 32), dtype=src_dtype)
        elif src_dtype == torch.int64:
            base = torch.randint(-(2**62), 2**62, (64, 32), dtype=src_dtype)
        else:
            base = torch.randn(64, 32, dtype=src_dtype)
        dev = torch.device(f"neuron:{dst_idx}")
        src = view(base.to("neuron:0"))
        expected = view(base).to(dst_dtype)
        dst = torch.empty(expected.shape, dtype=dst_dtype, device=dev)
        torch.neuron.synchronize()
        with track_neuron_ops():
            got = src.to(dev, dtype=dst_dtype) if op == "to" else dst.copy_(src)
            torch.neuron.synchronize()
            executed = set(torch_neuronx.get_executed_ops())
        assert got.device == dev
        assert torch.equal(got.cpu(), expected)
        assert "neuron::copy::strided_neuron_to_neuron" not in executed
        assert bool(gathers) == (route == "nki")
        # .to() resolves a conj bit with a device copy before the cross-device copy.
        if op == "to" and not src.is_conj():
            assert ("aten::copy_" in executed) == (route == "mlir")

    @pytest.mark.parametrize("idx", [0, 1])
    def test_same_device_paths_unchanged(self, idx):
        _require_devices(2)
        dev = torch.device(f"neuron:{idx}")
        cpu = torch.randn(4, 6)
        src = cpu.to(dev)
        assert src.to(dev) is src
        for got, ref in [
            (src.to(dev, torch.bfloat16), cpu.to(torch.bfloat16)),
            (
                src.t().to(dev, memory_format=torch.contiguous_format, copy=True),
                cpu.t().to(memory_format=torch.contiguous_format, copy=True),
            ),
            (src.t().to(dev, torch.bfloat16), cpu.t().to(torch.bfloat16)),
        ]:
            assert got.device == dev
            assert got.stride() == ref.stride()
            torch.testing.assert_close(got.cpu(), ref)
        dst = torch.empty(6, 4, device=dev)
        dst.copy_(src.t())
        assert dst.device == dev
        torch.testing.assert_close(dst.cpu(), cpu.t())


@contextlib.contextmanager
def _non_default_streams(*indices):
    """Make a new stream current on each device, ordered after its default stream."""
    from torch_neuronx.python_ops.torch_mlir.ops.copy import CopyMLIRImpl

    with contextlib.ExitStack() as stack:
        for idx in indices:
            dev = torch.device(f"neuron:{idx}")
            stream = torch.neuron.Stream(device=dev)
            stream.wait_stream(torch.neuron.current_stream(dev))
            stack.enter_context(torch.neuron.stream(stream))
            probe = torch.empty(2, device=dev)
            assert not CopyMLIRImpl().can_handle(probe, probe), f"HostCC is off on {dev}"
        yield


def _make_dst(layout, dtype, dev):
    if layout == "transposed":
        return torch.zeros(32, 32, dtype=dtype, device=dev).t()
    if layout == "strided":
        return torch.arange(32 * 64).reshape(32, 64).to(dtype).to(dev)[:, 1::2]
    return torch.zeros(32, 32, dtype=dtype, device=dev)


_HOSTCC_PAIRS = [(0, 1), (0, 4)]
_HOSTCC_ISOLATION = pytest.mark.needs_process_isolation(
    reason="requires_nrt_streams_with_host_cc sets the stream flags, which the C++ "
    "stream configuration keeps after first use."
)


@pytest.mark.multi_device
class TestCrossDeviceCopyHostCC:
    """A cross-device copy on HostCC non-default streams matches the default-stream copy."""

    @_HOSTCC_ISOLATION
    @pytest.mark.parametrize("src_idx, dst_idx", _HOSTCC_PAIRS)
    @requires_nrt_streams_with_host_cc
    def test_to_other_device(self, src_idx, dst_idx):
        _require_devices(dst_idx + 1)
        dst_dev = torch.device(f"neuron:{dst_idx}")
        cases = [
            (torch.randn(64, 32), _same, {}),
            (torch.randn(64, 32), _same, {"dtype": torch.bfloat16}),
            (torch.randn(64, 32), _same, {"dtype": torch.float64}),
            (torch.randn(64, 32), _t, {}),
            (torch.randn(64, 32), _every_other_column, {"dtype": torch.float64}),
            (torch.randn(64, 32), _same, {"non_blocking": True}),
            (torch.randn(64, 32), _t, {"dtype": torch.bfloat16, "non_blocking": True}),
        ]
        for base, view, kwargs in cases:
            src = view(base.to(f"neuron:{src_idx}"))
            ref = src.to(dst_dev, **kwargs)
            torch.neuron.synchronize(dst_idx)
            with track_neuron_ops(), _non_default_streams(src_idx, dst_idx):
                got = src.to(dst_dev, **kwargs)
                consumer = torch.empty(got.shape, dtype=got.dtype, device=dst_dev)
                consumer.copy_(got)
                src.copy_(torch.zeros(src.shape))
                torch.neuron.synchronize(src_idx)
                torch.neuron.synchronize(dst_idx)
                fallback_ops = torch_neuronx.get_fallback_ops()
            expected = view(base).to(dtype=kwargs.get("dtype", base.dtype))
            assert got.device == ref.device == dst_dev
            assert got.dtype == ref.dtype
            assert got.stride() == ref.stride() == expected.stride()
            assert torch.equal(got.cpu(), ref.cpu())
            torch.testing.assert_close(got.cpu(), expected)
            torch.testing.assert_close(consumer.cpu(), expected)
            assert "aten::_to_copy[cross_device_host_bounce]" in fallback_ops

    @_HOSTCC_ISOLATION
    @pytest.mark.parametrize("non_blocking", [False, True])
    @pytest.mark.parametrize("src_idx, dst_idx", _HOSTCC_PAIRS)
    @requires_nrt_streams_with_host_cc
    def test_copy_into_other_device(self, src_idx, dst_idx, non_blocking):
        _require_devices(dst_idx + 1)
        dst_dev = torch.device(f"neuron:{dst_idx}")
        cases = [
            (torch.float32, _same, "contiguous"),
            (torch.bfloat16, _same, "contiguous"),
            (torch.float64, _same, "contiguous"),
            (torch.float32, _t, "contiguous"),
            (torch.float32, _same, "transposed"),
            (torch.float32, _same, "strided"),
            (torch.float64, _t, "strided"),
        ]
        for dst_dtype, src_view, dst_layout in cases:
            base = torch.randn(32, 32)
            expected = src_view(base).to(dst_dtype)
            src = src_view(base.to(f"neuron:{src_idx}"))
            ref = _make_dst(dst_layout, dst_dtype, dst_dev).copy_(src)
            dst = _make_dst(dst_layout, dst_dtype, dst_dev)
            torch.neuron.synchronize(dst_idx)
            with track_neuron_ops(), _non_default_streams(src_idx, dst_idx):
                out = dst.copy_(src, non_blocking=non_blocking)
                consumer = torch.empty(dst.shape, dtype=dst_dtype, device=dst_dev)
                consumer.copy_(dst)
                src.copy_(torch.zeros(src.shape))
                torch.neuron.synchronize(src_idx)
                torch.neuron.synchronize(dst_idx)
                fallback_ops = torch_neuronx.get_fallback_ops()
            assert out is dst
            assert dst.device == dst_dev
            assert torch.equal(dst.cpu(), ref.cpu())
            if dst._base is not None:
                assert torch.equal(dst._base.cpu(), ref._base.cpu())
            torch.testing.assert_close(dst.cpu(), expected)
            torch.testing.assert_close(consumer.cpu(), expected)
            assert "aten::copy_[cross_device_host_bounce]" in fallback_ops
