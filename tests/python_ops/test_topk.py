import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_falls_back_on_cpu,
    assert_op_runs_on_neuron,
    assert_raises,
    track_neuron_ops,
)
from torch_neuronx.utils import use_mlir_aten_ops


class TestTopK:
    def test_topk_runs_on_neuron(self):
        """Test that topk runs on Neuron without CPU fallback"""
        with track_neuron_ops():
            input_tensor = torch.tensor(
                [[3.0, 1.0, 4.0, 2.0], [6.0, 5.0, 8.0, 7.0]], device="neuron"
            )
            values, indices = torch.topk(input_tensor, k=2)
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"
            assert_op_runs_on_neuron("aten::topk")

    @pytest.mark.parametrize(
        "input_shape,k",
        [
            ([4], 2),
            ([3, 4], 2),
            ([2, 3, 4], 3),
            ([2, 5], 3),
        ],
    )
    def test_topk_basic(self, input_shape, k):
        """Test topk with various input shapes and k values"""
        with track_neuron_ops():
            input_tensor = torch.randn(input_shape, device="neuron")

            values, indices = torch.topk(input_tensor, k=k)

            # Check output shapes
            expected_shape = list(input_shape)
            expected_shape[-1] = k
            assert values.shape == torch.Size(expected_shape)
            assert indices.shape == torch.Size(expected_shape)

            # Check device
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"

            # Should run on Neuron (default parameters: largest=True, dim=-1, supported dtypes)
            assert_op_runs_on_neuron("aten::topk")

    @pytest.mark.xfail(
        condition=not use_mlir_aten_ops(), reason="XLA implementation only supports last dimension"
    )
    @pytest.mark.parametrize(
        "input_shape,dim,k",
        [
            ([4, 6], 0, 2),  # 2D tensor, topk on first dimension
            ([3, 4, 5], 0, 2),  # 3D tensor, topk on first dimension
            ([3, 4, 5], 1, 3),  # 3D tensor, topk on middle dimension
            ([2, 3, 4, 5], 2, 2),  # 4D tensor, topk on third dimension
        ],
    )
    def test_topk_non_last_dimension_fallback(self, input_shape, dim, k):
        """Test that topk on non-last dimensions runs on Neuron"""
        with track_neuron_ops():
            input_tensor = torch.randn(input_shape, device="neuron", dtype=torch.float32)

            values, indices = torch.topk(input_tensor, k=k, dim=dim)

            # Check output shapes
            expected_shape = list(input_shape)
            expected_shape[dim] = k
            assert values.shape == torch.Size(expected_shape)
            assert indices.shape == torch.Size(expected_shape)

            # Check device
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"

            # Should run on Neuron
            assert_op_runs_on_neuron("aten::topk")

    @pytest.mark.xfail(
        condition=not use_mlir_aten_ops(), reason="XLA implementation only supports last dimension"
    )
    def test_topk_dim_correctness_validation(self):
        """Test that topk results are actually correct across different dimensions"""
        with track_neuron_ops():
            # Test with known values for easy verification
            input_tensor = torch.tensor(
                [[[9, 1, 5], [3, 7, 2]], [[4, 8, 6], [1, 3, 9]]],  # shape: (2, 2, 3)
                dtype=torch.float32,
                device="neuron",
            )

            k = 2

            # Test dim=1 (middle dimension)
            values, indices = torch.topk(input_tensor, k=k, dim=1)

            # Check output shapes
            expected_shape = list(input_tensor.shape)
            expected_shape[1] = k
            assert values.shape == torch.Size(expected_shape)
            assert indices.shape == torch.Size(expected_shape)

            # Check device
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"

            # Expected for dim=1: top 2 across middle dimension
            # For position [0,:,0]: [9,3] -> [9,3] at indices [0,1]
            # For position [0,:,1]: [1,7] -> [7,1] at indices [1,0]
            # For position [0,:,2]: [5,2] -> [5,2] at indices [0,1]
            expected_values_dim1 = torch.tensor(
                [[[9, 7, 5], [3, 1, 2]], [[4, 8, 9], [1, 3, 6]]],
                dtype=torch.float32,
                device="neuron",
            )
            expected_indices_dim1 = torch.tensor(
                [[[0, 1, 0], [1, 0, 1]], [[0, 0, 1], [1, 1, 0]]], dtype=torch.int64, device="neuron"
            )

            torch.testing.assert_close(values, expected_values_dim1)
            torch.testing.assert_close(indices, expected_indices_dim1)

            assert_op_runs_on_neuron("aten::topk")

    @pytest.mark.xfail(
        condition=not use_mlir_aten_ops(),
        reason="XLA implementation only supports largest=True",
    )
    def test_topk_largest_false_fallback(self):
        """Test that topk with largest=False runs on Neuron"""
        with track_neuron_ops():
            input_tensor = torch.tensor([[3.0, 1.0, 4.0, 2.0]], device="neuron")
            k = 2

            values, indices = torch.topk(input_tensor, k=k, largest=False)

            # Check output shapes
            assert values.shape == (1, k)
            assert indices.shape == (1, k)

            # Check device
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"

            # Expected: top 2 smallest values are 1.0 (index 1) and 2.0 (index 3)
            expected_values = torch.tensor([[1.0, 2.0]], device="neuron")
            expected_indices = torch.tensor([[1, 3]], dtype=torch.int64, device="neuron")

            torch.testing.assert_close(values, expected_values)
            torch.testing.assert_close(indices, expected_indices)

            # Should run on Neuron
            assert_op_runs_on_neuron("aten::topk")

    @assert_raises(RuntimeError, match="selected index k out of range|k not in range for dimension")
    def test_topk_k_too_large_fallback(self):
        """Test that topk with k > dimension size raises RuntimeError"""
        with track_neuron_ops():
            input_tensor = torch.tensor([[3.0, 1.0, 4.0]], device="neuron")  # last dim size = 3
            k = 5  # k > 3

            # Should raise RuntimeError when k > dimension size
            torch.topk(input_tensor, k=k)

            # Note: When the operation raises an exception, it may not be tracked in the
            # operation tracking system, so we don't assert on fallback behavior here

    @pytest.mark.xfail(reason="XLA implementation does not support float64")
    def test_topk_unsupported_dtype_fallback(self):
        """Test that topk with unsupported dtype runs on Neuron"""
        with track_neuron_ops():
            input_tensor = torch.tensor(
                [[3.0, 1.0, 4.0, 2.0]], dtype=torch.float64, device="neuron"
            )
            k = 2

            values, indices = torch.topk(input_tensor, k=k)

            # Check output shapes
            assert values.shape == (1, k)
            assert indices.shape == (1, k)

            # Check device
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"

            # Should run on Neuron
            assert_op_runs_on_neuron("aten::topk")

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ],
    )
    def test_topk_dtypes(self, dtype):
        """Test topk with different data types"""
        with track_neuron_ops():
            input_tensor = torch.tensor(
                [[3.0, 1.0, 4.0, 2.0], [6.0, 5.0, 8.0, 7.0]], dtype=dtype, device="neuron"
            )
            k = 2

            values, indices = torch.topk(input_tensor, k=k)

            # Check dtypes
            assert values.dtype == dtype
            assert indices.dtype == torch.int64  # indices should always be int64

            # Check shapes
            assert values.shape == (2, k)
            assert indices.shape == (2, k)

            # Should run on Neuron (all these dtypes are supported)
            assert_op_runs_on_neuron("aten::topk")

    def test_topk_known_values(self):
        """Test topk with known input values to verify correctness"""
        with track_neuron_ops():
            input_tensor = torch.tensor([[3.0, 1.0, 4.0, 2.0]], device="neuron")
            k = 2

            values, indices = torch.topk(input_tensor, k=k, largest=True, sorted=True)

            # Expected: top 2 largest values are 4.0 (index 2) and 3.0 (index 0)
            expected_values = torch.tensor([[4.0, 3.0]], device="neuron")
            expected_indices = torch.tensor([[2, 0]], dtype=torch.int64, device="neuron")

            torch.testing.assert_close(values, expected_values)
            torch.testing.assert_close(indices, expected_indices)

            # Should run on Neuron (default parameters: largest=True, dim=-1, supported dtypes)
            assert_op_runs_on_neuron("aten::topk")

    def test_topk_2d_input(self):
        """Test topk with 2D input tensor"""
        with track_neuron_ops():
            input_tensor = torch.tensor(
                [[5.0, 2.0, 8.0, 1.0, 6.0], [3.0, 9.0, 4.0, 7.0, 2.0]], device="neuron"
            )
            k = 3

            values, indices = torch.topk(input_tensor, k=k)

            # Check shapes
            assert values.shape == (2, k)
            assert indices.shape == (2, k)

            # Check device
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"

            # Should run on Neuron (default parameters: largest=True, dim=-1, supported dtypes)
            assert_op_runs_on_neuron("aten::topk")

    def test_topk_sorted_false_ground_truth(self):
        """Test topk with sorted=False parameter against CPU ground truth"""
        with track_neuron_ops():
            # Create input tensor
            input_cpu = torch.randn(10, 5)
            input_neuron = input_cpu.to("neuron")
            k = 3

            # Get CPU ground truth
            cpu_values, cpu_indices = torch.topk(input_cpu, k=k, dim=-1, sorted=False)

            # Test on Neuron device
            neuron_values, neuron_indices = torch.topk(input_neuron, k=k, dim=-1, sorted=False)

            # Since sorted=False, sort both results before comparing
            cpu_values_sorted, cpu_sort_idx = torch.sort(cpu_values, dim=-1, descending=True)
            cpu_indices_sorted = torch.gather(cpu_indices, -1, cpu_sort_idx)

            neuron_values_sorted, neuron_sort_idx = torch.sort(
                neuron_values.cpu(), dim=-1, descending=True
            )
            neuron_indices_sorted = torch.gather(neuron_indices.cpu(), -1, neuron_sort_idx)

            # Compare sorted results
            torch.testing.assert_close(
                neuron_values_sorted, cpu_values_sorted, rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(neuron_indices_sorted, cpu_indices_sorted)

            # Check device
            assert neuron_values.device.type == "neuron"
            assert neuron_indices.device.type == "neuron"

            # Should run on Neuron
            assert_op_runs_on_neuron("aten::topk")

    @pytest.mark.parametrize(
        "input_shape,k",
        [
            ([8], 4),
            ([4, 6], 3),
            ([2, 4, 8], 5),
        ],
    )
    def test_topk_edge_cases(self, input_shape, k):
        """Test topk with various edge cases"""
        with track_neuron_ops():
            input_tensor = torch.randn(input_shape, device="neuron")

            values, indices = torch.topk(input_tensor, k=k)

            # Check output shapes
            expected_shape = list(input_shape)
            expected_shape[-1] = k
            assert values.shape == torch.Size(expected_shape)
            assert indices.shape == torch.Size(expected_shape)

            # Should run on Neuron (default parameters: largest=True, dim=-1, supported dtypes)
            assert_op_runs_on_neuron("aten::topk")

    @pytest.mark.xfail(reason="Compilation failure")
    def test_topk_with_out_parameter(self):
        """Test topk with pre-allocated output tensors (tests the else branch in _execute_impl)"""
        with track_neuron_ops():
            input_tensor = torch.tensor([[3.0, 1.0, 4.0, 2.0, 5.0]], device="neuron")
            k = 3

            # Calculate expected output shape
            output_shape = list(input_tensor.shape)
            output_shape[-1] = k
            output_shape = torch.Size(output_shape)

            # Pre-allocate output tensors
            values_out = torch.empty(
                output_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            indices_out = torch.empty(output_shape, dtype=torch.int64, device=input_tensor.device)

            # Call topk with out parameter
            result = torch.topk(input_tensor, k=k, out=(values_out, indices_out))

            # Verify that the result is the same as the pre-allocated tensors
            assert result[0] is values_out
            assert result[1] is indices_out

            # Check shapes
            assert values_out.shape == output_shape
            assert indices_out.shape == output_shape

            # Check device
            assert values_out.device.type == "neuron"
            assert indices_out.device.type == "neuron"

            # Check dtypes
            assert values_out.dtype == input_tensor.dtype
            assert indices_out.dtype == torch.int64

            # Verify correctness - expected top 3 values: [5.0, 4.0, 3.0] at indices [4, 2, 0]
            expected_values = torch.tensor([[5.0, 4.0, 3.0]], device="neuron")
            expected_indices = torch.tensor([[4, 2, 0]], dtype=torch.int64, device="neuron")

            torch.testing.assert_close(values_out, expected_values)
            torch.testing.assert_close(indices_out, expected_indices)

            # Should run on Neuron
            assert_op_runs_on_neuron("aten::topk")

    def test_topk_scalar_tensor(self):
        """Test topk with 0-d scalar tensor input"""
        with track_neuron_ops():
            input_tensor = torch.tensor(5.0, device="neuron")
            values, indices = torch.topk(input_tensor, k=1)

            assert values.shape == torch.Size([])
            assert indices.shape == torch.Size([])
            assert values.device.type == "neuron"
            assert indices.device.type == "neuron"

            expected_values = torch.tensor(5.0, device="neuron")
            expected_indices = torch.tensor(0, dtype=torch.int64, device="neuron")
            torch.testing.assert_close(values, expected_values)
            torch.testing.assert_close(indices, expected_indices)

    @assert_raises(RuntimeError, match="k.*not in range|selected index k out of range")
    def test_topk_scalar_tensor_k_too_large(self):
        """Test topk with 0-d scalar tensor and k>1 raises error"""
        with track_neuron_ops():
            input_tensor = torch.tensor(5.0, device="neuron")
            torch.topk(input_tensor, k=2)

    @pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
    def test_topk_integer_dtypes(self, dtype):
        """Test topk with integer dtypes (cast to float32 internally)"""
        with track_neuron_ops():
            input_cpu = torch.tensor([[5, 1, 4, 2, 3]], dtype=dtype)
            input_neuron = input_cpu.to("neuron")
            k = 3

            cpu_values, cpu_indices = torch.topk(input_cpu, k=k)
            neuron_values, neuron_indices = torch.topk(input_neuron, k=k)

            assert neuron_values.dtype == dtype
            assert neuron_values.device.type == "neuron"
            torch.testing.assert_close(neuron_values.cpu(), cpu_values)
            torch.testing.assert_close(neuron_indices.cpu(), cpu_indices)

    def test_topk_bool_raises(self):
        """Test that topk with bool dtype raises RuntimeError like CPU"""
        with track_neuron_ops():
            input_tensor = torch.tensor([True, False, True], device="neuron")
            with pytest.raises(RuntimeError, match="topk does not support bool dtypes"):
                torch.topk(input_tensor, k=2)

    def test_topk_0d_tensor(self):
        """Test topk handles 0-d (scalar) tensor input correctly."""
        input_cpu = torch.tensor(5.0)
        input_neuron = input_cpu.to("neuron")

        cpu_values, cpu_indices = torch.topk(input_cpu, k=1)
        neuron_values, neuron_indices = torch.topk(input_neuron, k=1)

        torch.testing.assert_close(neuron_values.cpu(), cpu_values)
        torch.testing.assert_close(neuron_indices.cpu(), cpu_indices)

    def test_topk_values_out_variant(self):
        """Test topk.values out variant dispatches correctly."""
        input_cpu = torch.tensor([[3.0, 1.0, 4.0, 2.0, 5.0]])
        input_neuron = input_cpu.to("neuron")
        k = 3

        cpu_values, cpu_indices = torch.topk(input_cpu, k=k)
        values_out = torch.empty(1, k, device="neuron")
        indices_out = torch.empty(1, k, dtype=torch.int64, device="neuron")

        torch.ops.aten.topk.values(
            input_neuron, k, -1, True, True, values=values_out, indices=indices_out
        )

        torch.testing.assert_close(values_out.cpu(), cpu_values)
        torch.testing.assert_close(indices_out.cpu(), cpu_indices)


class TestTopKDeviceSort:
    """One long row with k >= 64, or past the compiler TopK bound, takes the device sort."""

    @pytest.fixture
    def calls(self, monkeypatch):
        from torch_neuronx.python_ops import device_sort

        out = []
        orig = device_sort._sort_pairs

        def wrapped(*args, **kwargs):
            out.append("_sort_pairs")
            return orig(*args, **kwargs)

        monkeypatch.setattr(device_sort, "_sort_pairs", wrapped)
        return out

    @pytest.mark.parametrize(
        "n, k, largest, device",
        [
            (65536, 2048, True, True),
            (65536, 2048, False, True),
            (65536, 4097, True, True),  # past the compiler TopK bound
            (16411, 8, True, True),  # prime n: the compiler TopK cannot split the row
            (65536, 63, True, False),  # below MIN_TOPK_K
            (65520, 0, True, False),
        ],
    )
    def test_long_row(self, calls, n, k, largest, device):
        x = torch.randn(n, generator=torch.Generator().manual_seed(n + k))
        with track_neuron_ops():
            vals, idx = torch.topk(x.to("neuron"), k, largest=largest)
            assert_op_runs_on_neuron("aten::topk")
        rv, ri = torch.sort(x, descending=largest, stable=True)
        assert torch.equal(vals.cpu(), rv[:k])
        if device:
            assert torch.equal(idx.cpu(), ri[:k])
        else:
            assert torch.equal(x[idx.cpu()], rv[:k])
        assert ("_sort_pairs" in calls) == device

    def test_kill_switch(self, calls, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_DEVICE_SORT", "0")
        x = torch.randn(65528, generator=torch.Generator().manual_seed(3))
        vals, idx = torch.topk(x.to("neuron"), 2048)
        assert torch.equal(vals.cpu(), torch.topk(x, 2048).values)
        assert calls == []


_INT32_SPECIAL = (2**24 + 1, 2**24 + 2, -(2**25) - 3)
_INT32_EDGES = (2**31 - 1, -(2**31))
_INT32_SHAPES = [
    ((1000,), -1),
    ((16384,), 0),
    ((4, 1000), -1),
    ((3, 16384), 1),
    ((1000, 3), 0),
    ((3, 500, 4), 1),
    ((2, 20000), -1),
]


class TestTopKInt32Exact:
    """int32 sort, argsort and topk stay bitwise exact for values past 2**24."""

    @pytest.fixture(autouse=True)
    def _reset_dynamo(self):
        torch._dynamo.reset()
        yield
        torch._dynamo.reset()

    @pytest.fixture
    def calls(self, monkeypatch):
        from torch_neuronx.python_ops import device_sort

        out = []
        orig = device_sort._sort_pairs

        def wrapped(*args, **kwargs):
            out.append("_sort_pairs")
            return orig(*args, **kwargs)

        monkeypatch.setattr(device_sort, "_sort_pairs", wrapped)
        return out

    @staticmethod
    def _keys(shape, kind, seed=0):
        """``near``: values that fp32 rounds together, with ties. ``full``: random int32."""
        g = torch.Generator().manual_seed(seed)
        if kind == "near":
            pool = torch.tensor(
                [s + d for s in _INT32_SPECIAL for d in (-1, 0, 1, 2)], dtype=torch.int32
            )
            return pool[torch.randint(0, pool.numel(), shape, generator=g)]
        x = torch.randint(-(2**31), 2**31, shape, generator=g, dtype=torch.int64).to(torch.int32)
        flat = x.view(-1)
        special = _INT32_SPECIAL * 2 + _INT32_EDGES
        flat[torch.randperm(flat.numel(), generator=g)[: len(special)]] = torch.tensor(
            special, dtype=torch.int32
        )
        return x

    @staticmethod
    def _compile(fn):
        return torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)

    @staticmethod
    def _check_topk(x, dim, k, largest, vals, idx):
        ref_vals, ref_idx = torch.sort(x, dim=dim, descending=largest, stable=True)
        assert torch.equal(vals.cpu(), torch.topk(x, k, dim, largest=largest).values)
        assert torch.equal(vals.cpu(), ref_vals.narrow(dim, 0, k))
        assert torch.equal(idx.cpu(), ref_idx.narrow(dim, 0, k))

    @pytest.mark.parametrize("kind", ["near", "full"])
    @pytest.mark.parametrize("largest", [True, False])
    @pytest.mark.parametrize("shape, dim", _INT32_SHAPES)
    def test_topk_eager(self, calls, shape, dim, largest, kind):
        x = self._keys(shape, kind, seed=len(shape) + shape[dim])
        # A distinct k per kind keeps each eager call a new kernel-cache entry, so the spy sees it.
        k = shape[dim] // 3 + (kind == "full")
        with track_neuron_ops():
            vals, idx = torch.topk(x.to("neuron"), k, dim, largest=largest)
            assert_op_runs_on_neuron("aten::topk")
        self._check_topk(x, dim, k, largest, vals, idx)
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("op", ["sort", "argsort", "topk"])
    @pytest.mark.parametrize("kind", ["near", "full"])
    @pytest.mark.parametrize("descending", [True, False])
    @pytest.mark.parametrize("shape, dim", _INT32_SHAPES)
    def test_compile(self, calls, shape, dim, descending, kind, op):
        x = self._keys(shape, kind, seed=len(shape) + shape[dim])
        k = max(1, shape[dim] // 3)
        fns = {
            "sort": lambda t: torch.sort(t, dim=dim, descending=descending, stable=True),
            "argsort": lambda t: torch.argsort(t, dim=dim, descending=descending, stable=True),
            "topk": lambda t: torch.topk(t, k, dim, largest=descending),
        }
        with track_neuron_ops():
            out = self._compile(fns[op])(x.to("neuron"))
            assert not {"aten::sort", "aten::topk"} & set(torch_neuronx.get_fallback_ops())
        ref_vals, ref_idx = torch.sort(x, dim=dim, descending=descending, stable=True)
        if op == "sort":
            assert torch.equal(out[0].cpu(), ref_vals)
            assert torch.equal(out[1].cpu(), ref_idx)
        elif op == "argsort":
            assert torch.equal(out.cpu(), ref_idx)
        else:
            self._check_topk(x, dim, k, descending, *out)
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("compile", [True, False])
    def test_non_contiguous(self, calls, compile):
        base = self._keys((1000, 4), "near", seed=9)
        x = base.t()
        fn = lambda t: torch.topk(t, 300, largest=False)  # noqa: E731
        vals, idx = (self._compile(fn) if compile else fn)(base.to("neuron").t())
        self._check_topk(x, -1, 300, False, vals, idx)
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("compile", [True, False])
    @pytest.mark.parametrize("n, k", [(200000, 10), (40000, 4097)])
    def test_long_row_topk(self, calls, n, k, compile):
        """A row past the split-path bound, or a k past the compiler TopK bound, stays exact."""
        x = self._keys((n,), "full", seed=n)
        fn = lambda t: torch.topk(t, k)  # noqa: E731
        vals, idx = (self._compile(fn) if compile else fn)(x.to("neuron"))
        self._check_topk(x, -1, k, True, vals, idx)
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize(
        "n, k, compile",
        [
            (1023, None, True),  # below MIN_SORT_NUMEL: a float sort takes the compiler TopK
            (1024, None, True),
            (16384, 63, True),  # below MIN_TOPK_K: a float topk takes the compiler TopK
            (16384, 64, True),
            (16383, 64, True),  # below MIN_NUMEL
            (16383, 63, False),
            (16384, 64, False),
        ],
    )
    def test_size_gates_do_not_apply(self, calls, n, k, compile):
        x = self._keys((n,), "near", seed=n)
        if k is None:
            out = self._compile(lambda t: torch.sort(t, stable=True))(x.to("neuron"))
            ref = torch.sort(x, stable=True)
            assert torch.equal(out[0].cpu(), ref[0]) and torch.equal(out[1].cpu(), ref[1])
        else:
            fn = lambda t: torch.topk(t, k)  # noqa: E731
            vals, idx = (self._compile(fn) if compile else fn)(x.to("neuron"))
            self._check_topk(x, -1, k, True, vals, idx)
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("rows, passes", [(256, 2), (257, 3)])
    def test_row_fold_gate(self, calls, rows, passes):
        """Up to 256 rows fold into the high-bits key. More rows take a third pass."""
        x = self._keys((rows, 8), "near", seed=rows)
        out = self._compile(lambda t: torch.sort(t, descending=True, stable=True))(x.to("neuron"))
        ref = torch.sort(x, descending=True, stable=True)
        assert torch.equal(out[0].cpu(), ref[0]) and torch.equal(out[1].cpu(), ref[1])
        assert calls.count("_sort_pairs") == passes

    def test_max_numel_gate(self, calls):
        """Rows of int32 are served up to ``max_numel()`` elements in total."""
        from torch_neuronx.python_ops import device_sort

        n = device_sort.max_numel() // 4
        x = self._keys((4, n), "full", seed=4)
        out = self._compile(lambda t: torch.argsort(t, stable=True))(x.to("neuron"))
        assert torch.equal(out.cpu(), torch.argsort(x, stable=True))
        assert calls.count("_sort_pairs") == 2
        assert not device_sort.supported(torch.empty(4, n + 1, dtype=torch.int32, device="meta"))

    @pytest.mark.parametrize("shape", [(), (1,), (4, 1)])
    def test_single_element(self, shape):
        x = torch.full(shape, 2**24 + 1, dtype=torch.int32)
        vals, idx = torch.topk(x.to("neuron"), 1)
        ref = torch.topk(x, 1)
        assert torch.equal(vals.cpu(), ref.values) and torch.equal(idx.cpu(), ref.indices)


class TestInt32ExactPaths:
    """Each int32 shape class is exact: on the device sort, or on CPU.

    An eager topk with no exact device path runs on CPU through the cpu_fallback_if predicate of
    aten::topk, also with ``TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1``.
    """

    @pytest.fixture(autouse=True)
    def _reset_dynamo(self):
        torch._dynamo.reset()
        yield
        torch._dynamo.reset()

    @pytest.fixture
    def calls(self, monkeypatch):
        from torch_neuronx.python_ops import device_sort

        out = []
        orig = device_sort._sort_pairs

        def wrapped(*args, **kwargs):
            out.append("_sort_pairs")
            return orig(*args, **kwargs)

        monkeypatch.setattr(device_sort, "_sort_pairs", wrapped)
        return out

    @staticmethod
    def _eager(fn, x, ref):
        """Run an eager topk that the device sort does not serve: it runs on CPU, exactly."""
        with track_neuron_ops():
            out = fn(x.to("neuron"))
            assert_op_falls_back_on_cpu("aten::topk")
        for got, want in zip(out, ref, strict=True):
            assert got.device.type == "neuron"
            assert torch.equal(got.cpu(), want)

    @classmethod
    def _assert_breaks(cls, fn, x, ref, eager_topk=False):
        from torch._dynamo.utils import counters

        with pytest.raises(torch._dynamo.exc.Unsupported, match="Neuron"):
            torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)(x.to("neuron"))
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(fn, backend="neuron", dynamic=False)
        if eager_topk:
            cls._eager(compiled, x, ref)
        else:
            for got, want in zip(compiled(x.to("neuron")), ref, strict=True):
                assert torch.equal(got.cpu(), want)
        assert sum(counters["graph_break"].values()) >= 1

    def test_cpu_fallback_predicate(self):
        from torch_neuronx.int64_policy import is_packed_int64_mode
        from torch_neuronx.python_ops import device_sort
        from torch_neuronx.python_ops.torch_mlir.ops.indexing import _topk_on_cpu

        size = device_sort.max_numel()

        def meta(shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device="meta")

        assert not _topk_on_cpu(meta((4, 1000), torch.float32), 10)
        assert not _topk_on_cpu(meta((4, 1000)), 10)
        assert not _topk_on_cpu(meta((size,)), 5)
        assert _topk_on_cpu(meta((size + 1,)), 5)
        assert _topk_on_cpu(meta((size + 1,)), size // 2 + 1)
        assert _topk_on_cpu(meta((2, size + 1)), 5)
        assert not _topk_on_cpu(meta((4, 1000)), 0)
        assert not _topk_on_cpu(meta((4, 1)), 1)
        assert _topk_on_cpu(meta((4, 1000), torch.int64), 10) != is_packed_int64_mode()

    @pytest.mark.parametrize("descending", [False, True])
    def test_device_sort_rows_direct(self, calls, descending):
        from torch_neuronx.python_ops import device_sort
        from torch_neuronx.python_ops.shared.context import ExecutionContext
        from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

        x = TestTopKInt32Exact._keys((5, 3000), "full", seed=21)
        kernel = TorchMlirKernel(
            lambda t: device_sort.sort(t, 1, descending), op_name=f"test_rows_sort_{descending}"
        )
        x_dev = x.to("neuron")
        ctx = ExecutionContext(original_inputs=(x_dev,), original_kwargs={})
        vals, idx = kernel(x_dev, context=ctx)
        ref = torch.sort(x, dim=1, descending=descending, stable=True)
        assert torch.equal(vals.cpu(), ref.values) and torch.equal(idx.cpu(), ref.indices)
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("compile", [False, True])
    @pytest.mark.parametrize("rows, extra", [(4, 0), (4, 1), (1, 0), (1, 1)])
    def test_max_numel_topk_gate(self, calls, rows, extra, compile):
        """int32 topk of up to max_numel() elements runs on the device sort, past it on CPU."""
        from torch_neuronx.python_ops import device_sort

        n = device_sort.max_numel() // rows + extra
        shape = (rows, n) if rows > 1 else (n,)
        x = TestTopKInt32Exact._keys(shape, "near", seed=rows + extra)
        ref = torch.sort(x, stable=True)
        fn = lambda t: torch.topk(t, 5, largest=False)  # noqa: E731
        if extra:
            if compile:
                self._assert_breaks(fn, x, tuple(torch.topk(x, 5, largest=False)), eager_topk=True)
            else:
                self._eager(fn, x, tuple(torch.topk(x, 5, largest=False)))
            assert calls == []
            return
        run = torch.compile(fn, backend="neuron", fullgraph=True) if compile else fn
        with track_neuron_ops():
            vals, idx = run(x.to("neuron"))
            if not compile:
                assert_op_runs_on_neuron("aten::topk")
        assert torch.equal(vals.cpu(), ref.values[..., :5])
        assert torch.equal(idx.cpu(), ref.indices[..., :5])
        assert calls.count("_sort_pairs") == 2

    @pytest.mark.parametrize("rows, wide_k", [(1, True), (2, False)])
    def test_residue_topk(self, calls, rows, wide_k):
        """No exact device path (too many chunk candidates, or long rows): CPU or an error."""
        from torch_neuronx.python_ops import device_sort

        n = device_sort.max_numel() + 1
        k = device_sort.max_numel() // 2 + 1 if wide_k else 5
        shape = (n,) if rows == 1 else (rows, n)
        assert not device_sort.serves(torch.empty(shape, dtype=torch.int32, device="meta"), -1)
        x = TestTopKInt32Exact._keys(shape, "near", seed=4)
        ref = tuple(torch.topk(x, k))
        self._eager(lambda t: torch.topk(t, k), x, ref)
        self._assert_breaks(lambda t: torch.topk(t, k), x, ref, eager_topk=True)
        assert calls == []

    @pytest.mark.parametrize("shape", [((1 << 19) + 1,), (8, 1 << 17)])
    def test_unserved_sort_breaks(self, calls, shape):
        x = TestTopKInt32Exact._keys(shape, "near", seed=3)
        ref = torch.sort(x, stable=True)
        self._assert_breaks(lambda t: torch.sort(t, stable=True), x, tuple(ref))
        self._assert_breaks(lambda t: (torch.argsort(t, stable=True),), x, (ref.indices,))
        assert calls == []

    @pytest.mark.parametrize("op", ["median", "nanmedian", "kthvalue"])
    @pytest.mark.parametrize("shape, served", [((4, 1001), True), ((8, (1 << 17) + 1), False)])
    def test_selection(self, calls, op, shape, served):
        x = TestTopKInt32Exact._keys(shape, "near", seed=len(op))
        fns = {
            "median": lambda t: torch.median(t, dim=-1),
            "nanmedian": lambda t: torch.nanmedian(t, dim=-1),
            "kthvalue": lambda t: torch.kthvalue(t, 7, dim=-1),
        }
        ref = fns[op](x)
        if not served:
            with pytest.raises(torch._dynamo.exc.Unsupported, match="integer"):
                torch.compile(fns[op], backend="neuron", fullgraph=True, dynamic=False)(
                    x.to("neuron")
                )
            assert calls == []
            return
        out = torch.compile(fns[op], backend="neuron", fullgraph=True, dynamic=False)(
            x.to("neuron")
        )
        assert torch.equal(out.values.cpu(), ref.values)
        assert torch.equal(x.gather(-1, out.indices.cpu().unsqueeze(-1)).squeeze(-1), ref.values)
        assert "_sort_pairs" in calls

    def test_dynamic_median_breaks(self, calls):
        """A symbolic int32 length has no proven device path, so the median leaves the graph."""
        from torch._dynamo.utils import counters

        fn = lambda t: torch.median(t, -1)  # noqa: E731
        compiled = torch.compile(fn, backend="neuron", dynamic=True)
        counters.clear()
        for n in (1000, 1001):
            x = TestTopKInt32Exact._keys((4, n), "near", seed=n)
            out = compiled(x.to("neuron"))
            assert torch.equal(out[0].cpu(), fn(x)[0])
        assert sum(counters["graph_break"].values()) >= 1

    def test_median_flat_breaks(self, calls):
        x = TestTopKInt32Exact._keys((64, 16384), "near", seed=8)
        with pytest.raises(torch._dynamo.exc.Unsupported, match="integer"):
            torch.compile(torch.median, backend="neuron", fullgraph=True, dynamic=False)(
                x.to("neuron")
            )
        assert calls == []

    def test_kill_switch(self, calls, monkeypatch):
        monkeypatch.setenv("TORCH_NEURONX_DEVICE_SORT", "0")
        x = TestTopKInt32Exact._keys((4, 1000), "near", seed=6)
        ref = tuple(torch.topk(x, 10))
        self._eager(lambda t: torch.topk(t, 10), x, ref)
        self._assert_breaks(lambda t: torch.topk(t, 10), x, ref, eager_topk=True)
        assert calls == []


class TestInt64Paths:
    """Eager int64 topk runs on CPU, except in the packed mode. A graph sorts the low words."""

    @pytest.fixture(autouse=True)
    def _reset_dynamo(self):
        torch._dynamo.reset()
        yield
        torch._dynamo.reset()

    @pytest.fixture
    def calls(self, monkeypatch):
        from torch_neuronx.python_ops import device_sort

        out = []
        for name in ("_sort_pairs",):
            orig = getattr(device_sort, name)

            def wrapped(*args, _orig=orig, _name=name, **kwargs):
                out.append(_name)
                return _orig(*args, **kwargs)

            monkeypatch.setattr(device_sort, name, wrapped)
        return out

    @staticmethod
    def _keys(shape, seed, wide=True):
        g = torch.Generator().manual_seed(seed)
        hi = 2**40 if wide else 2**24
        x = torch.randint(-hi, hi, shape, generator=g, dtype=torch.int64)
        x.view(-1)[:3] = torch.tensor([2**24 + 1, 2**24 + 2, -(2**25) - 3])
        return x

    @pytest.mark.parametrize("shape, k", [((1000,), 10), ((4, 20000), 64)])
    def test_eager_topk(self, calls, shape, k):
        from torch_neuronx.int64_policy import is_packed_int64_mode

        packed = is_packed_int64_mode()
        x = self._keys(shape, k, wide=not packed)
        ref = torch.sort(x, descending=True, stable=True)
        with track_neuron_ops():
            vals, idx = torch.topk(x.to("neuron"), k)
            if packed:
                assert_op_runs_on_neuron("aten::topk")
            else:
                assert_op_falls_back_on_cpu("aten::topk")
        assert torch.equal(vals.cpu(), ref.values[..., :k])
        assert torch.equal(x.gather(-1, idx.cpu()), ref.values[..., :k])
        # The packed int64 mode keeps the low 32 bits, which take the exact int32 path.
        assert ("_sort_pairs" in calls) == packed

    @pytest.mark.parametrize("op", ["sort", "argsort", "topk", "median", "nanmedian", "kthvalue"])
    def test_compile_low_word(self, calls, op):
        """A graph keeps int64 sorts and sorts the low 32 bits, as it computes all int64."""
        from torch._dynamo.utils import counters

        x = self._keys((4, 1000), 3)
        low = x.to(torch.int32)
        fns = {
            "sort": lambda t: torch.sort(t, stable=True),
            "argsort": lambda t: (torch.argsort(t, stable=True),),
            "topk": lambda t: torch.topk(t, 10, largest=False),
            "median": lambda t: torch.median(t, -1),
            "nanmedian": lambda t: torch.nanmedian(t, -1),
            "kthvalue": lambda t: torch.kthvalue(t, 5, -1),
        }
        counters.clear()
        out = torch.compile(fns[op], backend="neuron", fullgraph=True, dynamic=False)(
            x.to("neuron")
        )
        assert sum(counters["graph_break"].values()) == 0
        ref = torch.sort(low, stable=True)
        want = {
            "sort": ref.values,
            "argsort": ref.indices,
            "topk": ref.values[:, :10],
            "median": ref.values[:, 499],
            "nanmedian": ref.values[:, 499],
            "kthvalue": ref.values[:, 4],
        }[op]
        assert torch.equal(out[0].cpu(), want.to(out[0].dtype))
        if op in ("sort", "topk"):
            assert torch.equal(out[1].cpu(), ref.indices[:, : out[1].shape[-1]])
        assert "_sort_pairs" in calls

    @pytest.mark.parametrize("t, e, k", [(1024, 64, 6), (16384, 128, 8)])
    def test_moe_routing_stays_on_device(self, calls, t, e, k):
        """The argsort of topk indices sorts on the device with no graph break."""
        from torch._dynamo.utils import counters

        g = torch.Generator().manual_seed(t + e)
        logits = torch.randn(t, e, generator=g) + torch.linspace(0, 2, e)

        def route(lg):
            return torch.argsort(torch.topk(lg, k, dim=-1)[1].view(-1), stable=True)

        counters.clear()
        out = torch.compile(route, backend="neuron", fullgraph=True, dynamic=False)(
            logits.to("neuron")
        )
        assert sum(counters["graph_break"].values()) == 0
        ids = torch.topk(logits.to("neuron"), k, dim=-1)[1].cpu().view(-1)
        assert torch.equal(out.cpu(), torch.argsort(ids, stable=True))
        assert calls.count("_sort_pairs") == 1


class TestDeviceSortGates:
    """Which inputs the device sort serves."""

    @pytest.mark.parametrize(
        "shape, dtype, dim, served",
        [
            ((1 << 17,), torch.float32, -1, True),
            ((1 << 17,), torch.int32, 0, True),
            (((1 << 17) + 1,), torch.int32, 0, False),
            ((40000,), torch.int64, 0, True),
            (((1 << 17) + 1,), torch.int64, 0, False),
            ((4, 1000), torch.int64, -1, True),
            ((1, 40000), torch.bfloat16, -1, True),
            ((2, 40000), torch.float32, -1, False),
            ((40000,), torch.float64, 0, False),
        ],
    )
    def test_supported(self, shape, dtype, dim, served):
        from torch_neuronx.python_ops import device_sort

        x = torch.empty(shape, dtype=dtype, device="meta")
        assert device_sort.supported(x, dim) == served

    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_serves_one_long_integer_row(self, dtype):
        """One int32 or int64 row past 2**17 sorts in radix passes, up to max_numel()."""
        from torch_neuronx.python_ops import device_sort

        size = device_sort.max_numel()
        for n, served in [((1 << 17) + 1, True), (size, True), (size + 1, False)]:
            assert device_sort.serves(torch.empty(n, dtype=dtype, device="meta"), 0) == served
        assert not device_sort.serves(torch.empty(2, size, dtype=dtype, device="meta"), -1)
        assert not device_sort.serves(torch.empty(1, dtype=dtype, device="meta"), 0)
