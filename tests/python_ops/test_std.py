"""Tests for aten::std and aten::std_mean on Neuron."""

import pytest
import torch

from tests.utils.neuron_test_utils import (
    assert_frobenius_ratio,
    assert_op_runs_on_neuron,
    track_neuron_ops,
)


class TestStd:
    @pytest.mark.parametrize("shape", [(256, 4096), (64, 512), (4, 8, 16)])
    @pytest.mark.parametrize("correction", [0, 1])
    @pytest.mark.parametrize("dim", [None, -1])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_std(self, shape, correction, dim, keepdim):
        """Test std with various shapes, corrections, dims, and keepdim."""
        x_cpu = torch.randn(shape)
        x_neuron = x_cpu.to("neuron")
        kwargs = {"correction": correction, "keepdim": keepdim}
        if dim is not None:
            kwargs["dim"] = dim
        with track_neuron_ops():
            result = torch.std(x_neuron, **kwargs)
            assert_op_runs_on_neuron("aten::std.correction")
        expected = torch.std(x_cpu, **kwargs)
        torch.testing.assert_close(result.cpu(), expected)

    def test_std_0d_tensor_with_dim(self):
        """Test std on 0-d tensor with explicit dim."""
        x_cpu = torch.tensor(3.14)
        x_neuron = x_cpu.to("neuron")
        with track_neuron_ops():
            result = torch.std(x_neuron, dim=0, correction=0)
            assert_op_runs_on_neuron("aten::std.correction")
        expected = torch.std(x_cpu, dim=0, correction=0)
        torch.testing.assert_close(result.cpu(), expected)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_std_dtypes(self, dtype):
        """Test std with different dtypes."""
        x_cpu = torch.randn(64, 256, dtype=dtype)
        x_neuron = x_cpu.to("neuron")
        with track_neuron_ops():
            result = torch.std(x_neuron, dim=1)
            assert_op_runs_on_neuron("aten::std.correction")
        expected = torch.std(x_cpu, dim=1)
        assert result.dtype == dtype
        torch.testing.assert_close(result.cpu(), expected)


class TestStdMean:
    @pytest.mark.parametrize("shape", [(256, 4096), (64, 512), (4, 8, 16)])
    @pytest.mark.parametrize("correction", [0, 1])
    @pytest.mark.parametrize("dim", [None, -1])
    @pytest.mark.parametrize("keepdim", [True, False])
    def test_std_mean(self, shape, correction, dim, keepdim):
        """Test std_mean with various shapes, corrections, dims, and keepdim."""
        x_cpu = torch.randn(shape)
        x_neuron = x_cpu.to("neuron")
        kwargs = {"correction": correction, "keepdim": keepdim}
        if dim is not None:
            kwargs["dim"] = dim
        with track_neuron_ops():
            std_n, mean_n = torch.std_mean(x_neuron, **kwargs)
            assert_op_runs_on_neuron("aten::std_mean.correction")
        std_c, mean_c = torch.std_mean(x_cpu, **kwargs)
        torch.testing.assert_close(std_n.cpu(), std_c)
        torch.testing.assert_close(mean_n.cpu(), mean_c)

    def test_std_mean_0d_tensor_with_dim(self):
        """Test std_mean on 0-d tensor with explicit dim."""
        x_cpu = torch.tensor(3.14)
        x_neuron = x_cpu.to("neuron")
        with track_neuron_ops():
            std_n, mean_n = torch.std_mean(x_neuron, dim=0, correction=0)
            assert_op_runs_on_neuron("aten::std_mean.correction")
        std_c, mean_c = torch.std_mean(x_cpu, dim=0, correction=0)
        torch.testing.assert_close(std_n.cpu(), std_c)
        torch.testing.assert_close(mean_n.cpu(), mean_c)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_std_mean_dtypes(self, dtype):
        """Test std_mean with different dtypes."""
        x_cpu = torch.randn(64, 256, dtype=dtype)
        x_neuron = x_cpu.to("neuron")
        with track_neuron_ops():
            std_n, mean_n = torch.std_mean(x_neuron, dim=1)
            assert_op_runs_on_neuron("aten::std_mean.correction")
        std_c, mean_c = torch.std_mean(x_cpu, dim=1)
        assert std_n.dtype == dtype
        torch.testing.assert_close(std_n.cpu(), std_c)
        torch.testing.assert_close(mean_n.cpu(), mean_c)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "op_name,max_ratio",
    [("var", 1.3), ("std", 1.03), ("var_mean", 1.3), ("std_mean", 1.03)],
)
def test_variance_family_low_precision_accumulates_in_fp32(compiled, dtype, op_name, max_ratio):
    """Long variance reductions stay near the same-dtype CPU error."""
    x = torch.randn(16, 8192, generator=torch.Generator().manual_seed(20261016)).to(dtype)

    def fn(t):
        op = getattr(torch, op_name)
        return op(t, dim=1, correction=1)

    call = torch.compile(fn, backend="neuron") if compiled else fn
    actual_value = call(x.to("neuron"))
    cpu_value = fn(x)
    truth_value = fn(x.double())
    actuals = actual_value if isinstance(actual_value, tuple) else (actual_value,)
    cpus = cpu_value if isinstance(cpu_value, tuple) else (cpu_value,)
    truths = truth_value if isinstance(truth_value, tuple) else (truth_value,)

    for actual, cpu, truth in zip(actuals, cpus, truths, strict=True):
        assert actual.dtype == dtype
        assert_frobenius_ratio(actual, cpu, truth, max_ratio)
