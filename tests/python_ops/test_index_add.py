"""Test that index_add operation is properly registered with PyTorch dispatcher."""

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops
from torch_neuronx.utils import use_mlir_aten_ops


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestIndexAddRegistration:
    """Test index_add operation registration and functionality."""

    @pytest.mark.parametrize(
        "input_data,source_data,indices,dim",
        [
            ([5, 3], [2, 3], [0, 2], 0),
            ([3, 5], [3, 2], [1, 3], 1),
            ([4, 3, 2], [2, 3, 2], [0, 3], 0),
            ([3, 4], [3, 2], [0, 2], -1),  # negative dim
        ],
    )
    def test_index_add_runs_on_neuron(self, input_data, source_data, indices, dim):
        """Test that index_add runs on Neuron without CPU fallback"""
        input_cpu = torch.zeros(input_data)
        source_cpu = torch.ones(source_data)
        indices_cpu = torch.tensor(indices)
        expected = input_cpu.index_add(dim, indices_cpu, source_cpu)

        with track_neuron_ops():
            input_neuron = torch.zeros(input_data, device="neuron")
            source_neuron = torch.ones(source_data, device="neuron")
            indices_neuron = torch.tensor(indices, device="neuron")
            result = input_neuron.index_add(dim, indices_neuron, source_neuron)

            torch.testing.assert_close(result.cpu(), expected)
            assert_op_runs_on_neuron("aten::index_add")

    @pytest.mark.parametrize(
        "input_data,source_data,indices,dim",
        [
            ([5, 3], [2, 3], [0, 2], 0),
            ([3, 5], [3, 2], [1, 3], 1),
        ],
    )
    def test_index_add_inplace_runs_on_neuron(self, input_data, source_data, indices, dim):
        """Test that index_add_ runs on Neuron without CPU fallback"""
        input_cpu = torch.zeros(input_data)
        source_cpu = torch.ones(source_data)
        indices_cpu = torch.tensor(indices)
        input_cpu.index_add_(dim, indices_cpu, source_cpu)

        with track_neuron_ops():
            input_neuron = torch.zeros(input_data, device="neuron")
            source_neuron = torch.ones(source_data, device="neuron")
            indices_neuron = torch.tensor(indices, device="neuron")
            input_neuron.index_add_(dim, indices_neuron, source_neuron)

            torch.testing.assert_close(input_neuron.cpu(), input_cpu)
            assert_op_runs_on_neuron(
                "aten::index_add_" if use_mlir_aten_ops() else "aten::index_add.out"
            )

    def test_index_add_with_alpha(self):
        """Test index_add with alpha parameter"""
        input_cpu = torch.zeros(3, 4)
        source_cpu = torch.ones(2, 4)
        indices_cpu = torch.tensor([0, 2])
        dim = 0
        expected = input_cpu.index_add(dim, indices_cpu, source_cpu, alpha=2.0)

        with track_neuron_ops():
            input_neuron = torch.zeros(3, 4, device="neuron")
            source_neuron = torch.ones(2, 4, device="neuron")
            indices_neuron = torch.tensor([0, 2], device="neuron")
            result = input_neuron.index_add(dim, indices_neuron, source_neuron, alpha=2.0)

            torch.testing.assert_close(result.cpu(), expected)
            assert_op_runs_on_neuron("aten::index_add")

    def test_index_add_duplicate_indices(self):
        """Test index_add with duplicate indices (should accumulate)"""
        input_cpu = torch.zeros(3, 2)
        source_cpu = torch.ones(3, 2)
        indices_cpu = torch.tensor([0, 0, 1])  # Duplicate index 0
        dim = 0
        expected = input_cpu.index_add(dim, indices_cpu, source_cpu)

        with track_neuron_ops():
            input_neuron = torch.zeros(3, 2, device="neuron")
            source_neuron = torch.ones(3, 2, device="neuron")
            indices_neuron = torch.tensor([0, 0, 1], device="neuron")
            result = input_neuron.index_add(dim, indices_neuron, source_neuron)

            torch.testing.assert_close(result.cpu(), expected)
            assert_op_runs_on_neuron("aten::index_add")

    def test_index_add_0d_tensors(self):
        """Test index_add with 0-d input tensors"""
        indices = [0]
        dim = 0

        input_cpu = torch.tensor(2.0)  # 0D tensor with scalar value
        source_cpu = torch.tensor(3.0)  # 0D tensor with scalar value
        indices_cpu = torch.tensor(indices)
        expected = input_cpu.index_add(dim, indices_cpu, source_cpu)

        with track_neuron_ops():
            input_neuron = torch.tensor(2.0, device="neuron")
            source_neuron = torch.tensor(3.0, device="neuron")
            indices_neuron = torch.tensor(indices, device="neuron")
            result = input_neuron.index_add(dim, indices_neuron, source_neuron)

            torch.testing.assert_close(result.cpu(), expected)
            assert_op_runs_on_neuron("aten::index_add")

    @pytest.fixture
    def nki_calls(self, monkeypatch):
        """Record each call to the NKI scatter-add kernel for repeated indices."""
        import torch_neuronx.python_ops.nki_kernels.scatter_add as nki_scatter_add

        if not nki_scatter_add._has_nki_dedup_scatter_add:
            pytest.skip("nkilib has no scatter-add kernel for repeated indices")
        calls = []
        kernel = nki_scatter_add.scatter_add_dedup_

        def spy(*args):
            calls.append(1)
            return kernel(*args)

        monkeypatch.setattr(nki_scatter_add, "scatter_add_dedup_", spy)
        return calls

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize(
        "num_rows,width,indices",
        [
            (8, 128, [0, 0, 1, 1, 1, 5, 5, 5, 5, 2, 2, 3, 3, 3, 0, 1]),
            (7, 192, [i % 7 for i in range(300)]),
            (4, 256, [0] * 256),
        ],
        ids=["repeat_in_tile", "repeat_across_tiles", "one_destination"],
    )
    def test_index_add_repeated_rows_use_nki(self, nki_calls, dtype, num_rows, width, indices):
        """Repeated destination rows accumulate on the NKI path."""
        torch.manual_seed(0)
        index = torch.tensor(indices)
        source = torch.randn(len(indices), width).to(dtype)
        expected = torch.zeros(num_rows, width).index_add(0, index, source.float())

        result = (
            torch.zeros(num_rows, width, dtype=dtype)
            .to("neuron")
            .index_add(0, index.to("neuron"), source.to("neuron"))
        )

        assert nki_calls, "index_add did not use the NKI kernel"
        rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 1e-1)
        torch.testing.assert_close(result.cpu().float(), expected, rtol=rtol, atol=atol)

    # The index lengths differ so that each case traces the kernel again.
    @pytest.mark.parametrize("indices", [[0, 8], [-1, 0, 1]], ids=["above", "negative"])
    def test_index_add_out_of_range_index_raises(self, nki_calls, indices):
        """An index outside the destination rows raises on the NKI path."""
        x = torch.zeros(8, 128).to("neuron")
        source = torch.ones(len(indices), 128).to("neuron")
        with pytest.raises((IndexError, RuntimeError)):
            x.index_add(0, torch.tensor(indices).to("neuron"), source).cpu()
        assert nki_calls, "index_add did not use the NKI kernel"

    def test_index_add_few_source_rows_skip_nki(self, nki_calls):
        """Few source rows for the input rows use the StableHLO scatter."""
        x = torch.zeros(64, 128)
        index = torch.tensor([0, 0, 5, 63])
        source = torch.randn(4, 128)
        expected = x.index_add(0, index, source)

        result = x.to("neuron").index_add(0, index.to("neuron"), source.to("neuron"))

        assert not nki_calls, "index_add used the NKI kernel for few source rows"
        torch.testing.assert_close(result.cpu(), expected)
