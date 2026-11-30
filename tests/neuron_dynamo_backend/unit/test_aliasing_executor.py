"""
Unit tests for aliasing information propagation.

Tests verify that aliasing information (views, in-place mutations, etc.)
properly propagates through the Neuron compiler backend.
"""

import pytest
import torch
import torch.nn as nn

from torch_neuronx.neuron_dynamo_backend.exceptions import NEFFExecutionError
from torch_neuronx.neuron_dynamo_backend.executor import Executor
from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import (
    IOMutation,
    MutationKind,
    PassMutations,
)
from torch_neuronx.neuron_dynamo_backend.utils.stablehlo_utils import (
    FunctionIO,
    TensorSpec,
)
from torch_neuronx.neuron_dynamo_backend.wlo_contract import WLOContractError


def _mutation_alias_mutations(out_to_in):
    """PassMutations declaring each out_idx as a mutation alias of an input index."""
    return [
        PassMutations(
            pass_name="test",
            output_mutations=[
                IOMutation(
                    kind=MutationKind.ALIAS,
                    indices=list(out_to_in),
                    alias_input_indices=[out_to_in[o] for o in out_to_in],
                    is_mutation=True,
                    pass_name="test",
                )
            ],
        )
    ]


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seed for reproducibility before each test."""
    torch.manual_seed(0)


@pytest.fixture
def device():
    """Default device for tests."""
    return torch.neuron.current_device()


@pytest.fixture
def kv_cache_config():
    """Configuration for KV cache tests."""
    return {
        "batch_size": 1,
        "num_heads": 4,
        "max_seq_len": 128,
        "head_dim": 16,
    }


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def compile_and_run(model, *inputs, backend="neuron", fullgraph=False):
    """Compile model with specified backend and run with given inputs."""
    compiled = torch.compile(model, backend=backend, fullgraph=fullgraph)
    with torch.no_grad():
        return compiled(*inputs)


# ============================================================================
# TEST MODELS - All initialized on CPU, moved with .to(device)
# ============================================================================


class InplaceAddModel(nn.Module):
    """Model with in-place addition on input tensor."""

    def forward(self, x):
        x.add_(10)
        return x * 2


class SimpleKVCache(nn.Module):
    """Simple KV cache with scalar index assignment."""

    def __init__(self, size=10):
        super().__init__()
        self.register_buffer("cache", torch.zeros(size))

    def forward(self, index: int, value: float):
        self.cache[index] = value


class ScatterKVCache(nn.Module):
    """KV cache using scatter operation for position-based updates."""

    def __init__(self, hidden_size=64, max_seq_len=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer("cache", torch.zeros(1, 1, max_seq_len, hidden_size))

    def forward(self, pos, new_kv):
        idx = pos.unsqueeze(0).unsqueeze(0).unsqueeze(-1).expand(1, 1, 1, self.hidden_size)
        self.cache.scatter_(2, idx, new_kv.unsqueeze(2))


class DualScatterKVCache(nn.Module):
    """Dual KV cache with separate key and value caches using scatter."""

    def __init__(self, hidden_size=64, max_seq_len=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer("k_cache", torch.zeros(1, 1, max_seq_len, hidden_size))
        self.register_buffer("v_cache", torch.zeros(1, 1, max_seq_len, hidden_size))

    def forward(self, pos, new_k, new_v):
        idx = pos.unsqueeze(0).unsqueeze(0).unsqueeze(-1).expand(1, 1, 1, self.hidden_size)
        self.k_cache.scatter_(2, idx, new_k.unsqueeze(2))
        self.v_cache.scatter_(2, idx, new_v.unsqueeze(2))


class AttentionWithKVCacheSimple(nn.Module):
    """Simplified attention module with external KV cache updates via slice assignment."""

    def forward(self, x, k_cache, v_cache, cache_pos: int):
        k_cache[1, cache_pos] = 100
        v_cache[5, cache_pos + 5] = 200
        return x * x, k_cache, v_cache


class AttentionWithKVCache(nn.Module):
    """Simplified attention module with external KV cache updates via slice assignment."""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, k_cache, v_cache, cache_pos: int):
        k = self.k_proj(x)
        v = self.v_proj(x)
        k_cache[0, cache_pos : cache_pos + 1] = k
        v_cache[0, cache_pos : cache_pos + 1] = v
        return x * k_cache.sum() + cache_pos, k_cache, v_cache


class ResidualBlock(nn.Module):
    """Residual block with in-place addition."""

    def __init__(self, size):
        super().__init__()
        self.linear = nn.Linear(size, size)

    def forward(self, x):
        residual = x.clone()
        out = self.linear(x)
        out.add_(residual)
        return out


# ============================================================================
# TEST CLASS: In-Place Operations
# ============================================================================


class TestInPlaceOperations:
    """Tests for in-place tensor operations and their aliasing behavior."""

    def test_inplace_add(self, device):
        """Test in-place addition modifies input tensor and produces correct output."""
        model = InplaceAddModel()
        model.eval()
        model.to(device)

        x_cpu = torch.randn(10, 10)
        expected_x_modified = x_cpu + 10
        expected_output = expected_x_modified * 2

        x = x_cpu.clone().to(device)
        result = compile_and_run(model, x, fullgraph=True)

        assert result.shape == (10, 10)
        assert result.device.type == "neuron"
        torch.testing.assert_close(
            result.cpu(), expected_output, atol=1e-5, rtol=1e-5, msg="Output mismatch"
        )
        torch.testing.assert_close(
            x.cpu(), expected_x_modified, atol=1e-5, rtol=1e-5, msg="Input not modified in-place"
        )

    def test_inplace_add_with_two_inputs(self, device):
        """Test in-place addition with separate input tensors."""

        class Model(nn.Module):
            def forward(self, x, y):
                x.add_(y)
                return x

        model = Model()
        model.eval()
        model.to(device)

        x_cpu = torch.randn(10, 10)
        y_cpu = torch.randn(10, 10)
        expected_output = x_cpu + y_cpu
        expected_x_modified = expected_output.clone()

        x = x_cpu.clone().to(device)
        y = y_cpu.clone().to(device)

        result = compile_and_run(model, x, y, fullgraph=True)

        assert result.shape == (10, 10)
        assert result.device.type == "neuron"
        torch.testing.assert_close(
            result.cpu(), expected_output, atol=1e-5, rtol=1e-5, msg="Output mismatch"
        )
        torch.testing.assert_close(
            x.cpu(), expected_x_modified, atol=1e-5, rtol=1e-5, msg="x not modified in-place"
        )
        torch.testing.assert_close(
            y.cpu(), y_cpu, atol=1e-5, rtol=1e-5, msg="y was unexpectedly modified"
        )


# ============================================================================
# TEST CLASS: KV Cache Patterns
# ============================================================================


class TestKVCachePatterns:
    """Tests for KV cache update patterns common in transformer models."""

    def test_simple_index_assignment(self, device):
        """Test simple scalar index assignment to cache buffer."""
        model = SimpleKVCache(size=10)
        model.eval()
        model.to(device)

        index = 2
        value = 10.0

        _ = compile_and_run(model, index, value)

        cache_value = model.cache[index].cpu().item()
        assert (
            cache_value == value
        ), f"Cache not updated at index {index}: expected {value}, got {cache_value}"

    def test_scatter_single_position(self, device, kv_cache_config):
        """Test scatter operation for single position update in KV cache."""
        cfg = kv_cache_config
        hidden_size = cfg["num_heads"] * cfg["head_dim"]

        model = ScatterKVCache(hidden_size=hidden_size, max_seq_len=cfg["max_seq_len"])
        model.eval()
        model.to(device)

        new_kv_cpu = torch.randn(1, 1, hidden_size)
        pos = torch.tensor(5, device=device)
        new_kv = new_kv_cpu.clone().to(device)

        _ = compile_and_run(model, pos, new_kv)

        actual = model.cache[0, 0, 5, :].cpu()
        expected = new_kv_cpu[0, 0, :]
        torch.testing.assert_close(
            actual, expected, atol=1e-5, rtol=1e-5, msg="Cache not updated at position 5"
        )

    def test_dual_cache_scatter(self, device, kv_cache_config):
        """Test dual KV cache with simultaneous scatter operations."""
        cfg = kv_cache_config
        hidden_size = cfg["num_heads"] * cfg["head_dim"]

        model = DualScatterKVCache(hidden_size=hidden_size, max_seq_len=cfg["max_seq_len"])
        model.eval()
        model.to(device)

        new_k_cpu = torch.randn(1, 1, hidden_size)
        new_v_cpu = torch.randn(1, 1, hidden_size)

        pos = torch.tensor(10, device=device)
        new_k = new_k_cpu.clone().to(device)
        new_v = new_v_cpu.clone().to(device)

        _ = compile_and_run(model, pos, new_k, new_v, fullgraph=True)

        k_actual = model.k_cache[0, 0, 10, :].cpu()
        k_expected = new_k_cpu[0, 0, :]
        torch.testing.assert_close(
            k_actual, k_expected, atol=1e-5, rtol=1e-5, msg="k_cache not updated at position 10"
        )

        v_actual = model.v_cache[0, 0, 10, :].cpu()
        v_expected = new_v_cpu[0, 0, :]
        torch.testing.assert_close(
            v_actual, v_expected, atol=1e-5, rtol=1e-5, msg="v_cache not updated at position 10"
        )

        zeros = torch.zeros(hidden_size)
        torch.testing.assert_close(
            model.k_cache[0, 0, 0, :].cpu(),
            zeros,
            msg="k_cache position 0 was unexpectedly modified",
        )
        torch.testing.assert_close(
            model.k_cache[0, 0, 11, :].cpu(),
            zeros,
            msg="k_cache position 11 was unexpectedly modified",
        )
        torch.testing.assert_close(
            model.v_cache[0, 0, 0, :].cpu(),
            zeros,
            msg="v_cache position 0 was unexpectedly modified",
        )
        torch.testing.assert_close(
            model.v_cache[0, 0, 11, :].cpu(),
            zeros,
            msg="v_cache position 11 was unexpectedly modified",
        )

    @pytest.mark.parametrize("cache_pos", [0, 1, 63, 127])
    def test_attention_kv_cache_positions(self, device, kv_cache_config, cache_pos):
        """Test KV cache slice assignment at various sequence positions."""
        cfg = kv_cache_config
        hidden_size = cfg["num_heads"] * cfg["head_dim"]

        # Create model on CPU
        model = AttentionWithKVCache(hidden_size=hidden_size)
        model.eval()

        # Generate input and compute expected on CPU
        x_cpu = torch.randn(cfg["batch_size"], hidden_size)
        k_cache_cpu = torch.zeros(cfg["batch_size"], cfg["max_seq_len"], hidden_size)
        v_cache_cpu = torch.zeros(cfg["batch_size"], cfg["max_seq_len"], hidden_size)

        with torch.no_grad():
            expected_k = model.k_proj(x_cpu)
            expected_v = model.v_proj(x_cpu)

        # Move model to device
        model.to(device)

        # Move inputs to device
        x = x_cpu.clone().to(device)
        k_cache = k_cache_cpu.clone().to(device)
        v_cache = v_cache_cpu.clone().to(device)

        result, k_out, v_out = compile_and_run(model, x, k_cache, v_cache, cache_pos)

        assert result.shape == (cfg["batch_size"], hidden_size)
        assert k_out.shape == (cfg["batch_size"], cfg["max_seq_len"], hidden_size)
        assert v_out.shape == (cfg["batch_size"], cfg["max_seq_len"], hidden_size)

        torch.neuron.synchronize()

        torch.testing.assert_close(
            k_out[0, cache_pos].cpu(),
            expected_k[0],
            atol=1e-5,
            rtol=1e-5,
            msg=f"k_cache mismatch at position {cache_pos}",
        )
        torch.testing.assert_close(
            v_out[0, cache_pos].cpu(),
            expected_v[0],
            atol=1e-5,
            rtol=1e-5,
            msg=f"v_cache mismatch at position {cache_pos}",
        )


# ============================================================================
# TEST CLASS: Complex Patterns
# ============================================================================


class TestComplexPatterns:
    """Tests for complex aliasing patterns combining multiple operations."""

    def test_residual_connection_with_inplace(self, device):
        """Test residual connection with in-place addition."""
        size = 64

        # Create and compute expected on CPU
        model = ResidualBlock(size)
        model.eval()

        x_cpu = torch.randn(1, size)

        with torch.no_grad():
            expected = model.linear(x_cpu) + x_cpu

        # Move model to device
        model.to(device)

        x = x_cpu.clone().to(device)
        result = compile_and_run(model, x)

        assert result.shape == (1, size)
        assert result.device.type == "neuron"

        torch.testing.assert_close(
            result.cpu(),
            expected,
            atol=1e-5,
            rtol=1e-5,
            msg="Residual connection output mismatch",
        )
        torch.testing.assert_close(
            x.cpu(), x_cpu, atol=1e-5, rtol=1e-5, msg="Input tensor was unexpectedly modified"
        )

    def test_multiple_inplace_operations(self, device):
        """Test chained in-place operations."""

        class ChainedInplace(nn.Module):
            def forward(self, x):
                x.add_(1)
                x.mul_(2)
                x.sub_(3)
                return x

        model = ChainedInplace()
        model.eval()
        model.to(device)

        x_cpu = torch.randn(10, 10)
        expected = ((x_cpu + 1) * 2) - 3

        x = x_cpu.clone().to(device)

        result = compile_and_run(model, x)

        torch.testing.assert_close(
            result.cpu(), expected, atol=1e-5, rtol=1e-5, msg="Chained in-place output mismatch"
        )

    def test_inplace_on_view(self, device):
        """Test in-place operation on a tensor view."""

        class InplaceOnView(nn.Module):
            def forward(self, x):
                x[:, :5].add_(10)
                return x

        model = InplaceOnView()
        model.eval()
        model.to(device)

        x_cpu = torch.randn(4, 10)
        expected = x_cpu.clone()
        expected[:, :5] = expected[:, :5] + 10

        x = x_cpu.clone().to(device)

        result = compile_and_run(model, x)

        torch.testing.assert_close(
            result[:, :5].cpu(),
            expected[:, :5],
            atol=1e-5,
            rtol=1e-5,
            msg="Modified slice mismatch",
        )
        torch.testing.assert_close(
            result[:, 5:].cpu(),
            expected[:, 5:],
            atol=1e-5,
            rtol=1e-5,
            msg="Unmodified slice was changed",
        )

    def test_multiple_outputs_shared_input(self, device):
        """Test multiple outputs derived from same input with in-place ops."""

        class MultiOutput(nn.Module):
            def forward(self, x):
                a = x.clone()
                b = x.clone()
                a.add_(1)
                b.mul_(2)
                return a, b, x

        model = MultiOutput()
        model.eval()
        model.to(device)

        x_cpu = torch.randn(8, 8)
        expected_a = x_cpu + 1
        expected_b = x_cpu * 2

        x = x_cpu.clone().to(device)

        a, b, x_out = compile_and_run(model, x)

        torch.testing.assert_close(
            a.cpu(), expected_a, atol=1e-5, rtol=1e-5, msg="Output 'a' mismatch"
        )
        torch.testing.assert_close(
            b.cpu(), expected_b, atol=1e-5, rtol=1e-5, msg="Output 'b' mismatch"
        )
        torch.testing.assert_close(
            x_out.cpu(), x_cpu, atol=1e-5, rtol=1e-5, msg="Original 'x' was modified"
        )

    def test_inplace_with_broadcasting(self, device):
        """Test in-place operation with broadcasting."""

        class InplaceBroadcast(nn.Module):
            def forward(self, x, bias):
                x.add_(bias)
                return x

        model = InplaceBroadcast()
        model.eval()
        model.to(device)

        x_cpu = torch.randn(4, 16)
        bias_cpu = torch.randn(1, 16)
        expected = x_cpu + bias_cpu

        x = x_cpu.clone().to(device)
        bias = bias_cpu.clone().to(device)

        result = compile_and_run(model, x, bias)

        torch.testing.assert_close(
            result.cpu(), expected, atol=1e-5, rtol=1e-5, msg="Broadcast in-place mismatch"
        )
        torch.testing.assert_close(
            bias.cpu(), bias_cpu, atol=1e-5, rtol=1e-5, msg="Bias was unexpectedly modified"
        )

    def test_int64_add_dtype_preserved(self, device):
        """Test that int64 addition preserves dtype in output."""

        class Int64AddModel(nn.Module):
            def forward(self, x, y):
                x.add_(y)
                return x

        model = Int64AddModel()
        model.eval()
        model.to(device)

        x_cpu = torch.randint(-1000, 1000, (4, 4), dtype=torch.int64)
        y_cpu = torch.randint(-1000, 1000, (4, 4), dtype=torch.int64)
        expected = x_cpu + y_cpu

        x = x_cpu.clone().to(device)
        y = y_cpu.clone().to(device)

        result = compile_and_run(model, x, y)

        assert result.dtype == torch.int64, f"Expected dtype int64, got {result.dtype}"
        torch.testing.assert_close(result.cpu(), expected, msg="Int64 addition result mismatch")


# ============================================================================
# TEST CLASS: AliasingInfo Data Structure
# ============================================================================


class TestAliasingInfo:
    """Tests for AliasingInfo data structure."""

    def test_empty_aliasing_info(self):
        """Test newly created AliasingInfo is empty."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()

        assert len(aliasing_info) == 0
        assert list(aliasing_info) == []

    def test_add_single_alias(self):
        """Test adding a single aliasing relationship."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=0, parameter_index=[], output_index=1)

        assert len(aliasing_info) == 1
        assert aliasing_info.output_to_input == {1: 0}

    def test_add_multiple_aliases(self):
        """Test adding multiple aliasing relationships."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=0, parameter_index=[], output_index=0)
        aliasing_info.add(parameter_number=1, parameter_index=[], output_index=1)
        aliasing_info.add(parameter_number=2, parameter_index=[], output_index=2)

        assert len(aliasing_info) == 3
        assert aliasing_info.output_to_input == {0: 0, 1: 1, 2: 2}

    def test_get_input_index_returns_correct_mapping(self):
        """Test get_input_index returns correct input index for aliased output."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=5, parameter_index=[], output_index=10)

        assert aliasing_info.get_input_index(10) == 5

    def test_get_input_index_returns_none_for_non_aliased(self):
        """Test get_input_index returns None for non-aliased outputs."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=0, parameter_index=[], output_index=2)

        assert aliasing_info.get_input_index(0) is None
        assert aliasing_info.get_input_index(1) is None
        assert aliasing_info.get_input_index(99) is None

    def test_get_input_index_empty_aliasing_info(self):
        """Test get_input_index returns None when no aliases exist."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()

        assert aliasing_info.get_input_index(0) is None

    def test_add_duplicate_raises_error_for_conflicting_input(self):
        """Test adding conflicting alias for same output raises ValueError."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=0, parameter_index=[], output_index=0)

        with pytest.raises(ValueError, match="Output 0 already aliases input 0"):
            aliasing_info.add(parameter_number=1, parameter_index=[], output_index=0)

    def test_iteration(self):
        """Test that AliasingInfo can be iterated over."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=0, parameter_index=[], output_index=0)
        aliasing_info.add(parameter_number=1, parameter_index=[0], output_index=1)

        aliases_list = list(aliasing_info)

        assert len(aliases_list) == 2
        assert aliases_list[0].parameter_number == 0
        assert aliases_list[0].parameter_index == []
        assert aliases_list[0].output_index == 0
        assert aliases_list[1].parameter_number == 1
        assert aliases_list[1].parameter_index == [0]
        assert aliases_list[1].output_index == 1

    def test_parameter_index_none(self):
        """Test alias with None parameter_index."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=0, parameter_index=None, output_index=0)

        alias = next(iter(aliasing_info))
        assert alias.parameter_index is None

    def test_add_duplicate_same_mapping_is_deduplicated(self):
        """Test adding the same output→input mapping twice is silently deduplicated."""
        from torch_neuronx.neuron_dynamo_backend.utils.alias_info import AliasingInfo

        aliasing_info = AliasingInfo()
        aliasing_info.add(parameter_number=1, parameter_index=[], output_index=1)
        aliasing_info.add(parameter_number=1, parameter_index=[], output_index=1)

        assert len(aliasing_info) == 1


# ============================================================================
# TEST CLASS: Retain Device Mode with Mutations
# ============================================================================


class TestRetainDeviceMutation:
    """Test for retain_device mode with mutated outputs."""

    def test_retain_device_copies_mutated_output_to_original_input(self, device, monkeypatch):
        """
        Test that when retain_device=True and an output is aliased to an input,
        the mutated output is copied back to the original input tensor.
        """
        monkeypatch.setenv("TORCH_NEURONX_RETAIN_DEVICE_MODE", "1")

        class InplaceMutationModel(nn.Module):
            def forward(self, x):
                x.add_(10)
                return x

        model = InplaceMutationModel()
        model.eval()
        model.to(device)

        x_cpu = torch.randn(4, 4)
        expected = x_cpu + 10

        x = x_cpu.clone()

        result = compile_and_run(model, x, fullgraph=True)

        # With retain_device + mutation: result should be on CPU
        assert result.device.type == "cpu", f"Expected CPU, got {result.device.type}"

        torch.testing.assert_close(
            x,
            expected,
            atol=1e-5,
            rtol=1e-5,
            msg="Original input tensor was not updated via copy_()",
        )

        torch.testing.assert_close(
            result, expected, atol=1e-5, rtol=1e-5, msg="Mutated output value mismatch"
        )


# ============================================================================
# TEST CLASS: Two Outputs Aliasing Same Input
# ============================================================================


class TwoOutputsSameInput(nn.Module):
    """Model where two outputs both alias the same mutated input."""

    def forward(self, cache, indices, new_values):
        cache.scatter_(2, indices, new_values)
        return cache, cache


class ResidualSum(nn.Module):
    """Residual sum. The backward returns the output gradient as the grad of a and of b."""

    def __init__(self, size=64):
        super().__init__()
        self.linear = nn.Linear(size, size)

    def forward(self, a, x, b):
        return a + self.linear(x) + b


class ParallelResidualBlock(nn.Module):
    """Phi decoder layer with a linear layer as the attention.

    The graph break makes a region that ends at the residual sum. A dropout of 0 does not change
    attn. Thus the backward of the region returns the output gradient as the grad of attn and of x.
    """

    def __init__(self, size=64):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.attn = nn.Linear(size, size)
        self.fc1 = nn.Linear(size, 4 * size)
        self.fc2 = nn.Linear(4 * size, size)
        self.dropout = nn.Dropout(0.0)

    def forward(self, x):
        h = self.norm(x)
        attn = self.attn(h)
        torch._dynamo.graph_break()
        mlp = self.fc2(nn.functional.gelu(self.fc1(h), approximate="tanh"))
        return self.dropout(attn) + mlp + x


class TestDuplicateInputAlias:
    """Verify that two outputs aliasing the same input works correctly."""

    def test_two_outputs_alias_same_input(self, device):
        """Both outputs should reflect the scattered update."""
        model = TwoOutputsSameInput().eval().to(device)
        cache = torch.ones(1, 1, 128, 16, device=device)
        indices = torch.zeros(1, 1, 1, 16, dtype=torch.int64, device=device)
        new_values = torch.full((1, 1, 1, 16), 5.0, device=device)

        expected_cache = cache.clone()
        expected_cache.scatter_(2, indices, new_values)

        out1, out2 = compile_and_run(model, cache, indices, new_values)

        torch.testing.assert_close(
            out1.cpu(),
            expected_cache.cpu(),
            atol=1e-5,
            rtol=1e-5,
            msg="First output should reflect scattered update",
        )
        torch.testing.assert_close(
            out2.cpu(),
            expected_cache.cpu(),
            atol=1e-5,
            rtol=1e-5,
            msg="Second output should reflect scattered update",
        )
        torch.testing.assert_close(
            cache.cpu(),
            expected_cache.cpu(),
            atol=1e-5,
            rtol=1e-5,
            msg="Original input should be mutated in-place",
        )

    def test_backward_returns_one_input_twice(self, device, monkeypatch):
        """XLA lets an input alias one output only. Thus the grad of b must have its own buffer."""
        monkeypatch.setenv("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", "1")
        ref_model = ResidualSum()
        model = ResidualSum().to(device)
        model.load_state_dict(ref_model.state_dict())
        cpu_inputs = [torch.randn(16, 64, requires_grad=True) for _ in range(3)]
        inputs = [t.detach().to(device).requires_grad_() for t in cpu_inputs]
        grad_out = torch.randn(16, 64)

        torch.compile(model, backend="neuron")(*inputs).backward(grad_out.to(device))
        ref_model(*cpu_inputs).backward(grad_out)

        for name, got, want in zip("axb", inputs, cpu_inputs, strict=True):
            torch.testing.assert_close(
                got.grad.cpu(), want.grad, atol=1e-3, rtol=1e-3, msg=f"grad of {name} mismatch"
            )

    def test_residual_sum_region_after_graph_break(self, device, monkeypatch):
        """The region after the graph break ends at the residual sum, as in a Phi decoder layer."""
        monkeypatch.setenv("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", "1")
        ref_model = ParallelResidualBlock()
        model = ParallelResidualBlock().to(device)
        model.load_state_dict(ref_model.state_dict())
        cpu_x = torch.randn(16, 64, requires_grad=True)
        x = cpu_x.detach().to(device).requires_grad_()
        grad_out = torch.randn(16, 64)

        out = torch.compile(model, backend="neuron")(x)
        out.backward(grad_out.to(device))
        ref_out = ref_model(cpu_x)
        ref_out.backward(grad_out)

        torch.testing.assert_close(out.detach().cpu(), ref_out.detach(), atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(x.grad.cpu(), cpu_x.grad, atol=1e-3, rtol=1e-3)
        for (name, got), want in zip(model.named_parameters(), ref_model.parameters(), strict=True):
            torch.testing.assert_close(
                got.grad.cpu(), want.grad, atol=1e-3, rtol=1e-3, msg=f"grad of {name} mismatch"
            )


# ============================================================================
# TEST CLASS: Downcast (fp64) out= Aliasing
# ============================================================================


class FloatPowerScalarOutModel(nn.Module):
    """float_power(scalar, tensor, out=) — result dtype is always float64, so the
    out= buffer is fp64 and gets downcast to fp32 for the NEFF."""

    def forward(self, exponent, out):
        return torch.float_power(2.0, exponent, out=out)


class PowScalarOutModel(nn.Module):
    """pow(scalar, tensor, out=) into a caller-provided buffer of arbitrary dtype."""

    def forward(self, exponent, out):
        return torch.pow(2, exponent, out=out)


class TestDowncastOutAliasing:
    """An fp64 out= buffer is downcast to fp32 (a *copy*) before execution, so the
    NEFF writes an fp32 shadow, not the caller's fp64 tensor. Verify the result is
    cast back into the caller's fp64 buffer. int64 (a *view* downcast, shared
    storage) must keep working and must not be corrupted by the fp64 write-back.
    """

    def test_float_power_scalar_out_fp64(self, device):
        """float_power.Scalar_out with an fp64 out= buffer: the caller's buffer must
        be written in place (the bug left it holding its pre-call sentinel)."""
        model = FloatPowerScalarOutModel().eval().to(device)

        exp_cpu = torch.randn(256, 4096)
        expected = torch.float_power(2.0, exp_cpu)
        assert expected.dtype == torch.float64

        exp = exp_cpu.clone().to(device)
        # Pre-fill the out buffer with a sentinel; if the write-back is missing the
        # buffer keeps the sentinel (this is exactly the aliasing/downcast bug).
        out = torch.full((256, 4096), 7.0, dtype=torch.float64, device=device)

        ret = compile_and_run(model, exp, out, fullgraph=True)

        torch.testing.assert_close(
            out.cpu(),
            expected,
            atol=1e-3,
            rtol=1e-3,
            msg="fp64 out= buffer not written back (downcast severed the alias)",
        )
        torch.testing.assert_close(ret.cpu(), expected, atol=1e-3, rtol=1e-3)
        assert ret.dtype == torch.float64
        # aten out= contract: the returned tensor IS the caller's out buffer.
        assert ret is out

    def test_pow_scalar_out_fp64(self, device):
        """pow.Scalar_out into an fp64 buffer (fp32 compute, fp64 out): same
        downcast-alias path, distinct op from float_power."""
        model = PowScalarOutModel().eval().to(device)

        exp_cpu = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        expected = torch.pow(2, exp_cpu).to(torch.float64)

        exp = exp_cpu.clone().to(device)
        out = torch.full((6,), 7.0, dtype=torch.float64, device=device)

        ret = compile_and_run(model, exp, out, fullgraph=True)

        torch.testing.assert_close(
            out.cpu(),
            expected,
            atol=1e-3,
            rtol=1e-3,
            msg="fp64 out= buffer not written back",
        )
        torch.testing.assert_close(ret.cpu(), expected, atol=1e-3, rtol=1e-3)
        assert out.dtype == torch.float64

    def test_pow_scalar_out_int64_not_corrupted(self, device):
        """int64 out= downcasts via a storage-sharing .view(), so the NEFF mutates the
        caller's buffer in place and the write-back must not copy over it: a value copy_
        through the int32 view would corrupt it."""
        model = PowScalarOutModel().eval().to(device)

        exp_cpu = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
        expected = torch.pow(2, exp_cpu)
        assert expected.dtype == torch.int64

        exp = exp_cpu.clone().to(device)
        out = torch.full((6,), -1, dtype=torch.int64, device=device)

        ret = compile_and_run(model, exp, out, fullgraph=True)

        torch.testing.assert_close(
            out.cpu(),
            expected,
            msg="int64 out= corrupted (fp64 write-back must not touch int64)",
        )
        torch.testing.assert_close(ret.cpu(), expected)
        assert out.dtype == torch.int64


class TestNonContiguousAliasedInput:
    """A non-contiguous input is compacted by .contiguous() before execution, so the
    NEFF writes that compacted buffer rather than the caller's storage. Verify the
    mutation is copied back, and that a contiguous input is still written in place
    without a redundant copy.
    """

    def test_index_copy_into_noncontiguous_input(self, device):
        """A column slice has a row stride wider than its row, so it cannot be passed
        to the NEFF directly; the mutation must still land in the caller's storage."""

        def update(cache, idx):
            cache.index_copy_(0, idx, cache.index_select(0, idx) + 100)

        run = torch.compile(update, backend="neuron", fullgraph=True, dynamic=False)
        idx = torch.tensor([3, 1, 2], dtype=torch.long, device=device)

        base = torch.zeros((8, 4096), dtype=torch.bfloat16, device=device)
        view = base[:, 0:768]
        assert not view.is_contiguous()

        expected = torch.zeros((8, 4096), dtype=torch.bfloat16)
        expected[:, 0:768].index_copy_(
            0, idx.cpu(), expected[:, 0:768].index_select(0, idx.cpu()) + 100
        )

        run(view, idx)
        torch.neuron.synchronize()

        torch.testing.assert_close(
            base.cpu(),
            expected,
            msg="mutation of a non-contiguous input never reached the caller's storage",
        )

    def test_index_copy_into_contiguous_input_with_storage_offset(self, device):
        """A row slice is contiguous even at a non-zero storage offset, so it is passed
        through untouched and mutated in place."""

        def update(cache, idx):
            cache.index_copy_(0, idx, cache.index_select(0, idx) + 100)

        run = torch.compile(update, backend="neuron", fullgraph=True, dynamic=False)
        idx = torch.tensor([3, 1, 2], dtype=torch.long, device=device)

        base = torch.zeros((8, 4096), dtype=torch.bfloat16, device=device)
        view = base[4:8, :]
        assert view.is_contiguous()
        assert view.storage_offset() != 0

        expected = torch.zeros((8, 4096), dtype=torch.bfloat16)
        expected[4:8, :].index_copy_(
            0, idx.cpu(), expected[4:8, :].index_select(0, idx.cpu()) + 100
        )

        run(view, idx)
        torch.neuron.synchronize()

        torch.testing.assert_close(base.cpu(), expected)

    def test_noncontiguous_input_leaves_neighbouring_storage_intact(self, device):
        """The copy-back must honour the view's strides, not blit a compacted block
        over the rows it interleaves with."""

        def bump(x):
            x.add_(1)

        run = torch.compile(bump, backend="neuron", fullgraph=True, dynamic=False)

        base_cpu = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
        base = base_cpu.clone().to(device)
        view = base[:, 0:4]
        assert not view.is_contiguous()

        expected = base_cpu.clone()
        expected[:, 0:4] += 1

        run(view)
        torch.neuron.synchronize()

        torch.testing.assert_close(
            base.cpu(),
            expected,
            msg="copy-back ignored the view's strides and overwrote untouched columns",
        )

    def test_permuted_input_mutation_reaches_caller(self, device):
        """A permuted view has non-descending strides rather than a gap from slicing,
        and is the layout real callers hit by transposing a model output."""

        def bump(x):
            x.add_(1)

        run = torch.compile(bump, backend="neuron", fullgraph=True, dynamic=False)

        base_cpu = torch.randn(2, 3, 4, 5, dtype=torch.bfloat16)
        base = base_cpu.clone().to(device)
        view = base.permute(0, 2, 1, 3)
        assert not view.is_contiguous()

        expected = base_cpu.clone()
        expected.permute(0, 2, 1, 3).add_(1)

        run(view)
        torch.neuron.synchronize()

        torch.testing.assert_close(base.cpu(), expected)

    def test_noncontiguous_int64_input_not_corrupted(self, device):
        """int64 takes two substitutions: compaction, then a storage-sharing view() to
        int32 that doubles the trailing dim. The copy-back must use the result after
        the dtype and shape have been restored, or it writes int32 halves into int64.
        """

        def bump(x):
            x.add_(1)

        run = torch.compile(bump, backend="neuron", fullgraph=True, dynamic=False)

        base_cpu = torch.arange(8 * 16, dtype=torch.int64).reshape(8, 16)
        base = base_cpu.clone().to(device)
        view = base[:, 0:4]
        assert not view.is_contiguous()

        expected = base_cpu.clone()
        expected[:, 0:4] += 1

        run(view)
        torch.neuron.synchronize()

        result = base.cpu()
        assert result.dtype == torch.int64
        torch.testing.assert_close(
            result, expected, msg="int64 copy-back corrupted the caller's storage"
        )

    def test_noncontiguous_fp64_input_written_back(self, device):
        """fp64 is compacted and then converted to fp32, so two separate buffers stand
        between the caller's tensor and the NEFF. Values are chosen to be exact in
        fp32 so the comparison isolates the write-back from precision loss."""

        def bump(x):
            x.add_(1)

        run = torch.compile(bump, backend="neuron", fullgraph=True, dynamic=False)

        base_cpu = torch.arange(8 * 16, dtype=torch.float64).reshape(8, 16)
        base = base_cpu.clone().to(device)
        view = base[:, 0:4]
        assert not view.is_contiguous()

        expected = base_cpu.clone()
        expected[:, 0:4] += 1

        run(view)
        torch.neuron.synchronize()

        result = base.cpu()
        assert result.dtype == torch.float64
        torch.testing.assert_close(result, expected)

    def test_two_noncontiguous_inputs_both_written_back(self, device):
        """Two shadowed inputs mutated in one call: each has to be copied back to its
        own caller tensor, not just the first."""

        def bump_both(a, b):
            a.add_(1)
            b.mul_(2)

        run = torch.compile(bump_both, backend="neuron", fullgraph=True, dynamic=False)

        a_cpu = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
        b_cpu = torch.arange(6 * 12, dtype=torch.float32).reshape(6, 12)
        a_base = a_cpu.clone().to(device)
        b_base = b_cpu.clone().to(device)
        a_view = a_base[:, 0:4]
        b_view = b_base[:, 0:3]
        assert not a_view.is_contiguous()
        assert not b_view.is_contiguous()

        a_expected = a_cpu.clone()
        a_expected[:, 0:4] += 1
        b_expected = b_cpu.clone()
        b_expected[:, 0:3] *= 2

        run(a_view, b_view)
        torch.neuron.synchronize()

        torch.testing.assert_close(a_base.cpu(), a_expected, msg="first input not written back")
        torch.testing.assert_close(b_base.cpu(), b_expected, msg="second input not written back")

    def test_mutated_host_output_carries_the_callers_device(self):
        """A mutated output is the caller's own tensor, so it keeps the caller's device even
        under retain_device=False."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec], outputs=[spec])
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec],
            pass_mutations=_mutation_alias_mutations({0: 0}),
            alias_buffer_map={0: 0},
        )
        assert executor.retain_device is False

        host = torch.zeros(4, dtype=torch.float32)
        result = torch.ones(4, dtype=torch.float32)

        out = executor._writeback_shadowed_aliases([host], [result])

        assert out[0] is host
        assert out[0].device.type == "cpu"
        torch.testing.assert_close(host, torch.ones(4))

    def test_non_mutated_sibling_output_keeps_the_execution_device(self):
        """Only the mutated slot takes the caller's device. A sibling output must be left
        alone, so the mixed-device tuple is confined to slots the caller owns."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec], outputs=[spec, spec])
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec, spec],
            pass_mutations=_mutation_alias_mutations({0: 0}),
            alias_buffer_map={0: 0},
        )

        host = torch.zeros(4, dtype=torch.float32)
        mutated_result = torch.ones(4, dtype=torch.float32)
        sibling = torch.full((4,), 5.0, dtype=torch.float32)

        out = executor._writeback_shadowed_aliases([host], [mutated_result, sibling])

        assert out[0] is host
        assert out[1] is sibling, "a non-mutated output must not be replaced"
        torch.testing.assert_close(sibling, torch.full((4,), 5.0))

    def test_shape_or_dtype_mismatch_copies_nothing(self):
        """Validation happens before any copy, so a mismatch on the second output must not
        leave the first one already written."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec, spec], outputs=[spec, spec])
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec, spec],
            pass_mutations=_mutation_alias_mutations({0: 0, 1: 1}),
            alias_buffer_map={0: 0, 1: 1},
        )

        first = torch.zeros(4, dtype=torch.float32)
        second = torch.zeros(4, dtype=torch.float32)
        good = torch.ones(4, dtype=torch.float32)
        mismatched = torch.ones(8, dtype=torch.float32)

        with pytest.raises(NEFFExecutionError, match="refusing to copy back"):
            executor._writeback_shadowed_aliases([first, second], [good, mismatched])

        torch.testing.assert_close(first, torch.zeros(4))
        torch.testing.assert_close(second, torch.zeros(4))

    def test_destination_follows_copy_back_map_not_the_alias_map(self):
        """copy_back_map is the authority on which caller tensor owns a mutated output, so
        the result lands there even when alias_buffer_map names a different input."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec, spec], outputs=[spec])
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec],
            pass_mutations=_mutation_alias_mutations({0: 0}),
            alias_buffer_map={0: 1},
        )

        owner = torch.zeros(4, dtype=torch.float32)
        other = torch.zeros(4, dtype=torch.float32)
        result = torch.ones(4, dtype=torch.float32)

        out = executor._writeback_shadowed_aliases([owner, other], [result])

        torch.testing.assert_close(owner, torch.ones(4))
        torch.testing.assert_close(other, torch.zeros(4))
        assert out[0] is owner

    def test_result_already_in_the_callers_storage_is_not_copied(self):
        """A result occupying the caller's storage with the same layout was written in place,
        so it must not be copied onto itself. This covers a passed-through input and the
        int64 view() downcast, which shares storage through a new tensor object."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec], outputs=[spec])
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec],
            pass_mutations=_mutation_alias_mutations({0: 0}),
            alias_buffer_map={0: 0},
        )

        caller = torch.arange(4, dtype=torch.float32)
        # A distinct tensor object over the same storage and layout, as view() produces.
        same_storage = caller.view(4)
        assert same_storage is not caller

        out = executor._writeback_shadowed_aliases([caller], [same_storage])

        torch.testing.assert_close(caller, torch.arange(4, dtype=torch.float32))
        # aten out= identity is uniform across both paths, so the caller's tensor comes back
        # even though no copy was needed.
        assert out[0] is caller

    def test_int64_view_roundtrip_is_not_self_copied(self):
        """An int64 input reaches the NEFF as an int32 view of the same storage and comes back
        through another view, so the result is a new object over the caller's own memory. The
        write-back must recognise that and skip."""
        spec = TensorSpec(dtype=torch.int64, shape=[4])
        io_specs = FunctionIO(inputs=[spec], outputs=[spec])
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec],
            pass_mutations=_mutation_alias_mutations({0: 0}),
            alias_buffer_map={0: 0},
        )

        caller = torch.arange(4, dtype=torch.int64)
        roundtripped = caller.view(torch.int32).view(torch.int64).reshape(caller.shape)
        assert roundtripped.data_ptr() == caller.data_ptr()
        assert roundtripped is not caller

        out = executor._writeback_shadowed_aliases([caller], [roundtripped])

        torch.testing.assert_close(caller, torch.arange(4, dtype=torch.int64))
        assert out[0] is caller

    def test_callers_own_tensor_is_taken_without_comparing_it(self, monkeypatch):
        """A result that is the caller's tensor object was written in place, so the write-back
        does not compare it. Another object over the caller's storage is still compared."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec, spec], outputs=[spec, spec])
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec, spec],
            pass_mutations=_mutation_alias_mutations({0: 0, 1: 1}),
            alias_buffer_map={0: 0, 1: 1},
        )

        own = torch.zeros(4, dtype=torch.float32)
        viewed = torch.arange(4, dtype=torch.float32)
        same_storage = viewed.view(4)
        versions = (own._version, viewed._version)
        compared = []
        real_stride = torch.Tensor.stride

        def stride(t, *args):
            compared.append(t)
            return real_stride(t, *args)

        # The in-place comparison reads the device, the address, the shape and then the stride,
        # so a stride read means the pair was compared, whichever call reads the address.
        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "stride", stride)
            out = executor._writeback_shadowed_aliases([own, viewed], [own, same_storage])

        assert not any(t is own for t in compared), "the caller's own tensor was compared"
        assert any(
            t is same_storage for t in compared
        ), "another object over the caller's storage must still be compared"
        assert out[0] is own
        assert out[1] is viewed
        assert (own._version, viewed._version) == versions, "nothing may be copied"

    def test_a_shadowed_result_beside_own_tensors_is_still_copied(self):
        """The own-tensor skip is per entry: a result in a separate buffer is still copied back
        while the entries around it are the caller's own tensors."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec] * 3, outputs=[spec] * 3)
        executor = Executor(
            "g",
            "k",
            io_specs,
            [spec] * 3,
            pass_mutations=_mutation_alias_mutations({0: 0, 1: 1, 2: 2}),
            alias_buffer_map={0: 0, 1: 1, 2: 2},
        )

        caller = [torch.zeros(4, dtype=torch.float32) for _ in range(3)]
        out = executor._writeback_shadowed_aliases(caller, [caller[0], torch.ones(4), caller[2]])

        assert all(o is c for o, c in zip(out, caller, strict=True))
        torch.testing.assert_close(caller[1], torch.ones(4))
        torch.testing.assert_close(caller[0], torch.zeros(4))
        torch.testing.assert_close(caller[2], torch.zeros(4))

    def test_out_of_range_caller_index_is_rejected(self):
        """A copy-back index outside the call's inputs is stale metadata. A negative one would
        otherwise resolve from the end and copy the result over an unrelated caller tensor."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        io_specs = FunctionIO(inputs=[spec], outputs=[spec])
        executor = Executor("g", "k", io_specs, [spec], alias_buffer_map={0: 0})

        for bad in (5, -1):
            executor.copy_back_map = {0: bad}
            with pytest.raises(NEFFExecutionError, match="out of range"):
                executor._validate_copy_back_targets([torch.zeros(4)])

        # A non-tensor in that slot is stale metadata too, not something to skip silently.
        executor.copy_back_map = {0: 0}
        with pytest.raises(NEFFExecutionError, match="rather than a tensor"):
            executor._validate_copy_back_targets([1.5])

    def test_mutation_alias_on_relayout_input_is_rejected_at_construction(self):
        """A weight-layout relayout permutes bytes while keeping the caller's shape, so it
        is not a valid source to copy a mutation back from. Reject when the Executor is
        built: by execution time the NEFF has already written buffers."""
        spec = TensorSpec(dtype=torch.float32, shape=[4, 8])
        io_specs = FunctionIO(inputs=[spec], outputs=[spec])
        transform = {"input_index": 0, "reshape": [4, 8], "transpose": [1, 0]}
        mutations = [
            PassMutations(
                pass_name="test",
                output_mutations=[
                    IOMutation(
                        kind=MutationKind.ALIAS,
                        indices=[0],
                        alias_input_indices=[0],
                        is_mutation=True,
                        pass_name="test",
                    )
                ],
            )
        ]

        with pytest.raises(WLOContractError, match="relaid out"):
            Executor(
                "g",
                "k",
                io_specs,
                [spec],
                pass_mutations=mutations,
                alias_buffer_map={0: 0},
                wlo_transforms=[transform],
            )

        # A passthrough alias on a relaid-out input is rejected for the same reason: the
        # buffer would be handed to the NEFF as an output.
        with pytest.raises(WLOContractError, match="relaid out"):
            Executor(
                "g", "k", io_specs, [spec], alias_buffer_map={0: 0}, wlo_transforms=[transform]
            )

        # A relayout on an input that is not aliased at all stays allowed.
        Executor("g", "k", io_specs, [spec], wlo_transforms=[transform])


class TestCopyBackChecksPerCall:
    """_validate_copy_back_targets builds the part of its checks that depends only on
    copy_back_map and cast_spec once, and still checks every target on every call."""

    @staticmethod
    def _executor(n):
        """An executor whose output i is a mutation of input i, for i < n."""
        spec = TensorSpec(dtype=torch.float32, shape=[4])
        executor = Executor(
            "g",
            "k",
            FunctionIO(inputs=[spec] * n, outputs=[spec] * n),
            [spec] * n,
            pass_mutations=_mutation_alias_mutations({i: i for i in range(n)}),
            alias_buffer_map={i: i for i in range(n)},
        )
        assert executor.copy_back_map == {i: i for i in range(n)}
        return executor

    def test_static_checks_are_built_once_per_copy_back_map(self, monkeypatch):
        """Which entries have a static shape, and what that shape is, depends on the map and
        the specs only, so it is worked out once and not on every call. (A regression guard for
        the per-call cost: it counts the spec reads.)"""
        executor = self._executor(3)
        inputs = [torch.zeros(4) for _ in range(3)]
        seen = []
        real = TensorSpec.is_dynamic

        def counting(self):
            seen.append(self)
            return real(self)

        monkeypatch.setattr(TensorSpec, "is_dynamic", counting)
        for _ in range(4):
            executor._validate_copy_back_targets(inputs)

        assert len(seen) == 3

    def test_each_call_still_checks_count_type_and_shape(self):
        """After the static part is built, every call still refuses too few inputs, a target of
        the wrong shape and a non-tensor, with the same messages as before."""
        executor = self._executor(2)
        good = [torch.zeros(4), torch.zeros(4)]
        executor._validate_copy_back_targets(good)

        with pytest.raises(NEFFExecutionError, match="out of range"):
            executor._validate_copy_back_targets([torch.zeros(4)])
        with pytest.raises(NEFFExecutionError, match="refusing to copy back"):
            executor._validate_copy_back_targets([torch.zeros(4), torch.zeros(8)])
        with pytest.raises(NEFFExecutionError, match="rather than a tensor"):
            executor._validate_copy_back_targets([torch.zeros(4), 1.5])
        executor._validate_copy_back_targets(good)

    def test_a_target_resized_in_place_is_refused(self):
        """Nothing about the caller's tensors is kept between calls: a target resized in place
        keeps its object but not its shape, and the next call refuses it."""
        executor = self._executor(2)
        inputs = [torch.zeros(4), torch.zeros(4)]
        executor._validate_copy_back_targets(inputs)

        inputs[1].resize_(8)
        with pytest.raises(NEFFExecutionError, match="refusing to copy back"):
            executor._validate_copy_back_targets(inputs)

    def test_a_changed_copy_back_map_is_planned_again(self):
        """The cached part follows the map: a new map object and an entry changed in place
        are both seen at the next call."""
        executor = self._executor(2)
        inputs = [torch.zeros(4), torch.zeros(4)]
        executor._validate_copy_back_targets(inputs)

        executor.copy_back_map = {0: 5}
        with pytest.raises(NEFFExecutionError, match="out of range"):
            executor._validate_copy_back_targets(inputs)

        executor.copy_back_map = {0: 0, 1: 1}
        executor._validate_copy_back_targets(inputs)
        executor.copy_back_map[1] = -1
        with pytest.raises(NEFFExecutionError, match="out of range"):
            executor._validate_copy_back_targets(inputs)

    def test_new_specs_are_planned_again(self):
        """The cached part follows cast_spec too: specs set after a call apply at the next one,
        and a dynamic spec has no shape check here (the writeback checks the real tensors)."""
        executor = self._executor(1)
        executor._validate_copy_back_targets([torch.zeros(4)])

        executor.cast_spec = [TensorSpec(dtype=torch.float32, shape=[8])]
        with pytest.raises(NEFFExecutionError, match="refusing to copy back"):
            executor._validate_copy_back_targets([torch.zeros(4)])

        executor.cast_spec = [TensorSpec(dtype=torch.float32, shape=[-1])]
        executor._validate_copy_back_targets([torch.zeros(7)])
        executor._validate_copy_back_targets([torch.zeros(3)])

    def test_unplannable_metadata_keeps_the_order_of_the_full_checks(self):
        """Metadata the plan cannot hold (an output index past cast_spec, a caller index that is
        not an int, a spec that is not a TensorSpec) leaves the whole check to the full loop, so
        the same problem is named, in the same order, with the same error."""
        executor = self._executor(1)
        executor.copy_back_map = {3: 9}
        with pytest.raises(NEFFExecutionError, match="out of range"):
            executor._validate_copy_back_targets([torch.zeros(4)])

        executor = self._executor(2)
        executor.copy_back_map = {0: 5, 1: None}
        with pytest.raises(NEFFExecutionError, match="out of range"):
            executor._validate_copy_back_targets([torch.zeros(4), torch.zeros(4)])

        executor = self._executor(1)
        executor.copy_back_map = {0: 5}
        executor.cast_spec = (None,)
        with pytest.raises(NEFFExecutionError, match="out of range"):
            executor._validate_copy_back_targets([torch.zeros(4)])

        executor = self._executor(1)
        executor.copy_back_map = {0: None}
        with pytest.raises(TypeError, match="'<=' not supported"):
            executor._validate_copy_back_targets([torch.zeros(4)])

    def test_an_equal_map_in_another_order_names_its_own_first_failure(self):
        """The cached plan follows the map by equality, which ignores order; a failing call runs
        the full loop over the live map, so the first failure in that map's order is named."""
        executor = self._executor(2)
        inputs = [torch.zeros(4), torch.zeros(4)]
        executor._validate_copy_back_targets(inputs)

        executor.copy_back_map = {1: 1, 0: 0}
        with pytest.raises(NEFFExecutionError, match="^Output 1 has shape"):
            executor._validate_copy_back_targets([torch.zeros(8), torch.zeros(8)])


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=long"])
