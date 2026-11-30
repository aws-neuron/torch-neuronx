import pytest
import torch

import torch_neuronx

# Built lazily: CPU tensor ops at collection break --forked children (OpenMP after fork).
_CASES = {
    "expert_ids": lambda g: (torch.randint(0, 128, (131072,), generator=g), False),
    "all_equal": lambda g: (torch.full((50000,), 7, dtype=torch.long), False),
    "sorted": lambda g: (torch.arange(70000), False),
    "reversed": lambda g: (torch.arange(70000).flip(0), False),
    "negative": lambda g: (torch.randint(-300, 300, (20000,), generator=g), False),
    "descending_ties": lambda g: (torch.randint(0, 5, (30000,), generator=g), True),
    "descending_negative": lambda g: (torch.randint(-50, 50, (30000,), generator=g), True),
    "int32": lambda g: (torch.randint(0, 1000, (40000,), generator=g, dtype=torch.int32), False),
    "int16": lambda g: (torch.randint(-900, 900, (40000,), generator=g).to(torch.int16), False),
    "int8": lambda g: (torch.randint(-128, 128, (40000,), generator=g).to(torch.int8), False),
    "int8_descending": lambda g: (
        torch.randint(-128, 128, (40000,), generator=g).to(torch.int8),
        True,
    ),
    "uint8": lambda g: (torch.randint(0, 256, (40000,), generator=g).to(torch.uint8), False),
    "uint8_descending": lambda g: (
        torch.randint(0, 256, (40000,), generator=g).to(torch.uint8),
        True,
    ),
    "range_below_limit": lambda g: (
        torch.cat([torch.zeros(65535, dtype=torch.long), torch.tensor([65535])]),
        False,
    ),
    "range_at_limit": lambda g: (
        torch.cat([torch.zeros(65536, dtype=torch.long), torch.tensor([65536])]),
        False,
    ),
    "range_above_length": lambda g: (torch.randint(0, 5000, (4096,), generator=g), False),
    "max_length": lambda g: (torch.randint(0, 128, (1 << 17,), generator=g), True),
    "above_max_length": lambda g: (torch.randint(0, 128, ((1 << 17) + 1,), generator=g), False),
    "range_above_limit_long": lambda g: (torch.randint(0, 100000, (200000,), generator=g), False),
    "large_range": lambda g: (torch.randint(0, 1 << 40, (40000,), generator=g), False),
    "int64_extremes": lambda g: (torch.tensor([2**62, -(2**62)] * 1000), False),
    "short": lambda g: (torch.randint(0, 10, (500,), generator=g), False),
    "min_length": lambda g: (torch.randint(0, 10, (1024,), generator=g), False),
    "below_min_length": lambda g: (torch.randint(0, 10, (1023,), generator=g), False),
    "range_below_length": lambda g: (torch.cat([torch.tensor([1]), torch.arange(1, 1024)]), False),
    "range_at_length": lambda g: (torch.cat([torch.arange(1023), torch.tensor([1024])]), False),
    "empty": lambda g: (torch.empty(0, dtype=torch.long), False),
    "float_ties": lambda g: (torch.randint(0, 8, (5000,), generator=g).float(), False),
}


@pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")
class TestArgsortStable:
    @pytest.mark.parametrize("name", list(_CASES))
    def test_matches_cpu(self, name):
        x, descending = _CASES[name](torch.Generator().manual_seed(0))
        expected = torch.argsort(x, stable=True, descending=descending)
        result = torch.argsort(x.to("neuron"), stable=True, descending=descending)
        assert result.device.type == "neuron"
        assert result.dtype == expected.dtype
        assert torch.equal(result.cpu(), expected)

    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_2d_matches_cpu(self, dim):
        x = torch.randint(0, 4, (3000, 3), generator=torch.Generator().manual_seed(1))
        expected = torch.argsort(x, dim=dim, stable=True)
        assert torch.equal(torch.argsort(x.to("neuron"), dim=dim, stable=True).cpu(), expected)

    def test_explicit_dim_and_non_contiguous_match_cpu(self):
        x = torch.randint(-50, 50, (80000,), generator=torch.Generator().manual_seed(2))
        expected = torch.argsort(x[::2], stable=True)
        result = torch.argsort(x.to("neuron")[::2], stable=True, dim=-1)
        assert torch.equal(result.cpu(), expected)
        result = torch.argsort(x.to("neuron"), stable=True, dim=0, descending=True)
        assert torch.equal(result.cpu(), torch.argsort(x, stable=True, descending=True))

    def test_unstable_sorts_the_input(self):
        x = torch.randint(-50, 50, (80000,), generator=torch.Generator().manual_seed(3))
        result = torch.argsort(x.to("neuron"), stable=False).cpu()
        assert torch.equal(x[result], x.sort().values)

    @pytest.mark.parametrize("dim", [1, -2])
    def test_invalid_dim_raises(self, dim):
        x = torch.randint(0, 10, (4096,))
        with pytest.raises(IndexError, match="Dimension out of range"):
            torch.argsort(x, dim=dim, stable=True)
        with pytest.raises(IndexError, match="Dimension out of range"):
            torch.argsort(x.to("neuron"), dim=dim, stable=True)
