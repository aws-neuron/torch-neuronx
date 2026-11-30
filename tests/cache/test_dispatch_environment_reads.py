"""An eager dispatch on a cache hit compares environ with the environment copy one time.

Each comparison is one pass through environ, so the count sets how the dispatch cost grows
with the number of environment variables. The tests count comparisons, not time.
"""

import pytest
import torch

from torch_neuronx import _C

_DISPATCHES = 20


def _comparisons_per_dispatch(op):
    op()  # Lower and compile, so that the counted calls are cache hits.
    before = _C._environ_comparison_count()
    for _ in range(_DISPATCHES):
        op()
    return (_C._environ_comparison_count() - before) / _DISPATCHES


@pytest.fixture
def operands():
    device = torch.device("neuron")
    return torch.randn(8, 8).to(device), torch.randn(8, 8).to(device)


@pytest.mark.parametrize(
    "op",
    [
        lambda a, b: a + b,
        lambda a, b: a @ b,
        lambda a, b: torch.relu(a),
        lambda a, b: a.t() + b,  # The transposed input takes the prologue path.
    ],
    ids=["add", "mm", "relu", "prologue"],
)
def test_cache_hit_dispatch_compares_environ_one_time(operands, op):
    a, b = operands
    assert _comparisons_per_dispatch(lambda: op(a, b)) == 1


def test_dispatch_does_not_keep_its_environment_copy(operands, monkeypatch):
    a, b = operands
    monkeypatch.delenv("NEURON_COMPILER_OPT_LEVEL", raising=False)
    monkeypatch.delenv("NEURON_CC_FLAGS", raising=False)
    default_config = _C._get_eager_compiler_config()

    # Change the environment after each dispatch, and restore it before the next dispatch.
    for level in ("-O2", "-O3"):
        (a + b).cpu()
        monkeypatch.setenv("NEURON_COMPILER_OPT_LEVEL", level)
        monkeypatch.setenv("NEURON_CC_FLAGS", "--verbose=35")
        assert _C._get_eager_compiler_config() == (default_config[0] + " --verbose=35", level)
        monkeypatch.delenv("NEURON_COMPILER_OPT_LEVEL")
        monkeypatch.delenv("NEURON_CC_FLAGS")
        assert _C._get_eager_compiler_config() == default_config
