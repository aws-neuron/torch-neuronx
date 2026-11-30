"""Unit tests for the post-AOT processing pipeline's pass manager."""

from unittest.mock import MagicMock

import pytest
import torch
import torch.fx as fx
from torch.fx.passes.infra.pass_base import PassBase, PassResult

from torch_neuronx.neuron_dynamo_backend.fx.pipelines.post_aot_processing_pipeline import (
    RecompileOncePassManager,
    post_aot_processing,
)


class _NoOp(PassBase):
    def call(self, gm):
        return PassResult(gm, False)


class _AppendNeg(PassBase):
    """Negates the graph output without recompiling."""

    def call(self, gm):
        out = gm.graph.output_node()
        with gm.graph.inserting_before(out):
            neg = gm.graph.call_function(torch.ops.aten.neg.default, (out.args[0],))
        out.args = (neg,)
        return PassResult(gm, True)


class _Fail(PassBase):
    def call(self, gm):
        raise ValueError("boom")


def _gm():
    class M(torch.nn.Module):
        def forward(self, x):
            return x + 1

    return fx.symbolic_trace(M())


def _count_recompiles(monkeypatch):
    calls = []
    orig = fx.GraphModule.recompile

    def counting(self):
        calls.append(self)
        return orig(self)

    monkeypatch.setattr(fx.GraphModule, "recompile", counting)
    return calls


class TestRecompileOncePassManager:
    """Tests for `RecompileOncePassManager`."""

    def test_one_recompile_for_all_passes(self, monkeypatch):
        """Unchanged passes do not recompile; the module is recompiled once at the end."""
        gm = _gm()
        calls = _count_recompiles(monkeypatch)

        res = RecompileOncePassManager(
            passes=[_NoOp(), _NoOp(), _NoOp()], run_checks_after_each_pass=True
        )(gm)

        assert calls == [gm]
        assert res.modified is False

    def test_change_without_recompile_is_in_final_code(self, monkeypatch):
        """A pass that changes the graph without recompiling is reflected in the returned module."""
        gm = _gm()
        calls = _count_recompiles(monkeypatch)

        res = RecompileOncePassManager(passes=[_AppendNeg(), _NoOp()])(gm)

        assert calls == [gm]
        assert res.modified is True
        assert "neg" in res.graph_module.code
        torch.testing.assert_close(res.graph_module(torch.ones(2)), torch.full((2,), -2.0))

    def test_error_names_the_pass_and_earlier_passes(self):
        """A failing pass is reported with its name and the passes that ran before it."""
        with pytest.raises(
            Exception, match=r"'_Fail' pass after the following passes: \['_NoOp'\]"
        ) as ei:
            RecompileOncePassManager(passes=[_NoOp(), _Fail()])(_gm())
        assert isinstance(ei.value.__cause__, ValueError)

    def test_post_aot_processing_recompiles_unchanged_graph_once(self, monkeypatch):
        """The pipeline recompiles a graph that no pass changes exactly once."""
        gm = _gm()
        job = MagicMock()
        job.preserve = False
        calls = _count_recompiles(monkeypatch)

        result = post_aot_processing(gm, job, "test")

        assert calls == [result.graph_module]
        torch.testing.assert_close(result.graph_module(torch.ones(2)), torch.full((2,), 2.0))
