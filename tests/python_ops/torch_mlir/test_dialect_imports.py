"""Regression tests for the torch_mlir dialect wrappers that import torch_mlir.extras."""

import importlib
import sys

import pytest


@pytest.mark.parametrize("name", ["builtin", "tensor"])
def test_dialect_wrapper_imports(name):
    """The wrapper imports torch_mlir.extras.meta, so the package must contain it."""
    importlib.import_module(f"torch_mlir.dialects.{name}")


def test_builtin_dialect_module_stays_loaded():
    """A builtin type read must leave torch_mlir.dialects.builtin in sys.modules.

    The MLIR bindings load the dialect module on each type downcast and do not cache a
    failed import. If the import fails, each downcast imports the module again.
    """
    from torch_mlir import ir

    module = ir.Module.parse(
        "func.func @f(%a: tensor<4xf32>) -> tensor<4xf32> { return %a : tensor<4xf32> }",
        ir.Context(),
    )
    arg = module.body.operations[0].regions[0].blocks[0].arguments[0]

    assert isinstance(arg.type, ir.RankedTensorType)
    assert "torch_mlir.dialects.builtin" in sys.modules
