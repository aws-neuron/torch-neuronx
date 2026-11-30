"""
FX pass to remove unused opaque placeholder inputs.

Dynamo can pass a Python object to the graph that no op of the graph uses. Examples are
the ``BackwardState`` of a tensor hook and a script object whose members are constant.
Torch-MLIR cannot import such a value. The pass removes each unused opaque placeholder and
records an input REMOVE mutation, so that the executor drops the value at run time.
"""

import logging

import torch
from torch._library.fake_class_registry import FakeScriptObject
from torch.fx.experimental._backward_state import BackwardState
from torch.fx.passes.infra.pass_base import PassResult

from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import IOMutation, MutationKind
from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPass

logger = logging.getLogger(__name__)

_OPAQUE_TYPES = (FakeScriptObject, BackwardState)


class RemoveUnusedOpaqueInputs(NeuronFXPass):
    """Remove the opaque placeholders that have no users from an FX graph."""

    runs_on_region_bodies = False  # Changes the graph inputs.

    def call(self, gm: torch.fx.GraphModule) -> PassResult:
        """Remove unused opaque placeholders and record the removed input indices.

        Args:
            gm (torch.fx.GraphModule): FX graph module to update in place.

        Returns:
            PassResult: Graph module and whether a placeholder was removed.
        """
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        removed = [
            (i, node)
            for i, node in enumerate(placeholders)
            if not node.users and isinstance(node.meta.get("val"), _OPAQUE_TYPES)
        ]
        if not removed:
            return PassResult(gm, False)

        for i, node in removed:
            logger.debug(f"Removing unused opaque input {node.name} at placeholder index {i}")
            gm.graph.erase_node(node)
        gm.recompile()

        if self.state is not None:
            self.state.add_pass_mutations(
                pass_name="RemoveUnusedOpaqueInputs",
                input_mutations=[
                    IOMutation(
                        kind=MutationKind.REMOVE,
                        indices=[i for i, _ in removed],
                        pass_name="RemoveUnusedOpaqueInputs",
                    )
                ],
            )
        return PassResult(gm, True)


__all__ = ["RemoveUnusedOpaqueInputs"]
