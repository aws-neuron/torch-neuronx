"""
Shared utility functions for FX graph passes.
"""

import copy
import logging

import torch
import torch.fx as fx
from torch._subclasses.fake_tensor import FakeTensorMode

logger = logging.getLogger(__name__)


def _add_metadata_to_node(
    node: torch.fx.Node, shape, dtype, fake_mode: FakeTensorMode | None = None
) -> torch.fx.Node:
    """Add metadata to a node for torch-mlir compatibility.

    Pass ``fake_mode`` to use one mode for many nodes. Each new FakeTensorMode records
    the full Python stack, which is slow inside a deep torch.compile stack.
    """
    if not hasattr(node, "meta"):
        node.meta = {}
    with fake_mode if fake_mode is not None else FakeTensorMode():
        node.meta["val"] = torch.empty(shape, dtype=dtype)
    return node


def _is_non_cpu_device(value) -> bool:
    """Return True iff ``value`` is a device specifier referring to a non-CPU
    device.
    """
    if isinstance(value, torch.device):
        return value.type != "cpu"
    if isinstance(value, str):
        return "cpu" not in value
    return False


def replace_device_with_cpu(gm: fx.GraphModule) -> fx.GraphModule:
    """Replace device-like FX call arguments with CPU devices.

    Args:
        gm (fx.GraphModule): Graph module to inspect.

    Returns:
        fx.GraphModule: Original module when no rewrite is needed; otherwise a
            module built from a copied graph. On call-function and call-method nodes,
            positional non-CPU ``torch.device`` values and strings without ``"cpu"``,
            plus such values in the ``device`` keyword, are rewritten to CPU.

    Note:
        The input graph module is not mutated. This supports host-side replay
        when tracing baked a non-CPU device literal into a submodule.
    """
    new_graph = copy.deepcopy(gm.graph)
    modified = False
    for node in new_graph.nodes:
        if node.op not in ("call_function", "call_method"):
            continue

        if "device" in node.kwargs and _is_non_cpu_device(node.kwargs["device"]):
            new_kwargs = dict(node.kwargs)
            new_kwargs["device"] = torch.device("cpu")
            node.kwargs = new_kwargs
            modified = True

        new_args = None
        for i, a in enumerate(node.args):
            if _is_non_cpu_device(a):
                if new_args is None:
                    new_args = list(node.args)
                new_args[i] = torch.device("cpu")
        if new_args is not None:
            node.args = tuple(new_args)
            modified = True

    if not modified:
        return gm

    new_graph.lint()
    return fx.GraphModule(gm, new_graph)
