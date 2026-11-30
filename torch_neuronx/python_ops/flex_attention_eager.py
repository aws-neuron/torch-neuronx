"""Eager flex_attention calls with a document-causal mask on the varlen attention kernels.

An eager ``flex_attention`` call (no ``torch.compile``) runs the flex_attention operator on its
inputs. For Neuron tensors, the forward and the backward offer the call to the kernels first. A
call that they decline runs PyTorch's default implementation. ``torch.compile`` with the Neuron
backend does not run these implementations; ``FlexAttentionDocumentRoute`` handles its graphs.
"""

import logging

from torch._C import DispatchKey
from torch._higher_order_ops.flex_attention import flex_attention, flex_attention_backward

from torch_neuronx.python_ops.nki_kernels import _flex_document_route as _route

logger = logging.getLogger(__name__)


def register():
    """Register the Neuron implementations of flex_attention and its backward."""
    ops = (flex_attention, flex_attention_backward)
    if any(DispatchKey.PrivateUse1 in op.py_kernels for op in ops):
        return
    defaults = [op.py_kernels.get(DispatchKey.CompositeExplicitAutograd) for op in ops]
    if None in defaults:
        logger.warning(
            "PyTorch has no CompositeExplicitAutograd kernel for flex_attention. Eager "
            "flex_attention calls on Neuron tensors keep the PyTorch path."
        )
        return
    forward_default, backward_default = defaults

    @flex_attention.py_impl(DispatchKey.PrivateUse1)
    def flex_attention_neuron(*args, **kwargs):
        result = _route.eager_forward(*args, **kwargs)
        return forward_default(*args, **kwargs) if result is None else result

    @flex_attention_backward.py_impl(DispatchKey.PrivateUse1)
    def flex_attention_backward_neuron(*args, **kwargs):
        result = _route.eager_backward(*args, **kwargs)
        return backward_default(*args, **kwargs) if result is None else result
