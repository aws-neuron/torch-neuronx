"""Neuron's div follows ATen's result dtype rules.

These checks run the registered function on CPU tensors, so they need no Neuron device.
"""

import torch

from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel
from torch_neuronx.python_ops.torch_mlir.ops.binary import torch_div


def test_inferred_dtype_follows_the_default_dtype():
    kernel = TorchMlirKernel(
        torch_fn=torch_div, op_name="aten::div.Tensor", static_argnames=("rounding_mode",)
    )
    x = torch.arange(1, 5, dtype=torch.int32)
    saved = torch.get_default_dtype()
    try:
        inferred = []
        for default in (torch.float32, torch.float16, torch.float32):
            torch.set_default_dtype(default)
            inferred.append(kernel.infer_output_dtypes(x, x))
    finally:
        torch.set_default_dtype(saved)
    assert inferred == [[torch.float32], [torch.float16], [torch.float32]]
