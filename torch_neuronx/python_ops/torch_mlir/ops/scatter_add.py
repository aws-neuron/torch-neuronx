"""MLIR implementation of scatter_add operations."""

import math

import torch
from torch._prims_common import canonicalize_dim

from torch_neuronx.python_ops.nki_kernels.bound_check import assert_index_in_bounds
from torch_neuronx.utils import skip_op_preconditions

from ... import one_hot_reduce
from ...auto_registration import neuron_op
from ..op_impl import TorchMlirOpImpl
from .indexing import lift_scalar_operands

# fp32 holds every index exactly below 2**24.
_SPLIT_MAX_WIDTH = 1 << 24
# Limit the one-hots and the result to bound the scratch memory and the compile time.
_SPLIT_MAX_ELEMS = 1 << 28
_SPLIT_MAX_OUTPUT = 1 << 26
# With fewer updates, the scatter costs less than the fixed cost of the split form.
_SPLIT_MIN_UPDATES = 1024
_SPLIT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _split_width(width):
    """Width L of the low index part: the power of two at or above sqrt(width).

    Rows wider than 1024 use L >= 128. A smaller L is slower and can fail to compile.
    """
    lo = 1 << max(0, math.ceil(math.log2(math.sqrt(width))))
    return max(lo, 128) if width > 1024 else lo


def _split_pays_off(width, k):
    """Whether k updates per row make the split form clearly faster than the scatter.

    The scatter time grows with k. The split time grows with the width.
    """
    return k >= max(8, width // 512)


def _use_split_one_hot(input, dim, index, src):
    """A float last-dim scatter whose index rows match the input rows, within the limits."""
    if not (
        input.dtype in _SPLIT_DTYPES
        and input.dim() >= 1
        and index.dim() == input.dim()
        and dim in (-1, input.dim() - 1)
        and src.dtype == input.dtype
        and index.shape == src.shape
        and index.shape[:-1] == input.shape[:-1]
        and index.numel() >= _SPLIT_MIN_UPDATES
        and 0 < input.shape[-1] <= _SPLIT_MAX_WIDTH
        and input.numel() <= _SPLIT_MAX_OUTPUT
    ):
        return False
    width, k = input.shape[-1], index.shape[-1]
    lo = _split_width(width)
    # L must divide the width. A slice of the result is slower than the scatter.
    if width % lo or index.numel() * (lo + width // lo) > _SPLIT_MAX_ELEMS:
        return False
    return _split_pays_off(width, k)


def _split_one_hot_scatter_add(input, index, src):
    """Last-dim scatter_add as one matmul of two narrow one-hots.

    With index = hi * L + lo, each row sums to (one_hot(hi) * src)^T @ one_hot(lo).
    """
    width = input.shape[-1]
    lo_width = _split_width(width)
    hi_width = width // lo_width
    col = index.to(torch.float32)
    hi = torch.floor(col * (1.0 / lo_width))
    lo = col - hi * lo_width
    hi_hot = hi.unsqueeze(-1) == torch.arange(hi_width, device=col.device, dtype=torch.float32)
    lo_hot = lo.unsqueeze(-1) == torch.arange(lo_width, device=col.device, dtype=torch.float32)

    nan = torch.isnan(src)
    pos_inf = src == float("inf")
    neg_inf = src == float("-inf")
    # inf * 0 is NaN in a matmul, so +inf and -inf go through 0/1 flags. NaN sets both.
    parts = (
        torch.where(nan | pos_inf | neg_inf, 0, src),
        (pos_inf | nan).to(src.dtype),
        (neg_inf | nan).to(src.dtype),
    )
    lhs = torch.cat([torch.where(hi_hot, part.unsqueeze(-1), 0) for part in parts], dim=-1)
    # Sum in fp32 and round once, like the one-hot sum.
    acc, pos_cnt, neg_cnt = torch.matmul(lhs.transpose(-1, -2).float(), lo_hot.float()).split(
        hi_width, dim=-2
    )
    inf = torch.full_like(acc, float("inf"))
    # Both flags give inf - inf = NaN.
    acc = acc + (torch.where(pos_cnt > 0, inf, 0.0) - torch.where(neg_cnt > 0, inf, 0.0))
    return (input.float() + acc.flatten(-2)).to(input.dtype)


def _scatter_add_fn(input, dim, index, src, *, out=None):
    # out is excluded from tracing - handled by output_params in base class
    # A one-hot sum is much faster than a StableHLO scatter into a short dim.
    form = one_hot_reduce.plan(input, dim, index, src)
    if form in one_hot_reduce.IMPLEMENTED:
        return one_hot_reduce.apply(form, input, index, src)
    # A wide last dim with many updates takes the split one-hot. A long 1-D one plans as VECTOR.
    split_forms = (one_hot_reduce.Form.SPLIT, one_hot_reduce.Form.VECTOR)
    if form in split_forms and _use_split_one_hot(input, dim, index, src):
        if not skip_op_preconditions():
            index = assert_index_in_bounds(index, input.shape[-1])
        return _split_one_hot_scatter_add(input, index, src)
    # The result follows the input rank.
    (input1, index1, src1), lifted = lift_scalar_operands(input, index, src)
    if lifted:
        canonicalize_dim(1, dim)  # ATen treats the 0-d operands as rank 1
        if src1.numel() < index1.numel():
            src1 = src1.expand(index1.shape)
        result = torch.scatter_add(input1, 0, index1, src1)
        return result.reshape(()) if input.dim() == 0 else result
    return torch.scatter_add(input, dim, index, src)


@neuron_op("aten::scatter_add", priority=40)
class ScatterAddMLIRImpl(TorchMlirOpImpl):
    """Implement MLIR scatter-add operation variants.

    Args:
        op_variant (str, optional): ATen scatter-add variant. Defaults to ``"scatter_add"``.
    """

    def __init__(self, op_variant="scatter_add"):
        if op_variant == "scatter_add_":
            aten_op_name = "aten::scatter_add_"
            output_params = None
        elif op_variant == "scatter_add.out":
            aten_op_name = "aten::scatter_add.out"
            output_params = ("out",)
        else:
            aten_op_name = "aten::scatter_add"
            output_params = None

        super().__init__(
            aten_op_name=aten_op_name,
            torch_fn=_scatter_add_fn,
            output_params=output_params,
            static_argnums=(1,),
        )
        self.op_variant = op_variant

    def can_handle(self, input, dim, index, src, out=None) -> bool:
        """Check whether MLIR can handle the scatter-add arguments.

        Args:
            input (torch.Tensor): Destination tensor to scatter into.
            dim (int): Dimension along which to scatter.
            index (torch.Tensor): Indices for the scatter operation.
            src (torch.Tensor): Values to add.
            out (torch.Tensor, optional): Unused output tensor. Defaults to ``None``.

        Returns:
            bool: ``True`` when MLIR ATen ops are enabled and ``input``, ``index``,
                and ``src`` use a Neuron device.
        """
        from torch_neuronx.utils import use_mlir_aten_ops

        return (
            use_mlir_aten_ops()
            and input.device.type == "neuron"
            and index.device.type == "neuron"
            and src.device.type == "neuron"
        )

    def execute(self, *args, **kwargs):
        """Execute the configured scatter-add variant.

        Args:
            *args (Any): Positional scatter-add arguments.
            **kwargs (Any): Keyword scatter-add arguments.

        Returns:
            ExecutionResult: The execution result, with in-place variants copied into the input.

        Note:
            The in-place variant mutates the first positional tensor on successful execution.
        """
        if self.op_variant == "scatter_add_":
            result = super().execute(*args, **kwargs)
            if result.success:
                args[0].copy_(result.output)
                from ...base import ExecutionResult

                return ExecutionResult(success=True, output=args[0])
            return result
        return super().execute(*args, **kwargs)


@neuron_op("aten::scatter_add_", priority=40)
class ScatterAddInplaceMLIRImpl(ScatterAddMLIRImpl):
    """Implement the in-place MLIR scatter-add operation."""

    def __init__(self):
        super().__init__("scatter_add_")


class ScatterAddOutMLIRImpl(ScatterAddMLIRImpl):
    """Implement the output-tensor MLIR scatter-add operation."""

    def __init__(self):
        super().__init__("scatter_add.out")
