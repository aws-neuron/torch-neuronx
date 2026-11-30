"""Embedding operations."""

import torch

from torch_neuronx.python_ops.nki_kernels.bound_check import assert_index_in_bounds

from ..operation_registry import Preprocessing, register_aten


def _validate_one_hot(x, num_classes=-1):
    """Validate one_hot dtypes on raw args."""
    if x.dtype != torch.int64:
        raise RuntimeError(
            f"one_hot is only applicable to index tensor of dtype int64, got {x.dtype}"
        )


def _one_hot_error_handler(ctx):
    """Raise one_hot's exact class-value exception on an OOB device fault (see
    op_error_handlers.py). The compute captures (x, num_classes) positionally,
    so x is ctx.tensor(0). Negative values report first, matching the eager
    check order."""
    x = ctx.tensor(0)
    if int(torch.min(x)) < 0:
        raise RuntimeError("Class values must be non-negative.")
    raise RuntimeError("Class values must be smaller than num_classes.")


@register_aten(
    ["aten::one_hot"],
    static_argnums=(1,),
    # num_classes = max(x) + 1 (when -1) is value-derived, so it cannot be cached.
    preprocessing=Preprocessing.VALUE_DEPENDENT,
    validate_static_inputs=_validate_one_hot,
    error_handler=_one_hot_error_handler,
)
def torch_one_hot(x, num_classes=-1):
    """Prepare one-hot lowering and infer the class count when requested.

    Args:
        x (torch.Tensor): ``torch.int64`` class-index tensor.
        num_classes (int, optional): Number of classes, or a negative value to infer it.
            Defaults to ``-1``.

    Returns:
        tuple: Compute function, positional arguments, and keyword arguments.

    Raises:
        RuntimeError: If ``x`` is not ``torch.int64`` or inference receives an empty tensor.

    Note:
        A negative ``num_classes`` reads the maximum index on the host to derive the output shape.
    """

    def torch_one_hot_fn(x, num_classes):
        # Create output tensor with zeros
        """Construct one-hot encodings by scattering integer indices.

        Args:
            x (torch.Tensor): Integer class-index tensor.
            num_classes (int): Number of classes in the output.

        Returns:
            torch.Tensor: ``torch.int64`` one-hot encodings with a trailing class dimension.

        Raises:
            RuntimeError: If a class index is negative or not less than
                ``num_classes``.
        """
        output_shape = [*list(x.shape), num_classes]
        result = torch.zeros(output_shape, dtype=torch.int64, device=x.device)

        # Flatten input for scatter operation
        x_flat = x.flatten()

        # In-graph bounds check (no host sync): class values must be in
        # [0, num_classes). The checked index feeds the scatter (survives DCE)
        # and faults on an out-of-range class value; _one_hot_error_handler then
        # surfaces the exact message.
        x_flat = assert_index_in_bounds(x_flat, num_classes, lo=0)

        # Reshape result for scatter and then reshape back
        result_flat = result.view(-1, num_classes)
        result_flat = torch.scatter(result_flat, 1, x_flat.unsqueeze(1), 1)

        return result_flat.view(output_shape)

    # num_classes = max(x) + 1 (when -1) sets the output shape, so a host read is
    # unavoidable here; the value *bounds* check itself is done in-graph above.
    if num_classes < 0:
        num_classes = int(torch.max(x)) + 1

    return torch_one_hot_fn, (x, num_classes), {}


def _validate_embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
    out0=None,
    out1=None,
    out2=None,
    out3=None,
):
    """Match aten's shape and bounds checks on the raw inputs."""
    if weight.dim() != 2:
        raise RuntimeError(
            f"weight has to be a 2D Tensor, but got Tensor of dimension {weight.dim()}"
        )
    if indices.dim() != 1:
        raise RuntimeError(
            f"input has to be a 1D or 2D Tensor, but got Tensor of dimension {indices.dim()}"
        )
    if offsets.dim() != 1:
        raise RuntimeError(
            f"offsets has to be a 1D Tensor, but got Tensor of dimension {offsets.dim()}"
        )
    if indices.numel() > 0:
        num_embeddings = weight.shape[0]
        idx_min = int(indices.min())
        idx_max = int(indices.max())
        if idx_min < 0 or idx_max >= num_embeddings:
            raise RuntimeError(
                f"Expected idx >= 0 && idx < num_embeddings ({num_embeddings}), "
                f"but got idx range [{idx_min}, {idx_max}]"
            )


@register_aten(
    ["aten::_embedding_bag", "aten::_embedding_bag.out"],
    output_params=("out0", "out1", "out2", "out3"),
    static_argnums=(3, 4, 5, 7, 8),
    validate_static_inputs=_validate_embedding_bag,
)
def torch__embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
    out0=None,
    out1=None,
    out2=None,
    out3=None,
):
    return torch.ops.aten._embedding_bag.default(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )


@register_aten(
    ["aten::_embedding_bag_forward_only", "aten::_embedding_bag_forward_only.out"],
    output_params=("out0", "out1", "out2", "out3"),
    static_argnums=(3, 4, 5, 7, 8),
    validate_static_inputs=_validate_embedding_bag,
)
def torch__embedding_bag_forward_only(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
    out0=None,
    out1=None,
    out2=None,
    out3=None,
):
    return torch.ops.aten._embedding_bag_forward_only.default(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )


@register_aten(
    ["aten::_embedding_bag_backward"],
    static_argnums=(6, 7, 8, 9, 11),
)
def torch__embedding_bag_backward(
    grad,
    indices,
    offsets,
    offset2bag,
    bag_size,
    maximum_indices,
    num_weights,
    scale_grad_by_freq,
    mode,
    sparse,
    per_sample_weights=None,
    padding_idx=-1,
):
    return torch.ops.aten._embedding_bag_backward.default(
        grad,
        indices,
        offsets,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        padding_idx,
    )


@register_aten(
    [
        "aten::_embedding_bag_per_sample_weights_backward",
        "aten::_embedding_bag_per_sample_weights_backward.out",
    ],
    static_argnums=(5, 6),
)
def torch__embedding_bag_per_sample_weights_backward(
    grad,
    weight,
    indices,
    offsets,
    offset2bag,
    mode,
    padding_idx=-1,
    out=None,
):
    return torch.ops.aten._embedding_bag_per_sample_weights_backward.default(
        grad, weight, indices, offsets, offset2bag, mode, padding_idx
    )
