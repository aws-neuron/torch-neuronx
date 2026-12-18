"""Linear algebra operations."""

import torch

from torch_neuronx import _quantized_matmul as quantized_matmul
from torch_neuronx.dtype_utils import (
    torch_dtype_to_scalar_type_name,
    torch_dtype_to_type_meta_name,
)
from torch_neuronx.python_ops.scaled_mm import tensorwise_rowwise_declined

from ..operation_registry import logical_arg_dtype, register_aten


def _meta_name(dtype):
    """TypeMeta spelling for an out= dtype message, falling back to the dtype."""
    return torch_dtype_to_type_meta_name(dtype) or dtype


def _scalar_name(dtype):
    """ScalarType spelling for an operand dtype message, falling back to the dtype."""
    return torch_dtype_to_scalar_type_name(dtype) or dtype


def _validate_matmul_out(x, *args, out=None, out_dtype=None, **kwargs):
    """Exact-dtype out= check for the matmul family (CPU structured-kernel rule).

    CPU's structured matmul kernels (mm, bmm, mv, dot, addmm, addmv) require
    the out= tensor to have exactly the result dtype. The result dtype equals
    the input dtype for both float and integer matmul (integer matmul preserves
    the integer type, not promoting to float).

    The dtype_out overload has an explicit out_dtype argument. The C++ dispatcher
    passes it as a positional arg; the Python caller may pass it as a kwarg.
    Either way, if an explicit output dtype is given, skip the check — the result
    is cast to that dtype before writing to out=.
    """
    out_tensor = out[0] if isinstance(out, tuple | list) else out
    if out_tensor is None or not isinstance(out_tensor, torch.Tensor):
        return
    # out_dtype from kwarg path (Python direct call)
    if out_dtype is not None:
        return
    # out_dtype from positional path (C++ dispatcher for .dtype_out overload)
    if any(isinstance(a, torch.dtype) for a in args):
        return
    if out_tensor.dtype != x.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {_meta_name(x.dtype)}, "
            f"but got {_meta_name(out_tensor.dtype)} instead"
        )


def _reject_mm_dtype_mismatch(m1, m2) -> None:
    """Reject mm-family operands with mismatched dtypes, matching CPU.

    Neuron accepts a mixed-precision matmul at the op level and defers it to
    Torch-MLIR, which then fails to legalize with an unclear message. CPU
    rejects it up front. Raise the same message so the cause is clear.
    """
    if m1.dtype != m2.dtype:
        raise RuntimeError(
            f"expected m1 and m2 to have the same dtype, but got: "
            f"{_meta_name(m1.dtype)} != {_meta_name(m2.dtype)}"
        )


def _reject_mm_inputs(mat1, mat2, out=None) -> None:
    """Reject what CPU's mm rejects, in CPU's order: ranks, then dtypes."""
    if mat1.dim() != 2:
        raise RuntimeError("self must be a matrix")
    if mat2.dim() != 2:
        raise RuntimeError("mat2 must be a matrix")
    _reject_mm_dtype_mismatch(mat1, mat2)


def _reject_bmm_inputs(batch1, batch2, out=None) -> None:
    """Reject what CPU's bmm rejects, in CPU's order: ranks, then dtypes."""
    if batch1.dim() != 3:
        raise RuntimeError("batch1 must be a 3D tensor")
    if batch2.dim() != 3:
        raise RuntimeError("batch2 must be a 3D tensor")
    _reject_bmm_dtype_mismatch(batch1, batch2)


def _reject_bmm_dtype_mismatch(batch1, batch2) -> None:
    """Reject bmm operands with mismatched dtypes, matching CPU."""
    if batch1.dtype != batch2.dtype:
        raise RuntimeError(
            f"expected scalar type {_scalar_name(batch1.dtype)} "
            f"but found {_scalar_name(batch2.dtype)}"
        )


def _input_validator(reject):
    """Build a ``validate_static_inputs`` hook that rejects bad operands with CPU's
    message for the op.

    CPU rejects them before any kernel runs; torch-mlir does not, so the
    lowering would fail inside legalization. The hook runs on the original
    (pre-downcast) args, so a float64/float32 mix is caught too, which a check
    in the body cannot see after the downcast. The ``.dtype`` overloads have no
    CPU kernel; they take the same check, so a mismatch raises for every dtype
    pair (CUDA rejects mixed inputs there too).
    """

    def validate(*args, out_dtype=None, out=None, **kwargs):
        reject(*[a for a in args if isinstance(a, torch.Tensor)], out=out)
        _validate_matmul_out(*args, out_dtype=out_dtype, out=out, **kwargs)

    return validate


def _reject_dot_inputs(tensor1, tensor2, out=None) -> None:
    """Reject what CPU's dot rejects, in CPU's order: ranks, then dtypes."""
    if tensor1.dim() != 1 or tensor2.dim() != 1:
        raise RuntimeError(
            f"1D tensors expected, but got {tensor1.dim()}D and {tensor2.dim()}D tensors"
        )
    if tensor1.dtype != tensor2.dtype:
        raise RuntimeError(
            f"dot : expected both vectors to have same dtype, but found "
            f"{_scalar_name(tensor1.dtype)} and {_scalar_name(tensor2.dtype)}"
        )


def _reject_addmv_inputs(self_, mat, vec, out=None) -> None:
    """Reject what CPU's addmv rejects, in CPU's order: ranks, then dtypes."""
    _check_addmv(self_.dim(), self_.dtype, mat, vec)


def _check_addmv(self_dim, self_dtype, mat, vec) -> None:
    if mat.dim() != 2 or vec.dim() != 1 or self_dim > 1:
        raise RuntimeError(
            f"vector + matrix @ vector expected, got {self_dim}, {mat.dim()}, {vec.dim()}"
        )
    if not (self_dtype == mat.dtype == vec.dtype):
        raise RuntimeError(
            f"addmv input tensors must have the same dtype, but got "
            f"{_scalar_name(self_dtype)}, {_scalar_name(mat.dtype)}, and "
            f"{_scalar_name(vec.dtype)}"
        )


def _reject_mv_inputs(mat, vec, out=None) -> None:
    """CPU's mv runs addmv with a ``self`` of rank 1 or less: the out tensor when it
    has rank 1 or less and 1 or ``mat.size(0)`` elements, otherwise a 1-D tensor with
    vec's dtype. The messages report that tensor's rank and list its dtype first."""
    if (
        isinstance(out, torch.Tensor)
        and out.dim() <= 1
        and mat.dim() >= 1
        and out.numel() in (1, mat.size(0))
    ):
        _check_addmv(out.dim(), out.dtype, mat, vec)
    else:
        _check_addmv(1, vec.dtype, mat, vec)


@register_aten(
    ["aten::dot", "aten::dot.out"],
    validate_static_inputs=_input_validator(_reject_dot_inputs),
)
def torch_dot(tensor1, tensor2, out=None):
    """Compute the dot product of two one-dimensional tensors.

    Args:
        tensor1 (torch.Tensor): First input tensor.
        tensor2 (torch.Tensor): Second input tensor.
        out (torch.Tensor, optional): Dispatch destination validated but unused here. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Scalar dot product.

    Raises:
        RuntimeError: If the inputs are incompatible one-dimensional tensors or ``out`` has the
            wrong dtype.
    """
    return torch.dot(tensor1, tensor2)


@register_aten(
    ["aten::mv", "aten::mv.out"],
    validate_static_inputs=_input_validator(_reject_mv_inputs),
)
def torch_mv(mat, vec, out=None):
    """Multiply a matrix by a vector.

    Args:
        mat (torch.Tensor): Matrix input.
        vec (torch.Tensor): Vector input.
        out (torch.Tensor, optional): Dispatch destination validated but unused here. Defaults to
            ``None``.

    Returns:
        torch.Tensor: Matrix-vector product.

    Raises:
        NotImplementedError: If either operand has ``bool`` dtype.
        RuntimeError: If operand ranks, dimensions, or dtypes are incompatible, or ``out`` has the
            wrong dtype.
    """
    _reject_bool_matmul("mv", mat, vec)
    return torch.mv(mat, vec)


@register_aten(
    ["aten::mm", "aten::mm.out", "aten::mm.dtype_out", "aten::mm.dtype"],
    static_argnames=("out_dtype",),
    validate_static_inputs=_input_validator(_reject_mm_inputs),
)
def torch_mm(mat1, mat2, out_dtype=None, out=None):
    """Multiply two matrices.

    Args:
        mat1 (torch.Tensor): First matrix.
        mat2 (torch.Tensor): Second matrix.
        out_dtype (torch.dtype, optional): Dtype to cast the matrix product to.
            Defaults to ``None``.
        out (torch.Tensor, optional): Output buffer validated by registration but not
            forwarded by this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: Matrix product, cast to ``out_dtype`` when provided.

    Raises:
        NotImplementedError: If either operand has ``bool`` dtype.
        RuntimeError: If operand dtypes, ranks, or dimensions are incompatible, or ``out`` has
            the wrong dtype.
    """
    _reject_bool_matmul("mm", mat1, mat2)
    result = torch.mm(mat1, mat2)
    return result if out_dtype is None else result.to(out_dtype)


@register_aten(
    ["aten::_scaled_mm", "aten::_scaled_mm.out"],
    static_argnames=("out_dtype", "use_fast_accum"),
    output_params=("out",),
)
def torch_scaled_mm(
    mat1,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    out=None,
):
    """Eager fp8 scaled matrix multiply, through the compile decomposition.

    ``_scaled_mm_decomp`` routes by the scale dtype (imported lazily to avoid an import cycle):
    float32 scales go to the tensorwise/rowwise decomposition, and two float8_e8m0fnu scales go
    to the MXFP8 ``neuron::mxfp8_scaled_mm`` op. A declined configuration returns
    ``NotImplemented``. The eager ``register_aten`` path has no NotImplemented-means-fallback
    contract, so we raise ``NotImplementedError``.

    Args:
        mat1 (torch.Tensor): Left fp8 matrix (the schema's ``self``).
        mat2 (torch.Tensor): Right fp8 matrix.
        scale_a (torch.Tensor): Float32 tensorwise or rowwise scale, or float8_e8m0fnu MXFP8
            block scale, for ``mat1``.
        scale_b (torch.Tensor): Scale for ``mat2``, of the same kind as ``scale_a``.
        bias (torch.Tensor, optional): Bias of shape ``[N]`` or ``[1, N]``. Defaults to ``None``.
        scale_result (torch.Tensor, optional): Float32 requantize scale. Defaults to ``None``.
        out_dtype (torch.dtype, optional): Output dtype. Defaults to ``None`` (the input dtype).
        use_fast_accum (bool, optional): Ignored on Neuron, so the result is identical to
            ``use_fast_accum=False``; a one-time warning says so. Defaults to ``False``.
        out (torch.Tensor, optional): Output buffer validated by registration but not forwarded.
            Defaults to ``None``.

    Returns:
        torch.Tensor: The scaled matrix product cast to ``out_dtype``.

    Raises:
        NotImplementedError: If the configuration is not supported on Neuron.
        RuntimeError: If the operand shapes, scale, or bias are invalid (via ``torch._check``).
    """
    from torch_neuronx.neuron_dynamo_backend.decompositions import _scaled_mm_decomp

    result = _scaled_mm_decomp(
        mat1, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum
    )
    if result is NotImplemented:
        raise tensorwise_rowwise_declined("torch._scaled_mm")
    return result


@register_aten(
    ["aten::bmm", "aten::bmm.out", "aten::bmm.dtype_out", "aten::bmm.dtype"],
    static_argnames=("out_dtype",),
    validate_static_inputs=_input_validator(_reject_bmm_inputs),
)
def torch_bmm(batch1, batch2, out_dtype=None, out=None):
    """Multiply corresponding matrices in two batches.

    Args:
        batch1 (torch.Tensor): First batch of matrices.
        batch2 (torch.Tensor): Second batch of matrices.
        out_dtype (torch.dtype, optional): Dtype to cast the batch product to. Defaults to ``None``.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        torch.Tensor: Batch matrix product, cast to ``out_dtype`` when provided.

    Raises:
        NotImplementedError: If either operand has ``bool`` dtype.
        RuntimeError: If the operand ranks, batch sizes, or dimensions are incompatible.
    """
    _reject_bool_matmul("bmm", batch1, batch2)
    result = torch.bmm(batch1, batch2)
    return result if out_dtype is None else result.to(out_dtype)


def _reject_bool_matmul(op_name: str, *tensors: object) -> None:
    """Raise if any tensor operand has dtype bool.

    CPU refuses bool for all matmul-family ops. Neuron lowers them without
    error, so without this guard ``test_dtypes_*`` reports bool as a working
    dtype and fails with "dtypes worked in forward but are not listed by the
    OpInfo: {torch.bool}".
    """
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.dtype is torch.bool:
            raise NotImplementedError(f"\"{op_name}\" not implemented for 'Bool'")


def _reject_addmm_dtype_mismatch(self_, mat1, mat2, out_dtype=None) -> None:
    """Reject addmm operands with mismatched dtypes, matching CPU.

    CPU checks ``self`` against ``mat2`` first, then ``mat1`` against ``mat2``.
    Keep that order so the message names the same operand pair CPU does.

    The ``.dtype`` overloads also accept a ``self`` of ``out_dtype``, for example a float32
    ``self`` with bfloat16 ``mat1`` and ``mat2`` to accumulate a weight gradient in float32.
    """
    if self_.dtype != mat2.dtype and self_.dtype != out_dtype:
        raise RuntimeError(
            f"self and mat2 must have the same dtype, but got "
            f"{_scalar_name(self_.dtype)} and {_scalar_name(mat2.dtype)}"
        )
    if mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"mat1 and mat2 must have the same dtype, but got "
            f"{_scalar_name(mat1.dtype)} and {_scalar_name(mat2.dtype)}"
        )


def _validate_addmm_inputs(*args, out_dtype=None, out=None, **kwargs):
    """Reject mismatched addmm operand dtypes, and an ``out=`` dtype other than the result."""
    self_, mat1, mat2 = [a for a in args if isinstance(a, torch.Tensor)][:3]
    if out_dtype is None:
        # The C++ dispatcher passes the .dtype_out overload's out_dtype positionally.
        out_dtype = next((a for a in args if isinstance(a, torch.dtype)), None)
    _reject_addmm_dtype_mismatch(self_, mat1, mat2, out_dtype)
    if out_dtype is not None:
        _check_out_dtype(out_dtype, out)
    _validate_matmul_out(*args, out_dtype=out_dtype, out=out, **kwargs)


def _check_out_dtype(expected, out):
    """Reject an ``out=`` tensor whose dtype is not exactly the result dtype.

    The Neuron dispatch path copies the result into ``out=`` unconditionally, so
    without this guard an fp32 result silently casts into an int64 ``out=``
    instead of raising — the divergence OpInfo's ``test_out`` case 4 checks.

    The matmul family requires an **exact** dtype match rather than the
    ``at::canCast`` rule that ``TensorIterator`` ops (add/mul/cosh) use: CPU
    accepts ``torch.add(fp32, fp32, out=fp64)`` but rejects
    ``torch.baddbmm(fp32, fp32, fp32, out=fp64)``, because the structured
    kernel's ``resize_out`` compares dtypes for equality. A shared canCast
    guard would therefore be wrong here.
    """
    if isinstance(out, torch.Tensor) and out.dtype is not expected:
        raise RuntimeError(
            f"Expected out tensor to have dtype {_meta_name(expected)}, "
            f"but got {_meta_name(out.dtype)} instead"
        )


def _validate_baddbmm(input, batch1, batch2, *_args, out=None, **_kwargs):
    """Guard bool operands and the ``out=`` dtype for ``baddbmm``/``.out``."""
    _reject_bool_matmul("baddbmm", input, batch1, batch2)
    operands = [t for t in (input, batch1, batch2) if isinstance(t, torch.Tensor)]
    if len({t.dtype for t in operands}) != 1:
        # CPU rejects mismatched operand dtypes ("Input dtypes must be the
        # same, got: ...") *before* it looks at out=, so leave the message to
        # torch.baddbmm rather than reporting a misleading out= mismatch.
        return
    # All operands share one dtype, so that dtype is also the result dtype
    # (torch.result_type over equal dtypes is the identity).
    _check_out_dtype(operands[0].dtype, out)


def _validate_baddbmm_dtype(input, batch1, batch2, out_dtype=None, *_args, out=None, **_kwargs):
    """Same guards for ``.dtype``/``.dtype_out``, whose result dtype is ``out_dtype``."""
    _reject_bool_matmul("baddbmm", input, batch1, batch2)
    if isinstance(out_dtype, torch.dtype):
        _check_out_dtype(out_dtype, out)


@register_aten(
    ["aten::baddbmm", "aten::baddbmm.out"],
    static_argnames=("beta", "alpha"),
    validate_static_inputs=_validate_baddbmm,
)
def torch_baddbmm(input, batch1, batch2, beta=1, alpha=1, out=None):
    """Add a scaled input to a scaled batch matrix product.

    Args:
        input (torch.Tensor): Tensor broadcast over the batch matrix product.
        batch1 (torch.Tensor): First batch of matrices.
        batch2 (torch.Tensor): Second batch of matrices.
        beta (number, optional): Scale applied to ``input``. Defaults to ``1``.
        alpha (number, optional): Scale applied to the batch matrix product. Defaults to ``1``.
        out (torch.Tensor, optional): Output tensor for the ``.out`` overload. Defaults to ``None``.

    Returns:
        torch.Tensor: ``beta * input + alpha * (batch1 @ batch2)``.

    Raises:
        NotImplementedError: If any operand has ``bool`` dtype.
        RuntimeError: If native validation fails or ``out`` has the wrong dtype.

    Note:
        Native validation preserves exact CPU rank, shape, and broadcast errors.
        Static scales avoid scalar extraction; each pair compiles a cached NEFF.
    """
    return torch.baddbmm(input, batch1, batch2, beta=beta, alpha=alpha)


@register_aten(
    ["aten::baddbmm.dtype", "aten::baddbmm.dtype_out"],
    static_argnums=(3,),
    static_argnames=("out_dtype", "beta", "alpha"),
    validate_static_inputs=_validate_baddbmm_dtype,
)
def torch_baddbmm_dtype(input, batch1, batch2, out_dtype, beta=1, alpha=1, out=None):
    """Add a scaled input to a batch matrix product in an explicit dtype.

    Args:
        input (torch.Tensor): Tensor broadcast over the batch matrix product.
        batch1 (torch.Tensor): First batch of matrices.
        batch2 (torch.Tensor): Second batch of matrices.
        out_dtype (torch.dtype): Positional accumulation and output dtype.
        beta (number, optional): Scale applied to ``input``. Defaults to ``1``.
        alpha (number, optional): Scale applied to the batch matrix product. Defaults to ``1``.
        out (torch.Tensor, optional): Output tensor for ``.dtype_out``. Defaults to ``None``.

    Returns:
        torch.Tensor: Scaled addition accumulated in ``out_dtype``.

    Raises:
        NotImplementedError: If any operand has ``bool`` dtype.
        RuntimeError: If native shape validation fails or ``out`` does not have ``out_dtype``.

    Note:
        This overload has no PyTorch 2.12 CPU fallback; operands are cast before matmul.
    """
    # Cast the operands, not the result: the matmul accumulates in out_dtype.
    if out_dtype is not None:
        input = input.to(out_dtype) if input.dtype != out_dtype else input
        batch1 = batch1.to(out_dtype) if batch1.dtype != out_dtype else batch1
        batch2 = batch2.to(out_dtype) if batch2.dtype != out_dtype else batch2
    return torch.baddbmm(input, batch1, batch2, beta=beta, alpha=alpha)


@register_aten(
    ["aten::addmm", "aten::addmm.out", "aten::addmm.dtype_out", "aten::addmm.dtype"],
    static_argnames=("beta", "alpha", "out_dtype"),
    validate_static_inputs=_validate_addmm_inputs,
)
def torch_addmm(input, mat1, mat2, out_dtype=None, beta=1, alpha=1, out=None):
    """Add a scaled input to a scaled matrix product.

    Args:
        input (torch.Tensor): Tensor broadcast over the matrix product.
        mat1 (torch.Tensor): First matrix.
        mat2 (torch.Tensor): Second matrix.
        out_dtype (torch.dtype, optional): Dtype to cast the result to. Defaults to ``None``.
        beta (number, optional): Scale applied to ``input``. Defaults to ``1``.
        alpha (number, optional): Scale applied to the matrix product. Defaults to ``1``.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        torch.Tensor: ``beta * input + alpha * (mat1 @ mat2)``.

    Raises:
        NotImplementedError: If any operand has ``bool`` dtype.
        RuntimeError: If matrix ranks or shapes are invalid, or ``input`` cannot broadcast.
    """
    _reject_bool_matmul("addmm", input, mat1, mat2)
    # Validate that mat1 and mat2 are 2D tensors
    if mat1.dim() != 2:
        raise RuntimeError(f"Expected 2D tensor for mat1, got {mat1.dim()}D")
    if mat2.dim() != 2:
        raise RuntimeError(f"Expected 2D tensor for mat2, got {mat2.dim()}D")

    # Check matrix dimension compatibility
    if mat1.size(1) != mat2.size(0):
        raise RuntimeError(
            f"mat1 and mat2 shapes cannot be multiplied "
            f"({mat1.size(0)}x{mat1.size(1)} and {mat2.size(0)}x{mat2.size(1)})"
        )

    # Check that input is broadcastable to result shape
    result_shape = (mat1.size(0), mat2.size(1))

    # Try PyTorch's broadcasting rules
    torch.broadcast_shapes(input.shape, result_shape)

    if mat1.dtype in (torch.bfloat16, torch.float16):
        # A low-precision add of the scaled terms rounds up to 4 times. The matmul keeps its
        # low-precision inputs and only writes a float32 result.
        result = alpha * torch.mm(mat1, mat2, out_dtype=torch.float32)
        if beta != 0:
            result = result + beta * input.float()
        return result.to(out_dtype or input.dtype)
    result = torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    return result if out_dtype is None else result.to(out_dtype)


@register_aten(
    ["aten::addmv", "aten::addmv_", "aten::addmv.out"],
    static_argnames=(
        "beta",
        "alpha",
    ),
    validate_static_inputs=_input_validator(_reject_addmv_inputs),
)
def torch_addmv(self, mat, vec, beta=1, alpha=1, out=None):
    """Add a scaled tensor to a scaled matrix-vector product.

    Args:
        self (torch.Tensor): Tensor added to the matrix-vector product.
        mat (torch.Tensor): Matrix input.
        vec (torch.Tensor): Vector input.
        beta (number, optional): Scale applied to ``self``. Defaults to ``1``.
        alpha (number, optional): Scale applied to the matrix-vector product. Defaults to ``1``.
        out (torch.Tensor, optional): Output buffer validated by registration but not
            forwarded by this implementation. Defaults to ``None``.

    Returns:
        torch.Tensor: ``beta * self + alpha * (mat @ vec)`` in the dtype of ``self``.

    Raises:
        NotImplementedError: If any operand has ``bool`` dtype.
        RuntimeError: If operands are incompatible or ``out`` does not have ``self.dtype``.

    Note:
        Scalar-induced promotion is reversed before returning the result.
    """
    _reject_bool_matmul("addmv", self, mat, vec)
    orig_dtype = self.dtype
    mv_result = torch.matmul(mat, vec)
    if alpha != 1:
        mv_result = torch.mul(mv_result, alpha)

    self_scaled = torch.mul(self, beta) if beta != 1 else self

    result = torch.add(self_scaled, mv_result)
    # Restore original dtype when float alpha/beta caused promotion
    if result.dtype != orig_dtype:
        result = result.to(orig_dtype)
    return result


@register_aten(
    ["aten::linalg_vector_norm", "aten::linalg_vector_norm.out"],
    static_argnums=(1, 2, 3),
    static_argnames=("dtype",),
    validate_static_inputs=_validate_matmul_out,
)
def torch_linalg_vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None, out=None):
    """Compute a vector norm over selected dimensions.

    Args:
        x (torch.Tensor): Input tensor.
        ord (number, optional): Norm order. Defaults to ``2``.
        dim (int or sequence[int], optional): Dimensions to reduce. Defaults to ``None``.
        keepdim (bool, optional): Preserve reduced dimensions when ``True``. Defaults to ``False``.
        dtype (torch.dtype, optional): Computation and result dtype. Defaults to ``None``.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        torch.Tensor: Vector norm values.

    Raises:
        RuntimeError: If ``dtype`` is invalid or would narrow ``x``.
        IndexError: If ``dim`` contains an invalid dimension.
    """
    return torch.linalg.vector_norm(x, ord, dim, keepdim, dtype=dtype)


def _validate_solve_triangular(a, b, *args, out=None, **kwargs):
    """Reject an out= tensor whose dtype is not a.dtype (LAPACK result dtype)."""
    out_tensor = out[0] if isinstance(out, tuple | list) else out
    if isinstance(out_tensor, torch.Tensor) and out_tensor.dtype != a.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype "
            f"{_meta_name(a.dtype)}, but got "
            f"{_meta_name(out_tensor.dtype)} instead"
        )


@register_aten(
    ["aten::linalg_solve_triangular", "aten::linalg_solve_triangular.out"],
    static_argnames=("upper", "left", "unitriangular"),
    validate_static_inputs=_validate_solve_triangular,
)
def torch_linalg_solve_triangular(a, b, *, upper, left=True, unitriangular=False, out=None):
    """Solve a triangular linear system.

    Args:
        a (torch.Tensor): Square triangular coefficient matrix or batch of matrices.
        b (torch.Tensor): Right-hand side matrix or batch of matrices.
        upper (bool): Whether ``a`` is upper triangular.
        left (bool, optional): Whether to solve ``a @ x = b`` instead of ``x @ a = b``.
            Defaults to ``True``.
        unitriangular (bool, optional): Whether the diagonal of ``a`` is treated as ones.
            Defaults to ``False``.
        out (torch.Tensor, optional): Dispatch destination, unused here. Defaults to ``None``.

    Returns:
        torch.Tensor: Solution of the triangular system.
    """
    return torch.ops.aten.linalg_solve_triangular(
        a, b, upper=upper, left=left, unitriangular=unitriangular
    )


@register_aten(["aten::linear"])
def torch_linear(input, weight, bias=None):
    """Apply a linear transformation to an input tensor.

    Args:
        input (torch.Tensor): Input whose final dimension is the feature dimension.
        weight (torch.Tensor): One- or two-dimensional transformation weight.
        bias (torch.Tensor, optional): Bias broadcastable to the transformed result.
            Defaults to ``None``.

    Returns:
        torch.Tensor: ``input @ weight.T + bias``; a one-dimensional ``weight`` removes
            the final input dimension.

    Raises:
        RuntimeError: If input, weight, or bias shapes or dtypes are incompatible.
    """
    # Reject a real matmul dtype mismatch (input vs weight) with the CPU
    # message. Do not reject a bias-only mismatch: Neuron promotes a
    # mismatched bias
    if bias is None:
        _reject_mm_dtype_mismatch(input, weight)
    elif input.dtype != weight.dtype:
        raise RuntimeError(
            f"mat1 and mat2 must have the same dtype, but got "
            f"{_scalar_name(input.dtype)} and {_scalar_name(weight.dtype)}"
        )
    return torch.nn.functional.linear(input, weight, bias)


@register_aten(["aten::linear_backward"], static_argnums=(3,))
def torch_linear_backward(input, grad_output, weight, output_mask):
    """Compute selected gradients for a linear transformation.

    Args:
        input (torch.Tensor): Forward input tensor.
        grad_output (torch.Tensor): Gradient of the linear output.
        weight (torch.Tensor): Forward weight tensor.
        output_mask (sequence[bool]): Mask selecting input, weight, and bias gradients.

    Returns:
        tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]: Input,
        weight, and bias gradients; unselected entries are ``None``.
    """
    return torch.ops.aten.linear_backward(input, grad_output, weight, output_mask)


# Packed-weight quantized matmuls. PyTorch ships these kernels for CPU or CUDA
# only, so without a lowering they fall back to CPU or raise. The math lives in
# _quantized_matmul.py and is shared with the torch.compile decompositions.
# validate_static_inputs runs on the original arguments, before the dispatcher
# widens the int8/uint8 weights to int32, so the dtype checks see the
# caller's dtypes.


@register_aten(
    ["aten::_weight_int8pack_mm"],
    validate_static_inputs=quantized_matmul.check_weight_int8pack_mm,
)
def torch_weight_int8pack_mm(x, w, scales):
    return quantized_matmul.weight_int8pack_mm(x, w, scales)


@register_aten(
    ["aten::_convert_weight_to_int4pack"],
    static_argnums=(1,),
    validate_static_inputs=quantized_matmul.check_convert_weight_to_int4pack,
)
def torch_convert_weight_to_int4pack(w, inner_k_tiles):
    return quantized_matmul.convert_weight_to_int4pack(w, inner_k_tiles)


@register_aten(
    ["aten::_weight_int4pack_mm"],
    static_argnums=(2,),
    validate_static_inputs=quantized_matmul.check_weight_int4pack_mm,
)
def torch_weight_int4pack_mm(x, w, q_group_size, q_scale_and_zeros):
    return quantized_matmul.weight_int4pack_mm(x, w, q_group_size, q_scale_and_zeros)


@register_aten(
    ["aten::_dyn_quant_pack_4bit_weight"],
    static_argnums=(3, 4, 5),
    validate_static_inputs=quantized_matmul.check_dyn_quant_pack_4bit_weight,
)
def torch_dyn_quant_pack_4bit_weight(
    weights, scales_zeros, bias, block_size, in_features, out_features
):
    return quantized_matmul.dyn_quant_pack_4bit_weight(
        weights,
        scales_zeros,
        bias,
        block_size,
        in_features,
        out_features,
        scales_dtype=logical_arg_dtype(1, scales_zeros.dtype),
    )


@register_aten(
    ["aten::_dyn_quant_matmul_4bit"],
    static_argnums=(2, 3, 4),
    validate_static_inputs=quantized_matmul.check_dyn_quant_matmul_4bit,
)
def torch_dyn_quant_matmul_4bit(inp, packed_weights, block_size, in_features, out_features):
    return quantized_matmul.dyn_quant_matmul_4bit(
        inp, packed_weights, block_size, in_features, out_features
    )


# Routing by recipe: see the table above _lower_mxfp8 in neuron_dynamo_backend/decompositions.py.
@register_aten(
    ["aten::_scaled_mm_v2", "aten::_scaled_mm_v2.out"],
    static_argnums=(3, 4, 6, 7, 9, 10, 11),
    static_argnames=(
        "recipe_a",
        "swizzle_a",
        "recipe_b",
        "swizzle_b",
        "out_dtype",
        "contraction_dim",
        "use_fast_accum",
    ),
    output_params=("out",),
)
def torch_scaled_mm_v2(
    self,
    mat2,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
    use_fast_accum=False,
    out=None,
):
    """Eager ``_scaled_mm_v2`` through the compile decomposition ``_scaled_mm_v2_decomp``.

    The decomposition calls ``check_scaled_mm_v2``, which rejects a recipe that Neuron has no
    path for. Eager and torch.compile run the same checks.

    Raises:
        NotImplementedError: If the TensorWise or RowWise path declines the configuration.
    """
    from torch_neuronx.neuron_dynamo_backend.decompositions import _scaled_mm_v2_decomp

    result = _scaled_mm_v2_decomp(
        self, mat2, scale_a, recipe_a, swizzle_a, scale_b, recipe_b, swizzle_b,
        bias, out_dtype, contraction_dim, use_fast_accum,
    )  # fmt: skip
    if result is NotImplemented:
        raise tensorwise_rowwise_declined("torch._scaled_mm_v2")
    return result
