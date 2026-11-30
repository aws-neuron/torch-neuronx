"""Foreach operations for torch-mlir backend."""

import torch

from torch_neuronx.python_ops.nki_kernels.foreach_norm import (
    _has_nki_norm_kernels,
    check_norm_inputs,
)

if _has_nki_norm_kernels:
    from torch_neuronx.python_ops.nki_kernels.foreach_norm import foreach_norm_nki

from torch_neuronx.python_ops.nki_kernels.foreach_elementwise import (
    foreach_add_list_nki,
    foreach_add_scalar_nki,
    foreach_add_scalarlist_nki,
    foreach_addcdiv_scalar_nki,
    foreach_addcdiv_scalarlist_nki,
    foreach_addcmul_scalar_nki,
    foreach_addcmul_scalarlist_nki,
    foreach_div_list_nki,
    foreach_div_scalar_nki,
    foreach_div_scalarlist_nki,
    foreach_lerp_list_nki,
    foreach_lerp_scalar_nki,
    foreach_lerp_scalarlist_nki,
    foreach_mul_list_nki,
    foreach_mul_scalar_nki,
    foreach_mul_scalarlist_nki,
    foreach_sqrt_nki,
    foreach_sub_list_nki,
    foreach_sub_scalar_nki,
    foreach_sub_scalarlist_nki,
)

from ..operation_registry import Preprocessing, register_aten
from ..validation import check_bool_sub, check_broadcast_shapes, check_lerp_dtype

# --- Validation helpers ---


def _check_tensors(tensors):
    if not tensors:
        raise RuntimeError("Tensor list must have at least one tensor.")
    _check_same_device(tensors)


def _check_same_device(*tensor_lists):
    """Raise if tensors span more than one device."""

    # Move 0-d tensors (CPU scalars) to the first tensor's device.
    target = tensor_lists[0][0].device if tensor_lists and tensor_lists[0] else None
    if target is not None:
        for tensors in tensor_lists:
            for i, t in enumerate(tensors):
                if t.dim() == 0 and t.device != target:
                    tensors[i] = t.to(target)

    expected_device = None
    for tensors in tensor_lists:
        for t in tensors:
            if expected_device is None:
                expected_device = t.device
            elif t.device != expected_device:
                raise RuntimeError(
                    "Expected all tensors to be on the same device, but found "
                    f"at least two devices, {expected_device} and {t.device}!"
                )


def _check_tensors_scalars(tensors, scalars):
    _check_tensors(tensors)
    if len(tensors) != len(scalars):
        raise RuntimeError("Tensor list must have same number of elements as scalar list.")


_check_broadcastable_shapes = check_broadcast_shapes


def _check_tensors_tensors(tensors1, tensors2):
    _check_tensors(tensors1)
    _check_tensors(tensors2)
    _check_same_device(tensors1, tensors2)
    if len(tensors1) != len(tensors2):
        raise RuntimeError(
            f"Tensor lists must have the same number of tensors, "
            f"got {len(tensors1)} and {len(tensors2)}"
        )
    for t1, t2 in zip(tensors1, tensors2, strict=False):
        _check_broadcastable_shapes(t1, t2)


def _cast_results(op, results):
    """For div, cast integer results to float32 to match PyTorch semantics."""
    if op != "div":
        return results
    return tuple(r.to(torch.float32) if not r.dtype.is_floating_point else r for r in results)


def _check_div_inplace_dtype(op, tensors):
    """Raise if inplace div would produce a dtype that cannot be stored."""
    if op != "div":
        return
    for t in tensors:
        if not t.dtype.is_floating_point:
            result_dtype = torch.true_divide(
                torch.ones(1, dtype=t.dtype),
                torch.ones(1, dtype=t.dtype),
            ).dtype
            raise RuntimeError(
                f"result type {result_dtype} can't be cast to the desired output type {t.dtype}"
            )


def _make_div_inplace_validator(variant):
    """Preserve schema error ordering before preprocessing changes dtypes."""

    def validate(tensors, other, *args, **kwargs):
        # Keep this preprocessor validation pure: device normalization belongs
        # to the operation factory and must not mutate inputs before an error.
        """Validate arguments for an in-place foreach division overload.

        Args:
            tensors (list[torch.Tensor]): Destination tensors to divide.
            other (object): Scalar, scalar tensor, scalar list, or tensor list divisor.
            *args (object): Additional overload arguments, which are ignored.
            **kwargs (object): Additional overload keyword arguments, which are ignored.

        Raises:
            RuntimeError: If an argument shape, length, or dtype is invalid.
        """
        if variant == "tensor":
            _check_scalar_tensor(other)

        if not tensors:
            raise RuntimeError("Tensor list must have at least one tensor.")

        if variant == "list":
            if not other:
                raise RuntimeError("Tensor list must have at least one tensor.")
            if len(tensors) != len(other):
                raise RuntimeError(
                    f"Tensor lists must have the same number of tensors, "
                    f"got {len(tensors)} and {len(other)}"
                )
            for tensor, other_tensor in zip(tensors, other, strict=False):
                _check_broadcastable_shapes(tensor, other_tensor)
        elif variant == "scalarlist":
            if len(tensors) != len(other):
                raise RuntimeError("Tensor list must have same number of elements as scalar list.")

        _check_div_inplace_dtype("div", tensors)

    return validate


def _check_bool_sub(op, *operands):
    """Match Tensor.sub's rejection of subtraction involving bool tensors."""
    if op == "sub":
        check_bool_sub(*operands)


_DTYPE_NAMES = {}


def _get_dtype_name(dtype):
    """Get C++ type name for a dtype, e.g. torch.int8 -> 'Char'."""
    if dtype not in _DTYPE_NAMES:
        _DTYPE_NAMES[dtype] = (
            torch.empty(0, dtype=dtype).type().split(".")[-1].replace("Tensor", "")
        )
    return _DTYPE_NAMES[dtype]


def _check_inplace_casting(tensor, scalar):
    """Raise an error if torch.can_cast rejects the result dtype for tensor, as on CPU."""
    # The dispatcher can give the scalar as a 0-dim float32 tensor. Then result_type of a 0-dim
    # bf16 tensor is float32, not bf16. can_cast compares only the dtype category, as ATen does.
    result_dtype = torch.result_type(tensor, scalar)
    if not torch.can_cast(result_dtype, tensor.dtype):
        raise RuntimeError(
            f"result type {_get_dtype_name(result_dtype)} "
            f"can't be cast to the desired output type "
            f"{_get_dtype_name(tensor.dtype)}"
        )


def _check_inplace_dtype_casting(tensors, scalars):
    """Raise an error if tensors[0] cannot store the result dtype for each scalar."""
    if not tensors:
        return
    if not isinstance(scalars, list | tuple):
        scalars = [scalars]
    for s in scalars:
        _check_inplace_casting(tensors[0], s)


def _replace_empty_promoted(tensors, dtype=None, scalars=None):
    """Retype empty tensors to the dtype compute_fn will promote them to.

    compute_fn promotes non-float inputs inside the traced graph (bool->int,
    int->float for div), and the compiler rejects that convert on a zero-size
    tensor (NCC_ISPP060). Retyping empties up front keeps the convert off them;
    non-empty tensors are left untouched for the C++ cache-hit path. The target
    is `dtype`, or result_type(t, s) per element when `scalars` is given.
    """
    if scalars is None:
        scalars = [None] * len(tensors)
    elif not isinstance(scalars, list | tuple):
        scalars = [scalars] * len(tensors)

    def _target(t, s):
        d = dtype if s is None else torch.result_type(t, s)
        if d.is_floating_point and t.dtype.is_floating_point:
            return t.dtype
        return d

    return [
        torch.empty(t.shape, dtype=_target(t, s), device=t.device) if t.numel() == 0 else t
        for t, s in zip(tensors, scalars, strict=False)
    ]


def _promote_sqrt_inputs(tensors, *, empty_only=False):
    """Promote an integral input to float32, as sqrt does. Keep float and complex.

    Retype an empty tensor by allocation, not by a convert: the compiler rejects
    a convert on a 0-size tensor (NCC_ISPP060).
    """
    out = []
    for t in tensors:
        keep = t.dtype.is_floating_point or t.dtype.is_complex
        if t.numel() == 0:
            dtype = t.dtype if keep else torch.float32
            out.append(torch.empty(t.shape, dtype=dtype, device=t.device))
        elif keep or empty_only:
            out.append(t)
        else:
            out.append(t.float())
    return out


def _promote_inside(op, tensors, scalars=None):
    """Promote input dtypes inside compute_fn, traced into the HLO.

    The NEFF itself converts raw inputs — C++ cached dispatch feeds raw args
    on cache hit without re-running preprocessing, so any promotion done
    outside the traced graph would be dropped there (bool fed to an int NEFF
    crashes; int32 fed to a float32 NEFF is read as IEEE-754 bits).

    div: non-float -> float32 (true-division semantics, independent of scalar).
    others: result_type(t, s) per element (bool x int, int x float, ...);
    non-promoting pairs (int x int, float x weak scalar) are no-ops.

    Derived only from live args: the lowering kernel cache reuses compute_fn
    closures by __code__, so capturing dtype decisions from the enclosing
    scope would leak state across dtypes.
    """
    if op == "div":
        return [t.float() if not t.dtype.is_floating_point else t for t in tensors]
    if scalars is None:
        return tensors
    if not isinstance(scalars, list | tuple):
        scalars = [scalars] * len(tensors)
    out = []
    for t, s in zip(tensors, scalars, strict=False):
        rt = torch.result_type(t, s)
        if rt == t.dtype:
            out.append(t)
        elif t.numel() == 0:
            # A dtype convert on a 0-size tensor is rejected by the compiler
            # (NCC_ISPP060). Allocate a fresh empty of the target dtype so the
            # promotion is a no-data allocation, not an input convert — this
            # keeps the graph *input* at its original dtype, which matters when
            # the op is fused (op-concat) with an upstream module that produces
            # the empty in its original dtype (empty i1 -> i32 mismatch).
            out.append(torch.empty(t.shape, dtype=rt, device=t.device))
        else:
            out.append(t.to(rt))
    return out


def _promote_div_pairs(tensors1, tensors2, *, empty_only=False):
    """Promote tensor-list division operands to each pair's result dtype."""
    promoted1 = []
    promoted2 = []
    for t1, t2 in zip(tensors1, tensors2, strict=False):
        result_dtype = torch.result_type(t1, t2)
        if not result_dtype.is_floating_point:
            result_dtype = torch.get_default_dtype()

        pair = []
        for tensor in (t1, t2):
            if tensor.dtype == result_dtype or (empty_only and tensor.numel() != 0):
                pair.append(tensor)
            elif tensor.numel() == 0:
                pair.append(torch.empty(tensor.shape, dtype=result_dtype, device=tensor.device))
            else:
                pair.append(tensor.to(result_dtype))
        promoted1.append(pair[0])
        promoted2.append(pair[1])
    return promoted1, promoted2


def _replace_empty(tensors):
    """Return the list with each empty tensor swapped for a fresh empty of the same
    shape/dtype (a passthrough for dynamo), leaving non-empty tensors untouched.

    ``t.to(t.dtype)`` on a non-empty tensor returns the same object, so object
    identity is preserved — the factory ``out=`` tuple and its positional inputs
    stay the same objects, which the buffer-donation aliasing relies on. Dtype
    promotion for empties (e.g. div's int->float) is handled separately by
    ``_replace_empty_promoted``; this function never changes dtype.
    """
    return [
        torch.empty(t.shape, dtype=t.dtype, device=t.device) if t.numel() == 0 else t
        for t in tensors
    ]


def _check_scalar_tensor(tensor):
    if tensor.dim() != 0:
        raise RuntimeError(
            f"scalar tensor expected to be 0 dim but it has {tensor.dim()}"
            f" dimensions and {tensor.numel()} elements."
        )


# --- NKI kernel dispatch tables ---

NKI_SCALAR_FNS = {
    "add": foreach_add_scalar_nki,
    "sub": foreach_sub_scalar_nki,
    "mul": foreach_mul_scalar_nki,
    "div": foreach_div_scalar_nki,
}

NKI_SCALARLIST_FNS = {
    "add": foreach_add_scalarlist_nki,
    "sub": foreach_sub_scalarlist_nki,
    "mul": foreach_mul_scalarlist_nki,
    "div": foreach_div_scalarlist_nki,
}

NKI_LIST_FNS = {
    "add": foreach_add_list_nki,
    "sub": foreach_sub_list_nki,
    "mul": foreach_mul_list_nki,
    "div": foreach_div_list_nki,
}

HAS_ALPHA = {"add", "sub"}


def _void_postprocess(results):
    """Postprocess for .out/inplace variants — dispatch expects None return."""
    return None


# --- Generic factory functions ---


def _make_scalar_op(op):
    """Create a non-inplace foreach scalar op (also handles .out variant)."""
    nki_fn = NKI_SCALAR_FNS[op]
    is_div = op == "div"

    def fn(tensors, scalar, out=None):
        """Prepare an out-of-place foreach scalar operation for backend dispatch.

        Args:
            tensors (list[torch.Tensor]): Tensors to process elementwise.
            scalar (Number): Scalar operand shared by every tensor.
            out (list[torch.Tensor], optional): Unused registry output placeholder.
                Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, output keywords, and postprocessor.

        Raises:
            RuntimeError: If inputs are empty, span devices, or use Boolean subtraction.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors(tensors)
        _check_bool_sub(op, tensors, scalar)
        # NOTE: do NOT eagerly promote the (non-empty) tensors here. compute_fn
        # promotes in-graph and infer_outputs_from_meta runs compute_fn, so the
        # inferred output dtype is already correct (bool x float -> float, ...).
        # Eagerly promoting the returned tensors would leak the *promoted* dtype
        # into the NEFF cache key (via context.original_inputs), collapsing
        # distinct input dtypes that share a promoted type — e.g. bool x 2.5 and
        # int32 x 2.5 both key as `[Float]` and reuse each other's (wrong) NEFF.
        # Keeping the original dtype here makes the key distinguish them.
        if is_div:
            tensors = _replace_empty_promoted(tensors, torch.float32)
        else:
            # Keep empties at their *original* dtype (not the promoted one): the
            # promoted empty output is allocated in-graph by _promote_inside, and
            # keeping the input original lets a fused upstream module (e.g. a
            # non-contiguous transform emitting the empty as bool) connect by
            # type (avoids the empty i1 -> i32 op-concat dependency mismatch).
            tensors = _replace_empty(tensors)

        def compute_fn(tensors, scalar):
            """Execute the foreach scalar operation with dtype promotion.

            Args:
                tensors (list[torch.Tensor]): Tensors to process elementwise.
                scalar (Number): Scalar operand shared by every tensor.

            Returns:
                tuple[torch.Tensor, ...]: Elementwise operation results.
            """
            tensors = _promote_inside(op, tensors, scalar)
            return _cast_results(op, nki_fn(tensors, scalar))

        return compute_fn, (tensors, scalar), {}, None

    return fn


def _make_scalar_inplace_op(op):
    """Create an inplace foreach scalar op."""
    nki_fn = NKI_SCALAR_FNS[op]

    def fn(tensors, scalar, out=None):
        """Prepare an in-place foreach scalar operation for backend dispatch.

        Args:
            tensors (list[torch.Tensor]): Tensors to update elementwise.
            scalar (Number): Scalar operand shared by every tensor.
            out (object, optional): Unused registry placeholder. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

        Raises:
            RuntimeError: If inputs are empty, span devices, use Boolean subtraction,
                or cannot store the result dtype.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors(tensors)
        _check_bool_sub(op, tensors, scalar)
        _check_div_inplace_dtype(op, tensors)
        for t in tensors:
            _check_inplace_casting(t, scalar)
        # Keep the list full-length: replace each empty with a fresh empty
        # placeholder (same dtype/shape) instead of filtering it out. The NKI
        # wrapper returns empties unchanged, so they become FX passthrough nodes
        # that capture_backend drops before the compiler sees them, while the
        # kept output/input indices stay aligned with the raw args (no remap).
        tensors = _replace_empty(tensors)

        def compute_fn(tensors, scalar):
            """Compute replacement values for an in-place foreach scalar operation.

            Args:
                tensors (list[torch.Tensor]): Destination tensors supplying current values.
                scalar (Number): Scalar operand shared by every tensor.

            Returns:
                tuple[torch.Tensor, ...]: Replacement elementwise tensor values.
            """
            # nki_fn computes and casts in the dtype of tensors[0]. Thus give a list with
            # different dtypes to nki_fn one tensor at a time.
            if any(t.dtype != tensors[0].dtype for t in tensors):
                return tuple(nki_fn([t], scalar)[0] for t in tensors)
            return nki_fn(tensors, scalar)

        return compute_fn, (tensors, scalar), {"out": tuple(tensors)}, _void_postprocess

    return fn


def _make_list_op(op):
    """Create a non-inplace foreach list op (also handles .out variant)."""
    nki_fn = NKI_LIST_FNS[op]
    has_alpha = op in HAS_ALPHA
    is_div = op == "div"

    def fn(tensors1, tensors2, *args, out=None, alpha=1):
        """Prepare an out-of-place foreach tensor-list operation for backend dispatch.

        Args:
            tensors1 (list[torch.Tensor]): Left-hand tensor operands.
            tensors2 (list[torch.Tensor]): Right-hand tensor operands.
            *args (object): Additional overload arguments, which are ignored.
            out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.
            alpha (Number, optional): Multiplier for add or subtract operands. Defaults to ``1``.

        Returns:
            tuple: Compute function, normalized arguments, keywords, and postprocessor.

        Raises:
            RuntimeError: If tensor lists have incompatible devices, lengths, shapes,
                or bool subtraction.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors_tensors(tensors1, tensors2)
        _check_bool_sub(op, tensors1, tensors2)
        # Both operands are tensors, so cross-dtype promotion is traced
        # inside compute_fn. Div empties are promoted here because the compiler
        # rejects dtype conversion on zero-size tensors (NCC_ISPP060).
        if is_div:
            tensors1, tensors2 = _promote_div_pairs(tensors1, tensors2, empty_only=True)
        else:
            tensors1 = _replace_empty(tensors1)

        def compute_fn(tensors1, tensors2, **kwargs):
            """Execute the foreach tensor-list operation.

            Args:
                tensors1 (list[torch.Tensor]): Left-hand tensor operands.
                tensors2 (list[torch.Tensor]): Right-hand tensor operands.
                **kwargs (object): Operation keywords, including ``alpha`` when supported.

            Returns:
                tuple[torch.Tensor, ...]: Pairwise elementwise operation results.
            """
            if is_div:
                tensors1, tensors2 = _promote_div_pairs(tensors1, tensors2)
            if has_alpha:
                results = nki_fn(tensors1, tensors2, kwargs.get("alpha", 1))
            else:
                results = nki_fn(tensors1, tensors2)
            return _cast_results(op, results)

        if all(t.numel() == 0 for t in tensors1):
            if out is not None:
                return compute_fn, (), {}, _void_postprocess
            return compute_fn, (), {}, None

        kwargs = {"alpha": alpha} if has_alpha else {}
        if out is not None:
            kwargs["out"] = out
            return compute_fn, (tensors1, tensors2), kwargs, _void_postprocess
        return compute_fn, (tensors1, tensors2), kwargs, None

    return fn


def _make_list_inplace_op(op):
    """Create an inplace foreach list op."""
    nki_fn = NKI_LIST_FNS[op]
    has_alpha = op in HAS_ALPHA

    def fn(tensors1, tensors2, *args, out=None, alpha=1):
        """Prepare an in-place foreach tensor-list operation for backend dispatch.

        Args:
            tensors1 (list[torch.Tensor]): Left-hand tensors to update.
            tensors2 (list[torch.Tensor]): Right-hand tensor operands.
            *args (object): Additional overload arguments, which are ignored.
            out (object, optional): Unused registry placeholder. Defaults to ``None``.
            alpha (Number, optional): Multiplier for add or subtract operands. Defaults to ``1``.

        Returns:
            tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

        Raises:
            RuntimeError: If inputs are incompatible or the destination dtype cannot store results.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors_tensors(tensors1, tensors2)
        _check_bool_sub(op, tensors1, tensors2)
        _check_div_inplace_dtype(op, tensors1)
        # Keep both lists full-length (see _make_scalar_inplace_op): empties become
        # FX passthroughs that capture_backend drops, so no filtered-index remap.
        tensors1 = _replace_empty(tensors1)

        def compute_fn(tensors1, tensors2, **kwargs):
            """Compute replacement values for an in-place foreach tensor-list operation.

            Args:
                tensors1 (list[torch.Tensor]): Destination tensors supplying left-hand values.
                tensors2 (list[torch.Tensor]): Right-hand tensor operands.
                **kwargs (object): Operation keywords, including ``alpha`` when supported.

            Returns:
                tuple[torch.Tensor, ...]: Replacement pairwise tensor values.
            """
            if has_alpha:
                return nki_fn(tensors1, tensors2, kwargs.get("alpha", 1))
            return nki_fn(tensors1, tensors2)

        kwargs = {"out": tuple(tensors1)}
        if has_alpha:
            kwargs["alpha"] = alpha
        return compute_fn, (tensors1, tensors2), kwargs, _void_postprocess

    return fn


def _make_scalarlist_op(op):
    """Create a non-inplace foreach scalarlist op (also handles .out variant)."""
    nki_fn = NKI_SCALARLIST_FNS[op]
    is_div = op == "div"

    def fn(tensors, scalars, out=None):
        """Prepare an out-of-place foreach scalar-list operation for backend dispatch.

        Args:
            tensors (list[torch.Tensor]): Tensors to process elementwise.
            scalars (list[Number]): Per-tensor scalar operands.
            out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, output keywords, and postprocessor.

        Raises:
            RuntimeError: If tensors are empty, span devices, differ in length from scalars,
                or a subtraction operand is Boolean.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors_scalars(tensors, scalars)
        _check_bool_sub(op, tensors, scalars)
        # Promotion is per (tensor, scalar) pair. No eager outside branch as in
        # _make_scalar_op: scalars stay Python numbers into compute_fn, so
        # _promote_inside there already yields the CPU-matching output dtype.
        if is_div:
            tensors = _replace_empty_promoted(tensors, torch.float32)
        else:
            tensors = _replace_empty_promoted(tensors, scalars=scalars)

        def compute_fn(tensors, scalars):
            """Execute the foreach scalar-list operation with dtype promotion.

            Args:
                tensors (list[torch.Tensor]): Tensors to process elementwise.
                scalars (list[Number]): Per-tensor scalar operands.

            Returns:
                tuple[torch.Tensor, ...]: Per-tensor elementwise operation results.
            """
            tensors = _promote_inside(op, tensors, scalars)
            return _cast_results(op, nki_fn(tensors, scalars))

        if out is not None:
            return compute_fn, (tensors, scalars), {"out": out}, _void_postprocess
        return compute_fn, (tensors, scalars), {}, None

    return fn


def _make_scalarlist_inplace_op(op):
    """Create an inplace foreach scalarlist op."""
    nki_fn = NKI_SCALARLIST_FNS[op]

    def fn(tensors, scalars, out=None):
        """Prepare an in-place foreach scalar-list operation for backend dispatch.

        Args:
            tensors (list[torch.Tensor]): Tensors to update elementwise.
            scalars (list[Number]): Per-tensor scalar operands.
            out (object, optional): Unused registry placeholder. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

        Raises:
            RuntimeError: If inputs are empty, span devices, differ in length, use Boolean
                subtraction, or cannot store results.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors_scalars(tensors, scalars)
        _check_bool_sub(op, tensors, scalars)
        _check_div_inplace_dtype(op, tensors)
        _check_inplace_dtype_casting(tensors, scalars)
        # Keep the list full-length (see _make_scalar_inplace_op). scalars stays
        # paired 1:1 with tensors; the NKI wrapper skips empty slots.
        tensors = _replace_empty(tensors)

        def compute_fn(tensors, scalars):
            """Compute replacement values for an in-place foreach scalar-list operation.

            Args:
                tensors (list[torch.Tensor]): Destination tensors supplying current values.
                scalars (list[Number]): Per-tensor scalar operands.

            Returns:
                tuple[torch.Tensor, ...]: Replacement elementwise tensor values.
            """
            return nki_fn(tensors, scalars)

        return (
            compute_fn,
            (tensors, scalars),
            {"out": tuple(tensors)},
            _void_postprocess,
        )

    return fn


def _make_tensor_op(op):
    """Create a non-inplace foreach tensor (0-dim) op (also handles .out variant)."""
    nki_fn = NKI_SCALAR_FNS[op]
    has_alpha = op in HAS_ALPHA
    is_div = op == "div"

    def fn(tensors, tensor, *args, out=None, alpha=1):
        """Prepare an out-of-place foreach scalar-tensor operation for backend dispatch.

        Args:
            tensors (list[torch.Tensor]): Tensors to process elementwise.
            tensor (torch.Tensor): Zero-dimensional tensor operand.
            *args (object): Additional overload arguments, which are ignored.
            out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.
            alpha (Number, optional): Multiplier for add or subtract operands. Defaults to ``1``.

        Returns:
            tuple: Compute function, normalized arguments, output keywords, and postprocessor.

        Raises:
            RuntimeError: If tensors are empty, span devices, use Boolean subtraction,
                or ``tensor`` is not zero-dimensional.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors(tensors)
        _check_scalar_tensor(tensor)
        _check_bool_sub(op, tensors, tensor)
        # The 0-dim `tensor` plays the scalar's role for promotion (result_type
        # per list element against it), same as _make_scalar_op.
        if is_div:
            tensors = _replace_empty_promoted(tensors, torch.float32)
        else:
            tensors = _replace_empty_promoted(tensors, scalars=tensor)
        effective_tensor = tensor * alpha if has_alpha else tensor

        def compute_fn(tensors, tensor):
            """Execute the foreach scalar-tensor operation with dtype promotion.

            Args:
                tensors (list[torch.Tensor]): Tensors to process elementwise.
                tensor (torch.Tensor): Effective zero-dimensional tensor operand.

            Returns:
                tuple[torch.Tensor, ...]: Elementwise operation results.
            """
            tensors = _promote_inside(op, tensors, tensor)
            return _cast_results(op, nki_fn(tensors, tensor))

        if out is not None:
            return compute_fn, (tensors, effective_tensor), {"out": out}, _void_postprocess
        return compute_fn, (tensors, effective_tensor), {}, None

    return fn


def _make_tensor_inplace_op(op):
    """Create an inplace foreach tensor (0-dim) op."""
    nki_fn = NKI_SCALAR_FNS[op]
    has_alpha = op in HAS_ALPHA

    def fn(tensors, tensor, *args, out=None, alpha=1):
        """Prepare an in-place foreach scalar-tensor operation for backend dispatch.

        Args:
            tensors (list[torch.Tensor]): Tensors to update elementwise.
            tensor (torch.Tensor): Zero-dimensional tensor operand.
            *args (object): Additional overload arguments, which are ignored.
            out (object, optional): Unused registry placeholder. Defaults to ``None``.
            alpha (Number, optional): Multiplier for add or subtract operands. Defaults to ``1``.

        Returns:
            tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

        Raises:
            RuntimeError: If inputs are empty, span devices, or have an invalid operand or dtype.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_tensors(tensors)
        _check_scalar_tensor(tensor)
        _check_bool_sub(op, tensors, tensor)
        _check_div_inplace_dtype(op, tensors)
        # Keep the list full-length (see _make_scalar_inplace_op).
        tensors = _replace_empty(tensors)
        effective_tensor = tensor * alpha if has_alpha else tensor

        def compute_fn(tensors, tensor):
            """Compute replacement values for an in-place foreach scalar-tensor operation.

            Args:
                tensors (list[torch.Tensor]): Destination tensors supplying current values.
                tensor (torch.Tensor): Effective zero-dimensional tensor operand.

            Returns:
                tuple[torch.Tensor, ...]: Replacement elementwise tensor values.
            """
            return nki_fn(tensors, tensor)

        return (
            compute_fn,
            (tensors, effective_tensor),
            {"out": tuple(tensors)},
            _void_postprocess,
        )

    return fn


# --- Norm (special case, not elementwise) ---


@register_aten(
    ["aten::_foreach_norm.Scalar", "aten::_foreach_norm.Scalar_out"],
    static_argnums=(1, 2),
    static_argnames=("dtype",),
)
def torch_foreach_norm(tensors, ord=2, dtype=None, out=None):
    """Compute a vector norm for each tensor with an NKI kernel or MLIR fallback.

    Args:
        tensors (list[torch.Tensor]): Tensors whose flattened vector norms are computed.
        ord (Number, optional): Vector norm order. NKI kernels support ``1``, ``2``,
            and infinity. Defaults to ``2``.
        dtype (torch.dtype, optional): Computation and result dtype. Defaults to ``None``.
        out (object, optional): Unused registry placeholder. Defaults to ``None``.

    Returns:
        tuple[torch.Tensor, ...]: Scalar norm result for each input tensor.

    Raises:
        RuntimeError: If an input is integral or an empty tensor uses an infinite norm.
    """
    if _has_nki_norm_kernels:
        return foreach_norm_nki(tensors, ord=ord, dtype=dtype)

    # MLIR fallback
    check_norm_inputs(tensors, ord)
    result = []
    for t in tensors:
        if t.numel() == 0:
            result.append(torch.zeros((), dtype=dtype or t.dtype, device=t.device))
        elif dtype is not None:
            result.append(torch.linalg.vector_norm(t.flatten(), ord=ord, dtype=dtype))
        else:
            result.append(torch.linalg.vector_norm(t.flatten(), ord=ord))
    return tuple(result)


# --- foreach_sqrt (unary) ---


def _check_sqrt_inplace_dtype(tensors, *_args, **_kwargs):
    """Reject an integral input for inplace sqrt, the same as Tensor.sqrt_ does.

    sqrt promotes an integral input to the default dtype, which an integral
    destination cannot hold. A complex destination holds a complex result.
    """
    for t in tensors:
        if not (t.dtype.is_floating_point or t.dtype.is_complex):
            raise RuntimeError(
                f"result type {_get_dtype_name(torch.get_default_dtype())} can't be cast "
                f"to the desired output type {_get_dtype_name(t.dtype)}"
            )


@register_aten(
    ["aten::_foreach_sqrt", "aten::_foreach_sqrt.out"], preprocessing=Preprocessing.SHAPE_ONLY
)
def torch_foreach_sqrt(tensors, out=None):
    """Prepare an out-of-place foreach square-root operation for backend dispatch.

    Args:
        tensors (list[torch.Tensor]): Tensors whose elementwise square roots are computed.
        out (object, optional): Unused registry placeholder. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, output keywords, and postprocessor.

    Raises:
        RuntimeError: If the tensor list is empty or spans devices.

    Note:
        Validation can replace zero-dimensional entries in ``tensors`` to align devices.
    """
    _check_tensors(tensors)
    # sqrt promotes an integral input to float. Retype the empties up front and
    # the rest in-graph, the same as div (see _promote_inside).
    tensors = _promote_sqrt_inputs(tensors, empty_only=True)

    def compute_fn(tensors):
        """Compute promoted elementwise square roots with NKI or MLIR fallback.

        Args:
            tensors (list[torch.Tensor]): Tensors to promote and process.

        Returns:
            tuple[torch.Tensor, ...]: Elementwise square-root results.
        """
        return foreach_sqrt_nki(_promote_sqrt_inputs(tensors))

    return compute_fn, (tensors,), {}, None


@register_aten(
    ["aten::_foreach_sqrt_"],
    preprocessing=Preprocessing.SHAPE_ONLY,
    validate_static_inputs=_check_sqrt_inplace_dtype,
)
def torch_foreach_sqrt_inplace(tensors, out=None):
    """Prepare an in-place foreach square-root operation for backend dispatch.

    Args:
        tensors (list[torch.Tensor]): Tensors to replace with their elementwise square roots.
        out (object, optional): Unused registry placeholder. Defaults to ``None``.

    Returns:
        tuple: Square-root function, normalized arguments, aliased outputs, and postprocessor.

    Raises:
        RuntimeError: If inputs are empty, span devices, or have integral dtype.

    Note:
        Validation moves 0-D tensors to the first device and replaces zero-element tensors.
    """
    _check_tensors(tensors)
    # Keep the list full-length (see _make_scalar_inplace_op).
    tensors = _replace_empty(tensors)
    return foreach_sqrt_nki, (tensors,), {"out": tuple(tensors)}, _void_postprocess


# --- foreach_addcdiv / foreach_addcmul (ternary) ---


def _check_three_tensor_lists(self, tensor1, tensor2):
    _check_tensors(self)
    _check_tensors(tensor1)
    _check_tensors(tensor2)
    _check_same_device(self, tensor1, tensor2)
    if not (len(self) == len(tensor1) == len(tensor2)):
        raise RuntimeError(
            f"Tensor lists must have the same number of tensors, "
            f"got {len(self)}, {len(tensor1)} and {len(tensor2)}"
        )
    for s, t1, t2 in zip(self, tensor1, tensor2, strict=False):
        if s.numel() == 0 or (s.shape == t1.shape and s.shape == t2.shape):
            continue
        for a, b, _name_a, _name_b in [(s, t1, "self", "tensor1"), (s, t2, "self", "tensor2")]:
            if a.shape == b.shape:
                continue
            try:
                torch.broadcast_shapes(a.shape, b.shape)
            except RuntimeError:
                for dim in range(max(a.ndim, b.ndim)):
                    d1 = a.shape[-(dim + 1)] if dim < a.ndim else 1
                    d2 = b.shape[-(dim + 1)] if dim < b.ndim else 1
                    if d1 != d2 and d1 != 1 and d2 != 1:
                        actual_dim = max(a.ndim, b.ndim) - 1 - dim
                        raise RuntimeError(
                            f"The size of tensor a ({d1}) must match the size of "
                            f"tensor b ({d2}) at non-singleton dimension {actual_dim}"
                        ) from None
                raise


def _check_addcop_dtypes(op, self, tensor1, tensor2):
    """Reject the dtypes that Tensor.addcmul and Tensor.addcdiv also reject.

    addcdiv rejects two integral divisors. See ``torch_addcdiv`` in
    ``ops/binary.py`` for the single-tensor form of the same check.
    """
    if self and self[0].dtype == torch.bool:
        raise RuntimeError("addcmul/addcdiv not supported for Bool dtype")
    if op != "addcdiv":
        return
    if _all_integral(tensor1) and _all_integral(tensor2):
        raise RuntimeError(
            "Integer division with addcdiv is no longer supported, and in a future "
            "release addcdiv will perform a true division of tensor1 and tensor2. "
            "The historic addcdiv behavior can be implemented as "
            "(input + value * torch.trunc(tensor1 / tensor2)).to(input.dtype) for "
            "integer inputs and as (input + value * tensor1 / tensor2) for float inputs. "
            "The future addcdiv behavior is just the latter implementation: "
            "(input + value * tensor1 / tensor2), for all dtypes."
        )


def _all_integral(tensors):
    """True when every tensor has an integral dtype. Bool counts as integral."""
    return bool(tensors) and all(
        not (t.dtype.is_floating_point or t.dtype.is_complex) for t in tensors
    )


def _make_addcop_scalar(nki_fn, op):
    def fn(self, tensor1, tensor2, value=1, out=None):
        """Prepare an out-of-place fused foreach operation with one scalar value.

        Args:
            self (list[torch.Tensor]): Base tensors added to the scaled fused term.
            tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
            tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
            value (Number, optional): Shared scale for the fused term. Defaults to ``1``.
            out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, output keywords, and postprocessor.

        Raises:
            RuntimeError: If lists are incompatible, ``self`` has bool dtype, or ``addcdiv``
                receives two all-integral divisor lists.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_three_tensor_lists(self, tensor1, tensor2)
        _check_addcop_dtypes(op, self, tensor1, tensor2)
        if self and not self[0].dtype.is_floating_point:
            out_dtype = torch.result_type(self[0], value)
            self = [t.to(out_dtype) for t in self]
            tensor1 = [t.to(out_dtype) for t in tensor1]
            tensor2 = [t.to(out_dtype) for t in tensor2]
        self = _replace_empty(self)

        def compute_fn(self, tensor1, tensor2, value):
            """Execute the fused foreach operation with one scalar value.

            Args:
                self (list[torch.Tensor]): Base tensors added to the scaled fused term.
                tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
                tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
                value (Number): Shared scale for the fused term.

            Returns:
                tuple[torch.Tensor, ...]: Fused addcmul or addcdiv results.
            """
            return nki_fn(self, tensor1, tensor2, value)

        if out is not None:
            return compute_fn, (self, tensor1, tensor2, value), {"out": out}, _void_postprocess
        return compute_fn, (self, tensor1, tensor2, value), {}, None

    return fn


def _make_addcop_scalar_inplace(nki_fn, op):
    def fn(self, tensor1, tensor2, value=1, out=None):
        """Prepare an in-place fused foreach operation with one scalar value.

        Args:
            self (list[torch.Tensor]): Destination tensors for the fused add result.
            tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
            tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
            value (Number, optional): Shared scale for the fused term. Defaults to ``1``.
            out (object, optional): Unused registry placeholder. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

        Raises:
            RuntimeError: If inputs are incompatible or results cannot be stored in ``self``.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_three_tensor_lists(self, tensor1, tensor2)
        _check_addcop_dtypes(op, self, tensor1, tensor2)
        # CPU casts a float value to an int self, but nki_fn computes in float and truncates.
        # Thus reject a float value for each int tensor.
        for s in self:
            _check_inplace_casting(s, value)
        # Keep all three lists full-length (see _make_scalar_inplace_op): empties
        # become FX passthroughs that capture_backend drops, so self[i]/tensor1[i]/
        # tensor2[i] stay paired and no filtered-index remap is needed.
        self = _replace_empty(self)

        def compute_fn(self, tensor1, tensor2, value):
            """Compute replacement values for an in-place fused foreach operation.

            Args:
                self (list[torch.Tensor]): Base tensors added to the scaled fused term.
                tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
                tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
                value (Number): Shared scale for the fused term.

            Returns:
                tuple[torch.Tensor, ...]: Replacement addcmul or addcdiv tensor values.
            """
            # See _make_scalar_inplace_op: nki_fn uses the dtype of self[0].
            if any(s.dtype != self[0].dtype for s in self):
                return tuple(
                    nki_fn([s], [t1], [t2], value)[0]
                    for s, t1, t2 in zip(self, tensor1, tensor2, strict=True)
                )
            return nki_fn(self, tensor1, tensor2, value)

        return (
            compute_fn,
            (self, tensor1, tensor2, value),
            {"out": tuple(self)},
            _void_postprocess,
        )

    return fn


def _make_addcop_scalarlist(nki_fn, op):
    def fn(self, tensor1, tensor2, scalars, out=None):
        """Prepare an out-of-place fused foreach operation with per-tensor scalars.

        Args:
            self (list[torch.Tensor]): Base tensors added to the scaled fused terms.
            tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
            tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
            scalars (list[Number]): Per-tensor scales for the fused terms.
            out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, output keywords, and postprocessor.

        Raises:
            RuntimeError: If lists are incompatible, ``self`` has bool dtype, or ``addcdiv``
                receives two all-integral divisor lists.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_three_tensor_lists(self, tensor1, tensor2)
        _check_tensors_scalars(self, scalars)
        _check_addcop_dtypes(op, self, tensor1, tensor2)
        if self and scalars and not self[0].dtype.is_floating_point:
            out_dtype = torch.result_type(self[0], scalars[0])
            self = [t.to(out_dtype) for t in self]
            tensor1 = [t.to(out_dtype) for t in tensor1]
            tensor2 = [t.to(out_dtype) for t in tensor2]
        self = _replace_empty(self)

        def compute_fn(self, tensor1, tensor2, scalars):
            """Compute fused foreach results with per-tensor scalars.

            Args:
                self (list[torch.Tensor]): Base tensors added to the scaled fused terms.
                tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
                tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
                scalars (list[Number]): Per-tensor scales for the fused terms.

            Returns:
                tuple[torch.Tensor, ...]: Fused addcmul or addcdiv results.
            """
            return nki_fn(self, tensor1, tensor2, scalars)

        if out is not None:
            return compute_fn, (self, tensor1, tensor2, scalars), {"out": out}, _void_postprocess
        return compute_fn, (self, tensor1, tensor2, scalars), {}, None

    return fn


def _make_addcop_scalarlist_inplace(nki_fn, op):
    def fn(self, tensor1, tensor2, scalars, out=None):
        """Prepare an in-place fused foreach operation with per-tensor scalars.

        Args:
            self (list[torch.Tensor]): Destination tensors for the fused add results.
            tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
            tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
            scalars (list[Number]): Per-tensor scales for the fused terms.
            out (object, optional): Unused registry placeholder. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

        Raises:
            RuntimeError: If lists are incompatible or results cannot be stored in ``self``.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_three_tensor_lists(self, tensor1, tensor2)
        _check_tensors_scalars(self, scalars)
        _check_addcop_dtypes(op, self, tensor1, tensor2)
        _check_inplace_dtype_casting(self, scalars)
        # Keep all lists full-length (see _make_scalar_inplace_op); scalars stays
        # paired 1:1 with self.
        self = _replace_empty(self)

        def compute_fn(self, tensor1, tensor2, scalars):
            """Compute replacement values with per-tensor scalars.

            Args:
                self (list[torch.Tensor]): Base tensors added to the scaled fused terms.
                tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
                tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
                scalars (list[Number]): Per-tensor scales for the fused terms.

            Returns:
                tuple[torch.Tensor, ...]: Replacement addcmul or addcdiv tensor values.
            """
            return nki_fn(self, tensor1, tensor2, scalars)

        return (
            compute_fn,
            (self, tensor1, tensor2, scalars),
            {"out": tuple(self)},
            _void_postprocess,
        )

    return fn


def _make_addcop_tensor(nki_scalarlist_fn, op):
    """Tensor variant: scalars is a 1-dim packed tensor with one value per tensor."""

    def fn(self, tensor1, tensor2, scalars, out=None):
        """Prepare an out-of-place fused foreach operation with packed tensor scales.

        Args:
            self (list[torch.Tensor]): Base tensors added to the scaled fused terms.
            tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
            tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
            scalars (torch.Tensor): Packed scales whose rank and length are not validated.
            out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, output keywords, and postprocessor.

        Raises:
            RuntimeError: If tensor lists are incompatible, ``self`` has bool dtype, or
                ``addcdiv`` receives two all-integral divisor lists.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
            Scale pairing stops at the shortest input.
        """
        _check_three_tensor_lists(self, tensor1, tensor2)
        _check_addcop_dtypes(op, self, tensor1, tensor2)
        self = _replace_empty(self)

        def compute_fn(self, tensor1, tensor2, scalars):
            """Compute fused foreach results with packed tensor scales.

            Args:
                self (list[torch.Tensor]): Base tensors added to the scaled fused terms.
                tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
                tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
                scalars (torch.Tensor): Packed per-tensor scales.

            Returns:
                tuple[torch.Tensor, ...]: Fused addcmul or addcdiv results.
            """
            return nki_scalarlist_fn(self, tensor1, tensor2, scalars)

        if out is not None:
            return (
                compute_fn,
                (self, tensor1, tensor2, scalars),
                {"out": out},
                _void_postprocess,
            )
        return compute_fn, (self, tensor1, tensor2, scalars), {}, None

    return fn


def _make_addcop_tensor_inplace(nki_scalarlist_fn, op):
    """Inplace tensor variant of _make_addcop_tensor (same scalars-as-tensor
    handling). The lists are kept full-length: empties become FX passthroughs
    that capture_backend drops, so list[i] still pairs with scalars[i] and no
    filtered-index remap is needed.
    """

    def fn(self, tensor1, tensor2, scalars, out=None):
        """Prepare an in-place fused foreach operation with packed tensor scales.

        Args:
            self (list[torch.Tensor]): Destination tensors for the fused add results.
            tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
            tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
            scalars (torch.Tensor): One-dimensional tensor containing one scale per tensor.
            out (object, optional): Unused registry placeholder. Defaults to ``None``.

        Returns:
            tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

        Raises:
            RuntimeError: If tensor lists are incompatible or ``self`` has bool dtype.

        Note:
            Validation moves 0-D tensors to the first device and replaces zero-element tensors.
        """
        _check_three_tensor_lists(self, tensor1, tensor2)
        _check_addcop_dtypes(op, self, tensor1, tensor2)
        self = _replace_empty(self)

        def compute_fn(self, tensor1, tensor2, scalars):
            """Compute replacement values with packed tensor scales.

            Args:
                self (list[torch.Tensor]): Base tensors added to the scaled fused terms.
                tensor1 (list[torch.Tensor]): First multiplicative or dividend operands.
                tensor2 (list[torch.Tensor]): Second multiplicative or divisor operands.
                scalars (torch.Tensor): Packed per-tensor scales.

            Returns:
                tuple[torch.Tensor, ...]: Replacement addcmul or addcdiv tensor values.
            """
            return nki_scalarlist_fn(self, tensor1, tensor2, scalars)

        return (
            compute_fn,
            (self, tensor1, tensor2, scalars),
            {"out": tuple(self)},
            _void_postprocess,
        )

    return fn


_ADDCOP_VARIANT_FACTORIES = {
    "scalar": (_make_addcop_scalar, [".Scalar", ".Scalar_out"]),
    "scalar_inplace": (_make_addcop_scalar_inplace, ["_.Scalar"]),
    "scalarlist": (_make_addcop_scalarlist, [".ScalarList", ".ScalarList_out"]),
    "scalarlist_inplace": (_make_addcop_scalarlist_inplace, ["_.ScalarList"]),
    "tensor": (_make_addcop_tensor, [".Tensor", ".Tensor_out"]),
    "tensor_inplace": (_make_addcop_tensor_inplace, ["_.Tensor"]),
}

_ADDCOP_NKI_FNS = {
    "addcdiv": {
        "scalar": foreach_addcdiv_scalar_nki,
        "scalarlist": foreach_addcdiv_scalarlist_nki,
    },
    "addcmul": {
        "scalar": foreach_addcmul_scalar_nki,
        "scalarlist": foreach_addcmul_scalarlist_nki,
    },
}

for _op_name, _nki_fns in _ADDCOP_NKI_FNS.items():
    for _variant_name, (_factory, _suffixes) in _ADDCOP_VARIANT_FACTORIES.items():
        # Tensor variant uses scalarlist nki_fn (packed tensor → list in preprocessing)
        _base = _variant_name.replace("_inplace", "")
        if _base == "tensor":
            _base = "scalarlist"
        _nki_fn = _nki_fns[_base]
        _fn = _factory(_nki_fn, _op_name)
        _fn.__name__ = f"torch_foreach_{_op_name}_{_variant_name}"
        _aten_names = [f"aten::_foreach_{_op_name}{s}" for s in _suffixes]
        register_aten(_aten_names, preprocessing=Preprocessing.SHAPE_ONLY)(_fn)


# --- foreach_lerp ---


def _check_lerp_dtype(self, weight_is_tensor):
    """Reject a bool tensor list for lerp, the same as Tensor.lerp."""
    if self:
        check_lerp_dtype(self[0], self[0] if weight_is_tensor else 0.0)


@register_aten(
    ["aten::_foreach_lerp.Scalar", "aten::_foreach_lerp.Scalar_out"],
    preprocessing=Preprocessing.SHAPE_ONLY,
)
def torch_foreach_lerp_scalar(self, tensors1, weight, out=None):
    """Prepare out-of-place foreach interpolation with one scalar weight.

    Args:
        self (list[torch.Tensor]): Starting tensors.
        tensors1 (list[torch.Tensor]): Ending tensors.
        weight (Number): Interpolation weight shared by every tensor pair.
        out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, output keywords, and postprocessor.

    Raises:
        RuntimeError: If inputs are empty, incompatible, or span devices.
        NotImplementedError: If the first tensor in ``self`` has bool dtype.

    Note:
        Validation moves 0-D tensors to the first device and replaces zero-element tensors.
    """
    _check_tensors_tensors(self, tensors1)
    _check_lerp_dtype(self, weight_is_tensor=False)
    self = _replace_empty(self)

    def compute_fn(self, tensors1, weight):
        """Compute foreach interpolation with one scalar weight.

        Args:
            self (list[torch.Tensor]): Starting tensors.
            tensors1 (list[torch.Tensor]): Ending tensors.
            weight (Number): Shared interpolation weight.

        Returns:
            tuple[torch.Tensor, ...]: Interpolated tensor values.
        """
        return foreach_lerp_scalar_nki(self, tensors1, weight)

    if out is not None:
        return compute_fn, (self, tensors1, weight), {"out": out}, _void_postprocess
    return compute_fn, (self, tensors1, weight), {}, None


@register_aten(["aten::_foreach_lerp_.Scalar"], preprocessing=Preprocessing.SHAPE_ONLY)
def torch_foreach_lerp_scalar_inplace(self, tensors1, weight, out=None):
    """Prepare in-place foreach interpolation with one scalar weight.

    Args:
        self (list[torch.Tensor]): Starting tensors to replace with interpolated values.
        tensors1 (list[torch.Tensor]): Ending tensors.
        weight (Number): Interpolation weight shared by every tensor pair.
        out (object, optional): Unused registry placeholder. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

    Raises:
        RuntimeError: If inputs are empty, incompatible, or span devices.
        NotImplementedError: If the first tensor in ``self`` has bool dtype.

    Note:
        Validation moves 0-D tensors to the first device and replaces zero-element tensors.
    """
    _check_tensors_tensors(self, tensors1)
    _check_lerp_dtype(self, weight_is_tensor=False)
    # Keep both lists full-length (see _make_scalar_inplace_op).
    self = _replace_empty(self)

    def compute_fn(self, tensors1, weight):
        """Compute replacement values for in-place foreach interpolation.

        Args:
            self (list[torch.Tensor]): Starting tensors used as the base values.
            tensors1 (list[torch.Tensor]): Ending tensors.
            weight (Number): Shared interpolation weight.

        Returns:
            tuple[torch.Tensor, ...]: Replacement interpolated tensor values.
        """
        return foreach_lerp_scalar_nki(self, tensors1, weight)

    return (
        compute_fn,
        (self, tensors1, weight),
        {"out": tuple(self)},
        _void_postprocess,
    )


@register_aten(
    ["aten::_foreach_lerp.List", "aten::_foreach_lerp.List_out"],
    preprocessing=Preprocessing.SHAPE_ONLY,
)
def torch_foreach_lerp_list(self, tensors1, weights, out=None):
    """Prepare out-of-place foreach interpolation with tensor weights.

    Args:
        self (list[torch.Tensor]): Starting tensors.
        tensors1 (list[torch.Tensor]): Ending tensors.
        weights (list[torch.Tensor]): Per-element interpolation weights.
        out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, output keywords, and postprocessor.

    Raises:
        RuntimeError: If inputs are empty, incompatible, or span devices.
        NotImplementedError: If the first tensor in ``self`` has bool dtype.

    Note:
        Validation moves 0-D tensors to the first device and replaces zero-element tensors.
    """
    _check_tensors_tensors(self, tensors1)
    _check_tensors_tensors(self, weights)
    _check_lerp_dtype(self, weight_is_tensor=True)
    self = _replace_empty(self)

    def compute_fn(self, tensors1, weights):
        """Compute foreach interpolation with tensor weights.

        Args:
            self (list[torch.Tensor]): Starting tensors.
            tensors1 (list[torch.Tensor]): Ending tensors.
            weights (list[torch.Tensor]): Per-element interpolation weights.

        Returns:
            tuple[torch.Tensor, ...]: Interpolated tensor values.
        """
        return foreach_lerp_list_nki(self, tensors1, weights)

    if out is not None:
        return compute_fn, (self, tensors1, weights), {"out": out}, _void_postprocess
    return compute_fn, (self, tensors1, weights), {}, None


@register_aten(["aten::_foreach_lerp_.List"], preprocessing=Preprocessing.SHAPE_ONLY)
def torch_foreach_lerp_list_inplace(self, tensors1, weights, out=None):
    """Prepare in-place foreach interpolation with tensor weights.

    Args:
        self (list[torch.Tensor]): Starting tensors to replace with interpolated values.
        tensors1 (list[torch.Tensor]): Ending tensors.
        weights (list[torch.Tensor]): Per-element interpolation weights.
        out (object, optional): Unused registry placeholder. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

    Raises:
        RuntimeError: If inputs are empty, incompatible, or span devices.
        NotImplementedError: If the first tensor in ``self`` has bool dtype.

    Note:
        Validation moves 0-D tensors to the first device and replaces zero-element tensors.
    """
    _check_tensors_tensors(self, tensors1)
    _check_tensors_tensors(self, weights)
    _check_lerp_dtype(self, weight_is_tensor=True)
    # Keep all three lists full-length (see _make_scalar_inplace_op).
    self = _replace_empty(self)

    def compute_fn(self, tensors1, weights):
        """Compute replacement values for in-place foreach interpolation.

        Args:
            self (list[torch.Tensor]): Starting tensors used as the base values.
            tensors1 (list[torch.Tensor]): Ending tensors.
            weights (list[torch.Tensor]): Per-element interpolation weights.

        Returns:
            tuple[torch.Tensor, ...]: Replacement interpolated tensor values.
        """
        return foreach_lerp_list_nki(self, tensors1, weights)

    return compute_fn, (self, tensors1, weights), {"out": tuple(self)}, _void_postprocess


@register_aten(
    ["aten::_foreach_lerp.ScalarList", "aten::_foreach_lerp.ScalarList_out"],
    preprocessing=Preprocessing.SHAPE_ONLY,
)
def torch_foreach_lerp_scalarlist(self, tensors1, weight, out=None):
    """Prepare out-of-place foreach interpolation with per-tensor scalar weights.

    Args:
        self (list[torch.Tensor]): Starting tensors.
        tensors1 (list[torch.Tensor]): Ending tensors.
        weight (list[Number]): Per-tensor interpolation weights.
        out (list[torch.Tensor], optional): Output tensors. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, output keywords, and postprocessor.

    Raises:
        RuntimeError: If inputs are empty, incompatible, or span devices.

    Note:
        Validation moves 0-D tensors to the first device and replaces zero-element tensors.
    """
    _check_tensors_tensors(self, tensors1)
    _check_tensors_scalars(self, weight)
    _check_lerp_dtype(self, weight_is_tensor=False)
    self = _replace_empty(self)

    def compute_fn(self, tensors1, weight):
        """Compute foreach interpolation with per-tensor scalar weights.

        Args:
            self (list[torch.Tensor]): Starting tensors.
            tensors1 (list[torch.Tensor]): Ending tensors.
            weight (list[Number]): Per-tensor interpolation weights.

        Returns:
            tuple[torch.Tensor, ...]: Interpolated tensor values.
        """
        return foreach_lerp_scalarlist_nki(self, tensors1, weight)

    if out is not None:
        return compute_fn, (self, tensors1, weight), {"out": out}, _void_postprocess
    return compute_fn, (self, tensors1, weight), {}, None


@register_aten(["aten::_foreach_lerp_.ScalarList"], preprocessing=Preprocessing.SHAPE_ONLY)
def torch_foreach_lerp_scalarlist_inplace(self, tensors1, weight, out=None):
    """Prepare in-place foreach interpolation with per-tensor scalar weights.

    Args:
        self (list[torch.Tensor]): Starting tensors to replace with interpolated values.
        tensors1 (list[torch.Tensor]): Ending tensors.
        weight (list[Number]): Per-tensor interpolation weights.
        out (object, optional): Unused registry placeholder. Defaults to ``None``.

    Returns:
        tuple: Compute function, normalized arguments, aliased outputs, and postprocessor.

    Raises:
        RuntimeError: If inputs are empty, incompatible, or span devices.
        NotImplementedError: If the first tensor in ``self`` has bool dtype.

    Note:
        Validation moves 0-D tensors to the first device and replaces zero-element tensors.
    """
    _check_tensors_tensors(self, tensors1)
    _check_tensors_scalars(self, weight)
    _check_lerp_dtype(self, weight_is_tensor=False)
    # Keep all lists full-length (see _make_scalar_inplace_op); weight (scalar
    # list) stays paired 1:1 with self.
    self = _replace_empty(self)

    def compute_fn(self, tensors1, weight):
        """Compute replacement values for in-place foreach interpolation.

        Args:
            self (list[torch.Tensor]): Starting tensors used as the base values.
            tensors1 (list[torch.Tensor]): Ending tensors.
            weight (list[Number]): Per-tensor interpolation weights.

        Returns:
            tuple[torch.Tensor, ...]: Replacement interpolated tensor values.
        """
        return foreach_lerp_scalarlist_nki(self, tensors1, weight)

    return compute_fn, (self, tensors1, weight), {"out": tuple(self)}, _void_postprocess


# --- Register all binary elementwise foreach ops ---

_OP_REGISTRATIONS = []

_VARIANT_FACTORIES = {
    "scalar": (_make_scalar_op, [".Scalar", ".Scalar_out"]),
    "scalar_inplace": (_make_scalar_inplace_op, ["_.Scalar"]),
    "list": (_make_list_op, [".List", ".List_out"]),
    "list_inplace": (_make_list_inplace_op, ["_.List"]),
    "scalarlist": (_make_scalarlist_op, [".ScalarList", ".ScalarList_out"]),
    "scalarlist_inplace": (_make_scalarlist_inplace_op, ["_.ScalarList"]),
    "tensor": (_make_tensor_op, [".Tensor", ".Tensor_out"]),
    "tensor_inplace": (_make_tensor_inplace_op, ["_.Tensor"]),
}

for _op in ("add", "sub", "mul", "div"):
    for _variant_name, (_factory, _suffixes) in _VARIANT_FACTORIES.items():
        _fn = _factory(_op)
        _fn.__name__ = f"torch_foreach_{_op}_{_variant_name}"
        _aten_names = [f"aten::_foreach_{_op}{s}" for s in _suffixes]
        _OP_REGISTRATIONS.append((_aten_names, _fn))

for _aten_names, _fn in _OP_REGISTRATIONS:
    _is_inplace = any("_." in n for n in _aten_names)
    _is_div = any("_foreach_div" in n for n in _aten_names)
    _is_scalarlist = any("ScalarList" in n for n in _aten_names)
    _validator_variant = (
        "scalarlist"
        if _is_scalarlist
        else "list"
        if any(".List" in n for n in _aten_names)
        else "tensor"
        if any(".Tensor" in n for n in _aten_names)
        else "scalar"
    )
    _validate = (
        _make_div_inplace_validator(_validator_variant) if (_is_inplace and _is_div) else None
    )
    register_aten(
        _aten_names,
        preprocessing=Preprocessing.SHAPE_ONLY,
        validate_static_inputs=_validate,
    )(_fn)
