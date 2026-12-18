"""
NEFF execution for TorchNeuronEager async runtime
"""

import logging
import math
from typing import Final

import torch

import torch_neuronx
from torch_neuronx.kernels.cache_utils import TensorDumper
from torch_neuronx.neuron_dynamo_backend.exceptions import NEFFExecutionError
from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import (
    _EXECUTOR_INPUT_TRANSFORMS,
    PassMutations,
    apply_input_mutations,
    apply_output_mutations,
    get_mutation_copy_back_inputs,
)
from torch_neuronx.neuron_dynamo_backend.settings import _getenv_bool
from torch_neuronx.neuron_dynamo_backend.utils.stablehlo_utils import (
    FunctionIO,
    TensorSpec,
)
from torch_neuronx.neuron_dynamo_backend.wlo_contract import (
    WLOContractError,
    validate_transform,
)

logger = logging.getLogger(__name__)


def _as_plain_tensor(value):
    """Return a plain ``torch.Tensor`` view of a tensor subclass that has no dispatch handler.

    Dynamo gives the backend the caller's tensor subclass instances. Dynamo already traced
    the subclass ``__torch_function__`` into the graph, and it wraps the outputs again after the
    call, so the executor needs only the data. A subclass without its own ``__torch_dispatch__``
    cannot handle an aten op that a dispatch mode declines. AOTAutograd runs the first call of a
    compiled graph under ``_AnalyzeCustomOpInputOutputMode``, which declines every tensor type
    that is not a plain tensor. Thus an executor op on such an input (for example the CPU to
    Neuron copy) failed with "Multiple dispatch failed for aten._to_copy". Inductor does not
    dispatch aten ops on its inputs, so it does not see this.

    The view shares storage with the input, so input mutations and copy-backs still write to the
    caller tensor. ``nn.Parameter`` and subclasses with their own ``__torch_dispatch__`` (wrapper
    subclasses, FakeTensor, FunctionalTensor) are returned unchanged.
    """
    tensor_type = type(value)
    if (
        tensor_type is torch.Tensor
        or not issubclass(tensor_type, torch.Tensor)
        or issubclass(tensor_type, torch.nn.Parameter)
        or tensor_type.__torch_dispatch__ is not torch.Tensor.__torch_dispatch__
    ):
        return value
    with torch._C.DisableTorchFunctionSubclass():
        return value.as_subclass(torch.Tensor)


class Executor:
    """Execute a separately compiled graph through cache-based NEFF execution.

    Args:
        graph_name (str): Human-readable graph name passed to the runtime.
        cache_key (str): Compilation cache key used as the execution handle.
        io_spec (FunctionIO): StableHLO input and output specifications.
        cast_spec (list[TensorSpec]): Output specifications for dtype restoration.
        has_collectives (bool, optional): Mark graphs with collectives. Defaults to ``False``.
        retain_device (bool, optional): Restore the input device type. Defaults to ``False``.
        pass_mutations (list[PassMutations] | None, optional): Ordered I/O mutations.
            Defaults to ``None``.
        alias_buffer_map (dict[int, int] | None, optional): NEFF output-to-input reuse map.
            Defaults to ``None``.
        wlo_transforms (list | None, optional): WLO weight-relayout rules. Defaults to ``None``.
        dump_dir (str | None, optional): Tensor-dump directory. Defaults to ``None``.
        output_devices (list[str | None] | None, optional): Traced output device types for
            ``retain_device``. Defaults to ``None``.

    Raises:
        WLOContractError: If a WLO rule violates its contract, targets an unavailable input,
            or conflicts with an aliased relayout input.
        TypeError: If transpose entries in a WLO rule cannot be sorted together.

    Note:
        ``execute_compiled_graph`` resolves the NEFF by cache key, writes preallocated
        outputs, and enqueues execution asynchronously on the current Neuron stream.
    """

    INT_64_TO_32: Final = {
        torch.int64: torch.int32,
        torch.uint64: torch.uint32,
    }

    def __init__(
        self,
        graph_name: str,
        cache_key: str,
        io_spec: FunctionIO,
        cast_spec: list[TensorSpec],
        has_collectives: bool = False,
        retain_device: bool = False,
        pass_mutations: list[PassMutations] | None = None,
        alias_buffer_map: dict[int, int] | None = None,
        wlo_transforms: list | None = None,
        dump_dir: str | None = None,
        output_devices: list[str | None] | None = None,
    ):
        """Initialize executor with cache key and I/O specifications.

        Args:
            graph_name (str): Human-readable name for the graph.
            cache_key (str): Cache key from compilation phase, used as execution handle.
            io_spec (FunctionIO): Input/output specifications from StableHLO.
            cast_spec (list[TensorSpec]): Output specifications for final dtype casting.
            has_collectives (bool): Whether graph contains collective operations.
            retain_device (bool): Whether to cast results back to the input device (default: False)
            pass_mutations (list[PassMutations] | None): Per-pass input/output mutations.
            alias_buffer_map (dict[int, int] | None): NEFF output→input index map for buffer reuse.
            wlo_transforms (list | None): Weight-layout relayout rules discovered at compile
                time. Each rule follows the shared contract in wlo_contract (reshape = target
                dims, transpose = permutation of the reshape rank); see _prepare_inputs.
            dump_dir (str | None): Directory for tensor I/O dumps. If set, a
                TensorDumper is attached.
            output_devices (list[str | None] | None): Traced device type of each output in
                the caller signature (``None`` for a non-tensor). With ``retain_device``, the
                outputs go to these devices. If ``None``, the outputs go to the input device.
        """
        self.graph_name = graph_name
        self.cache_key = cache_key
        self.io_spec = io_spec
        self.cast_spec = cast_spec
        self.has_collectives = has_collectives
        self.pass_mutations = pass_mutations or []
        self.alias_buffer_map = alias_buffer_map
        self.copy_back_map = get_mutation_copy_back_inputs(self.pass_mutations)

        self.retain_device = retain_device
        self.output_devices = output_devices
        self._tensor_dumper = TensorDumper(dump_dir) if dump_dir else None
        self._execution_counter = 0

        self.wlo_transforms = wlo_transforms or []
        self._wlo_cache: dict[int, tuple[int, torch.Tensor]] = {}
        # (cast_spec, copy of copy_back_map, plan) of _copy_back_plan
        self._copy_back_plan_cache = None

        relayout_indices = set()
        for t in self.wlo_transforms:
            validate_transform(t)
            if not 0 <= t["input_index"] < len(self.io_spec.inputs):
                raise WLOContractError(
                    f"WLO transform input_index {t['input_index']} out of range for a graph "
                    f"with {len(self.io_spec.inputs)} input(s); the relayout rules do not match "
                    "this graph (likely a stale or mismatched cache entry)"
                )
            relayout_indices.add(t["input_index"])

        # A relayout buffer holds permuted bytes under the caller's original shape, so it can
        # be neither end of an alias. Rejected at construction, before the NEFF writes.
        for out_idx, neff_in_idx in (alias_buffer_map or {}).items():
            if neff_in_idx in relayout_indices:
                raise WLOContractError(
                    f"Output {out_idx} aliases input {neff_in_idx}, whose bytes are relaid out "
                    "for weight-layout optimization. A relaid-out buffer can serve as neither "
                    "end of an alias: a mutation cannot be copied back in the caller's layout, "
                    "and a passthrough would return permuted bytes and poison the relayout "
                    "cache."
                )

        logger.debug(
            f"Executor initialized: cache_key={cache_key}, has_collectives={has_collectives}"
        )
        logger.debug(
            f"Inputs: {len(self.io_spec.inputs)}, " f"Outputs: {len(self.io_spec.outputs)}"
        )

    def _prepare_inputs(self, inputs, device_id):
        """Prepare inputs for execution with device transfer and dtype conversion.

        Neuron hardware doesn't support 64-bit dtypes natively. This method:
        - Converts Python scalars to scalar tensors
        - Transfers CPU tensors to neuron device
          (unless TORCH_NEURONX_DYNAMO_DISABLE_CPU_AUTOCOPY=1)
        - Downcasts 64-bit dtypes (int64, uint64, float64) to 32-bit equivalents
        - Handles scalar tensors by reshaping before view operation

        Only the inputs that ``_C._graph_inputs_to_prepare`` lists, and the inputs with a WLO rule,
        run this step, in input order.

        Args:
            inputs (Iterable): Input tensors and scalars.
            device_id (int): Target neuron device ID.

        Returns:
            list[torch.Tensor]: Prepared inputs as tensors on neuron device.

        Raises:
            RuntimeError: If CPU tensors are provided and
                          TORCH_NEURONX_DYNAMO_DISABLE_CPU_AUTOCOPY=1.
        """
        device_str = f"neuron:{device_id}"
        prepared = list(inputs)
        selected = torch_neuronx._C._graph_inputs_to_prepare(prepared)
        wlo = {}
        for transform in self.wlo_transforms:
            wlo.setdefault(transform["input_index"], transform)  # an input's first rule applies
        if wlo:
            selected = sorted(set(selected).union(i for i in wlo if i < len(prepared)))
        for i in selected:
            inp = prepared[i]
            tensor = self._prepare_input(i, inp, device_str)
            if i in wlo:
                tensor = self._relayout_wlo_input(i, inp, tensor, wlo[i])
            prepared[i] = tensor
        return prepared

    def _prepare_input(self, i, inp, device_str):
        """Return input ``i`` as a contiguous device tensor of a dtype the NEFF takes."""
        # Convert Python scalars to scalar tensors
        if not isinstance(inp, torch.Tensor):
            tensor = torch.tensor(inp, device=device_str)
        elif inp.device.type == "cpu":
            if _getenv_bool("TORCH_NEURONX_DYNAMO_DISABLE_CPU_AUTOCOPY", False):
                raise RuntimeError(
                    f"Input tensor at index {i} is on cpu device, expected neuron. "
                    "Move tensor to Neuron device first with tensor.to('neuron')"
                )
            tensor = inp.to(device_str)
        else:
            tensor = inp

        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        if tensor.dtype in self.INT_64_TO_32:
            if tensor.dim() and tensor.shape[-1] == 1 and tensor.stride(-1) != 1:
                tensor = tensor.clone(memory_format=torch.contiguous_format)
            if tensor.dim() == 0:
                tensor = tensor.reshape(1).view(self.INT_64_TO_32[tensor.dtype])
            else:
                tensor = tensor.view(self.INT_64_TO_32[tensor.dtype])
        elif tensor.dtype == torch.float64:
            tensor = tensor.to(torch.float32)
        elif tensor.dtype == torch.complex128:
            tensor = tensor.to(torch.complex64)
        return tensor

    def _relayout_wlo_input(self, index, inp, tensor, transform):
        """Return the WLO relayout of input ``index``, cached while the weight is unchanged."""
        ptr = inp.data_ptr() if isinstance(inp, torch.Tensor) else id(inp)
        cached = self._wlo_cache.get(index)
        if cached is not None and cached[0] == ptr:
            return cached[1]
        original_shape = tensor.shape
        reshape_numel = math.prod(transform["reshape"])
        if reshape_numel != tensor.numel():
            raise RuntimeError(
                f"WLO: transform for input {index} expects {reshape_numel} elements "
                f"(reshape={transform['reshape']}) but the runtime tensor has {tensor.numel()} "
                f"(shape={tuple(original_shape)}, dtype={tensor.dtype}). The weight-layout rules "
                "do not match this input; refusing to relayout."
            )
        # Apply the wlo_contract relayout: reshape to the target dims, permute, then materialize
        # the optimal byte layout with contiguous(). The final reshape is the compiler's
        # reshape-back -- reconstructed from original_shape, which always equals the weight's
        # original shape -- so the NEFF still sees the original shape with only the bytes
        # relaid out.
        tensor = (
            tensor.reshape(transform["reshape"])
            .permute(transform["transpose"])
            .contiguous()
            .reshape(original_shape)
        )
        self._wlo_cache[index] = (ptr, tensor)
        return tensor

    def _process_outputs(self, outputs):
        """Process execution outputs with dtype upcasting and shape correction.

        Neuron hardware operates on 32-bit dtypes, so this method restores
        original 64-bit dtypes where needed. For aliased passthrough outputs
        that reuse an input buffer, inserts view ops to match expected shapes.

        Args:
            outputs (list[torch.Tensor]): Output tensors from graph execution.

        Returns:
            list[torch.Tensor]: Tensors with dtypes matching cast_spec.
        """
        tensors = []
        for tensor, cast_spec in zip(outputs, self.cast_spec, strict=False):
            if cast_spec.dtype in self.INT_64_TO_32:
                tensor = tensor.view(cast_spec.dtype).reshape(cast_spec.shape)
            elif cast_spec.dtype == torch.float64 or cast_spec.dtype == torch.complex128:
                tensor = tensor.to(cast_spec.dtype)
            tensors.append(tensor)

        return tensors

    def _allocate_output(self, i, out, neuron_inputs, device_str):
        """Allocate a single output buffer for graph execution.

        For aliased outputs (in-place mutations) or pass-through outputs,
        reuses the corresponding input buffer. For other outputs,
        allocates a new empty tensor.

        Args:
            i (int): Output index in io_spec.outputs.
            out (TensorSpec): Tensor specification for this output.
            neuron_inputs (list[torch.Tensor]): List of prepared input tensors.
            device_str (str): Target device string (e.g., "neuron:0").

        Returns:
            torch.Tensor: Reused input buffer or newly allocated empty tensor.
        """
        if self.alias_buffer_map and i in self.alias_buffer_map:
            in_idx = self.alias_buffer_map[i]
            assert in_idx < len(neuron_inputs), (
                f"alias_buffer_map[{i}]={in_idx} is out of range for neuron_inputs "
                f"(len={len(neuron_inputs)})"
            )
            return neuron_inputs[in_idx]

        return torch.empty(out.shape, dtype=out.dtype, device=device_str)

    def _cast_output_device(self, original_inputs, outputs):
        """
        Cast output tensors to the same device as the original inputs when
        retain_device=True is set.

        Args:
            original_inputs: The original input tensors passed to the executor.
            outputs: The output tensors from the graph execution.

        Yields:
            torch.Tensor: Output tensors cast to the same device as the inputs.
        """
        output_device = None

        # Identify the input device type
        for inp in original_inputs:
            if inp is None or not isinstance(inp, torch.Tensor):
                continue
            if output_device is None:
                output_device = inp.device.type
            elif inp.device.type != output_device:
                raise NEFFExecutionError(
                    f"cannot mix input devices with TORCH_NEURONX_RETAIN_DEVICE_MODE=1, "
                    f"got {output_device} and {inp.device.type}"
                )

        for i, output in enumerate(outputs):
            if (
                output is not None
                and output_device is not None
                and output.device.type != output_device
            ):
                if i in self.copy_back_map:
                    # Mutation result: copy back into the original caller input tensor
                    original_input = original_inputs[self.copy_back_map[i]]
                    yield original_input.copy_(output.to(original_input.device))
                    continue
                yield output.to(output_device)
            else:
                yield output

    def _copy_back_plan(self):
        """Return the static part of the copy-back checks: index bounds and expected shapes.

        It depends only on ``copy_back_map`` and ``cast_spec``, so it is built once and reused
        while the map compares equal and ``cast_spec`` is the same object (a tuple of frozen
        TensorSpecs with tuple shapes in production; editing a list-valued ``cast_spec``, or a
        list-valued spec shape, in place is not supported). A serving graph has one entry per KV
        cache it writes, and rebuilding this per call cost about a third of a microsecond per
        entry on a CPU host.

        Returns:
            tuple | None: ``(lowest caller index, highest caller index, ((caller index, expected
            torch.Size or None when dynamic), ...))``, or None when the metadata cannot be
            planned (an output index past ``cast_spec``, a spec that is not a TensorSpec, a caller
            index that is not an int, a shape that is not integers), which leaves every check to
            the full loop.
        """
        cached = self._copy_back_plan_cache
        if cached is not None and cached[0] is self.cast_spec and cached[1] == self.copy_back_map:
            return cached[2]
        plan = None
        try:
            entries = []
            for out_idx, caller_in_idx in self.copy_back_map.items():
                spec = self.cast_spec[out_idx]
                shape = None if spec.is_dynamic() else torch.Size(spec.shape)
                entries.append((caller_in_idx, shape))
        except (AttributeError, IndexError, TypeError):
            pass
        else:
            indices = [caller_in_idx for caller_in_idx, _ in entries]
            if all(type(caller_in_idx) is int for caller_in_idx in indices):
                plan = (min(indices, default=0), max(indices, default=-1), tuple(entries))
        self._copy_back_plan_cache = (self.cast_spec, dict(self.copy_back_map), plan)
        return plan

    def _validate_copy_back_targets(self, inputs):
        """Check the copy-back metadata before anything executes.

        Once the NEFF has written its aliased buffers a raise cannot unwind them. A negative
        index would resolve from the end and copy over an unrelated caller tensor.

        Every call checks every target: the bounds once against the input count, then each
        target's type and static shape. Only when one fails does the full loop below run, to
        raise with the first problem named.
        """
        plan = self._copy_back_plan()
        if plan is not None and plan[0] >= 0 and plan[1] < len(inputs):
            for caller_in_idx, shape in plan[2]:
                orig = inputs[caller_in_idx]
                if not isinstance(orig, torch.Tensor) or (
                    shape is not None and orig.shape != shape
                ):
                    break
            else:
                return
        for out_idx, caller_in_idx in self.copy_back_map.items():
            if not 0 <= caller_in_idx < len(inputs):
                raise NEFFExecutionError(
                    f"Output {out_idx} mutates caller input {caller_in_idx}, which is out of "
                    f"range for the {len(inputs)} input(s) passed; the mutation metadata does "
                    "not match this call (likely a stale or mismatched cache entry)"
                )
            orig = inputs[caller_in_idx]
            if not isinstance(orig, torch.Tensor):
                raise NEFFExecutionError(
                    f"Output {out_idx} holds a mutation result for caller input "
                    f"{caller_in_idx}, which is a {type(orig).__name__} rather than a tensor; "
                    "the mutation metadata does not match this call (likely a stale or "
                    "mismatched cache entry)"
                )
            # TensorSpec.dtype is not coerced, so only shape is comparable here, and only
            # when static. The write-back checks both against the real tensors.
            spec = self.cast_spec[out_idx]
            if not spec.is_dynamic() and tuple(spec.shape) != tuple(orig.shape):
                raise NEFFExecutionError(
                    f"Output {out_idx} has shape {tuple(spec.shape)} but the input it mutates "
                    f"has shape {tuple(orig.shape)}; refusing to copy back"
                )

    def _writeback_shadowed_aliases(self, inputs, tensors):
        """Copy a mutation result into the caller's tensor when the NEFF did not write it.

        The caller's tensor is returned either way, which is the aten out= identity, so a
        mutated output carries the device of the tensor it mutates rather than the execution
        device.

        Known limitation: if two mutated inputs share storage and only one was given a
        separate buffer, this copy applies a result computed from the pre-call bytes over
        storage the other mutation already updated. Overlap is not detected, because telling
        it apart from disjoint slices of one allocation needs interval arithmetic over strides.
        """
        # copy_ broadcasts a mismatched shape and casts a mismatched dtype rather than
        # failing, so check everything before copying anything.
        pending = []
        for out_idx, caller_in_idx in self.copy_back_map.items():
            orig = inputs[caller_in_idx]
            result = tensors[out_idx]
            if result is orig:
                # The NEFF wrote the caller's own tensor object (an aliased input that needed no
                # preparation): same device, storage, shape and stride, so nothing to compare.
                continue
            if (
                result.device == orig.device
                and result.data_ptr() == orig.data_ptr()
                and result.shape == orig.shape
                and result.stride() == orig.stride()
            ):
                # The NEFF wrote this in place. Read from the storage so the int64 view()
                # downcast, a new tensor object over the same memory, is covered too.
                tensors[out_idx] = orig
                continue
            if orig.shape != result.shape:
                raise NEFFExecutionError(
                    f"Output {out_idx} has shape {tuple(result.shape)} but the input it "
                    f"mutates has shape {tuple(orig.shape)}; refusing to copy back"
                )
            if orig.dtype != result.dtype:
                raise NEFFExecutionError(
                    f"Output {out_idx} has dtype {result.dtype} but the input it mutates "
                    f"has dtype {orig.dtype}; refusing to copy back"
                )
            pending.append((out_idx, orig, result))

        for out_idx, orig, result in pending:
            orig.copy_(result.to(orig.device) if result.device != orig.device else result)
            tensors[out_idx] = orig
        return tensors

    def __call__(self, *inputs) -> tuple[torch.Tensor, ...]:
        """Execute the compiled graph using cache-based execution.

        Workflow:
        1. Apply input mutations (remove/add inputs as specified by FX passes)
        2. Validate input count matches io_spec.inputs
        3. Prepare inputs (device transfer + dtype downcast)
        4. Allocate output buffers with 32-bit dtypes
        5. Execute compiled graph via C++ runtime
        6. Process outputs (dtype upcast to match specs)
        7. Apply output mutations (restore original signature)

        Args:
            *inputs: Input tensors matching the original graph signature.

        Returns:
            tuple[torch.Tensor, ...]: Output tensors matching the original graph signature.

        Raises:
            NEFFExecutionError: If input count doesn't match expected count after mutations.
        """
        logger.debug(f"Executor invoked: cache_key={self.cache_key}")

        device_id = torch.neuron.current_device()
        device_str = f"neuron:{device_id}"

        # Work on plain tensor views of subclass inputs (see _as_plain_tensor).
        inputs = tuple(_as_plain_tensor(inp) for inp in inputs)

        # Apply input mutations to transform caller inputs into NEFF inputs. The executor reuses
        # the shard index tensor it injects: it only passes it to the graph as an input.
        mutated_inputs = apply_input_mutations(
            list(inputs), self.pass_mutations, device_str, _EXECUTOR_INPUT_TRANSFORMS
        )

        if len(mutated_inputs) != len(self.io_spec.inputs):
            raise NEFFExecutionError(
                f"Expected {len(self.io_spec.inputs)} inputs after mutations, "
                f"got {len(mutated_inputs)}"
            )

        self._validate_copy_back_targets(inputs)

        neuron_inputs = self._prepare_inputs(mutated_inputs, device_id)

        neuron_outputs = [
            self._allocate_output(i, out, neuron_inputs, device_str)
            for i, out in enumerate(self.io_spec.outputs)
        ]

        execution_count = self._execution_counter
        self._execution_counter += 1
        if self._tensor_dumper:
            self._tensor_dumper.dump_tensors(neuron_inputs, execution_count, is_input=True)

        logger.debug(f"Calling execute_compiled_graph: cache_key={self.cache_key}")
        torch_neuronx._C.execute_compiled_graph(
            self.graph_name,
            self.cache_key,
            neuron_inputs,
            neuron_outputs,
            self.has_collectives,
        )

        if self._tensor_dumper:
            self._tensor_dumper.dump_tensors(neuron_outputs, execution_count, is_input=False)

        tensors = self._process_outputs(neuron_outputs)
        tensors = self._writeback_shadowed_aliases(inputs, tensors)

        if self.retain_device and self.output_devices is None:
            # Apply copy-back from NEFF outputs directly back to caller inputs
            tensors = list(self._cast_output_device(inputs, tensors))

        # Apply output mutations to restore original graph signature
        tensors = apply_output_mutations(tensors, self.pass_mutations, device_str, list(inputs))

        if self.retain_device and self.output_devices is not None:
            tensors = self._restore_traced_devices(tensors)

        return tuple(tensors)

    def _restore_traced_devices(self, outputs):
        """Move each output to the device type that the traced graph gives it.

        The trace is the reference for each output: a CPU input or an explicit
        ``device="cpu"`` gives a CPU output, and a Neuron input gives a Neuron output.
        Thus one graph can have inputs on different devices.
        """
        if len(outputs) != len(self.output_devices):
            raise NEFFExecutionError(
                f"The graph has {len(outputs)} output(s) but the trace gives "
                f"{len(self.output_devices)} output device(s). Clear the compilation cache "
                "and compile again."
            )
        return [
            out.to(device)
            if device is not None and isinstance(out, torch.Tensor) and out.device.type != device
            else out
            for out, device in zip(outputs, self.output_devices, strict=True)
        ]
