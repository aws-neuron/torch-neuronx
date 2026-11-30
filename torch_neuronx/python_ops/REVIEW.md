# Review instructions: eager operations

Perspectives: `performance`.

## What Important means here

- A result that differs from PyTorch on CPU in value, dtype, shape, error type, error order, or side effects.
- An unsupported input that returns a wrong value. Raise an error or move the operation to CPU instead.
- A silent CPU fallback for an operation that the description says runs on Neuron.
- An added host sync or transfer on the per-op path that the description does not state.
- An NKI kernel that loses accuracy on bf16 or fp16 input where its docstring promises fp32 accumulation.

## Always check

- The test can tell a Neuron run from a CPU fallback.
- The out-of-place, in-place, `out=`, and backward forms all get the fix.

Read `docs/AI-python-ops.md` before you apply the checks below.

### Registration
- Use `@neuron_op` or `@register_aten`, not new manual registration plumbing.
- Subclass the correct `OperationImplementation` variant.
- Override `_execute_impl` by default, so that `OperationImplementation.execute` keeps the common policy.
- Override `execute` only when the implementation owns wrapper-level policy, autograd, or specialized dispatch. Examples: `TorchMlirOpImpl.execute` (preprocessing and int64 policy), `ContiguousBroadcastImpl.execute` (autograd), `GatherNKIImpl.execute` (NKI gather dispatch).
- Keep `can_handle()` cheap, pure, and free of tensor allocation.
- Justify the priority against lower-priority implementations.
- Set `DISABLE_DTYPE_AUTOCAST` when exact input dtypes affect semantics. Set `DISABLE_EMPTY_SHORTCIRCUIT` when empty inputs must still execute.
- Put a new MLIR operation in the existing operation-family file when possible.
- Mark only graph-changing or specialization arguments as static. Keep a plain scalar operand dynamic.
- Use one registration for the functional and output forms. Use separate overload functions only when the registration metadata differs.
- Keep Python and C++ registration consistent for a performance-sensitive operation.

### Cast policy and contiguity
- Use `bounce_64bit` for float64 and int64 transfer decisions.
- Use `ensure_contiguous_on_device` for Neuron tensors, not `tensor.contiguous()`.
- Use the standard CPU-to-Neuron, Neuron-to-CPU, and device copy helpers.
- Validate the memory format, or reject an unsupported layout with a clear error.
- Route dtype-cast warnings through the one-time warning helper.
- Test exact integer behavior when a cast can truncate indices.

### NKI integration
- Match the neighboring NKI path. One wrapper does not fit every operation.
- For `@nki_op`, trace `NKIHOPCaller` through the compile HOP path and the eager `_C._nki_dispatch_eager` path into `NkiDispatchCore`.
- Use `NKITorchMlirOpImpl` when the HOP or lowering path compiles the global NKI operation through torch-mlir.
- Use `register_dynamic_nki` and a `DynamicNkiEntry` for an ATen dynamic-kernel adapter.
- A local NKI dispatch key includes the kernel, constants, grid, tensor metadata, and other behavior that the compiled IR does not encode. It does not repeat identity inputs that the serialized HLO or the compiler configuration already encode.
- List every mutated argument name in `mutates_args`.
- Give a trainable operation an autograd path. Lower the separate backward operation when eager backward dispatches one.
- Test that forward and backward both execute on Neuron when the support claim requires it.
- Update `docs/torch_api_compatibility.md` only for the complete operation contract.

### HLO precompile cache
- For a change to `torch_neuronx/python_ops/compilation/hlo_cache.py`, check the key, the manifest, and the local schema version. Artifacts made under old semantics must become cache misses.
