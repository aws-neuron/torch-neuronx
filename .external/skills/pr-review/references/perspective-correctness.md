# Correctness Review Perspective

Question: does the change give the same result as PyTorch on CPU for every valid and invalid input?
Compare the change against PyTorch CPU behavior, the callers, and the sibling paths outside the diff.
The reference is CPU behavior, not the intent in the description. This perspective always runs.
Concurrency, object lifetime, and cache keys belong to the shared-state perspective. Report them there.
This perspective also checks backward compatibility. Read [the compatibility guide](bc-guidelines.md) when the change touches a public surface.

## How to review

1. Read the description. Write down each behavior that the change claims to fix or add.
2. Read the full diff. For each changed op, lowering, decomposition, or dispatch branch, find the
   PyTorch CPU reference. Use the ATen schema, the meta registration, and the CPU kernel.
3. Make a list of the inputs that the reference accepts: 0-d, empty, one-element lists, negative dims,
   broadcast shapes, each dtype, non-contiguous views, conj or neg views, and explicit devices.
4. For each item in the list, follow the new code. Record the output value, dtype, shape, error, and side effects.
5. Find every early return, gate, and fallback in the changed code. Ask what each skipped step was for.
6. Search for sibling sites. Use `git grep` on the changed function name, the old signature, and the
   pattern that the fix changes. Include in-place, `out=`, backward, eager, and `torch.compile` forms.
7. Read the failure paths: `except` blocks, `TORCH_CHECK` sites, CPU fallback calls, and status returns.
8. Write the suspect input and the expected CPU result in the finding. Do not run code.

## Defect classes

### Silent fallback or swallowed failure
- Rule: A failure must be visible. The code must raise, warn, or fall back through the documented policy.
- Why: A swallowed error, a silent default, or a quiet retry hides a wrong result or a hang.
- Detect: Search the diff for `except Exception`, a bare `except: pass`, `return None` on an unmapped key,
  log-and-continue on a state mismatch, and `zip` over two lists that must have the same length.
  Look for a lookup that falls back to a looser match or to a default object (for example the default
  process group or the default generator).
  Check that a new failure uses the same error type as other lowering failures, so the eager-fallback
  setting still applies. See `torch_neuronx/neuron_dynamo_backend/backend.py`.
  Check that an internal call does not hard-code a fallback that overrides the user setting
  `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS`.
  Check that a retry does not mask a hang. An interrupted test session is not a retryable failure.
  Check that a C++ callback that clears a Python error lets `KeyboardInterrupt` and `SystemExit` through.
- Accepted fix: Raise a clear error. Replace a patch-up "safety net" with an invariant check that throws.
  Return a match failure when a required property is unknown. Add a length check before `zip`.
  Warn once when a correctness feature cannot detect its target.
- Not a defect when: An op with only real inputs falls back to CPU like any unregistered op. This is the
  baseline policy. A benchmark script tries the next device after an `except` block.
- Label: Important when the hidden failure can give a wrong result or a hang. Nit for a script or report.

### Sibling site not updated
- Rule: Apply the fix, the new validation, or the new argument to every site that has the same pattern.
- Why: The fix covers one form. The sibling forms keep the defect or break with the new contract.
- Detect: For a changed signature or return type, search for each caller outside the diff.
  For a moved function, search for each importer and test that uses the old location.
  For a fix to one op, search for the in-place, `out=`, coalesced, and backward variants.
  For new validation in one overload, check that each sibling overload runs the same validation.
  For a new kernel argument, check fallback execute paths and shift positional indices such as `static_argnums`.
  For a removed field, check code behind conditional-compilation guards.
  For a replaced upstream decomposition, check that each overload it covered is registered, including `out=`.
  For a compiler workaround in one op, check sibling ops that emit the same pattern.
  For a fix to a dispatch-key bypass, search for the same bypass in other ops.
- Accepted fix: Update each sibling in the same change. Register the decomposition for each overload with
  `out_wrapper`. Pass the new argument through each wrapper script.
- Not a defect when: The sibling path never receives the input. Example: dynamic shapes go to a different
  decomposition, so a static-shape fix does not apply to them.
- Label: Important.

### Eager, compile, and alternate path divergence
- Rule: Eager, `torch.compile`, and each alternate path must give the same result and the same failure policy.
- Why: A fix in one path leaves the other path wrong. A path chosen at call time can differ at replay.
- Detect: For a fix in an eager kernel under `torch_neuronx/python_ops/`, check the compile path in
  `torch_neuronx/neuron_dynamo_backend/decompositions.py`, and the reverse.
  For an op added for compile, check that it is registered and tested for eager.
  Check that the eager and compile paths handle a transform failure in the same way.
  Check that a dispatch decision does not skip the CPU-fallback branch before a transform that can fail.
  Check the `requires_grad` branch as well as the no-grad branch.
  Check that activation checkpoint forward and recompute take the same path.
  Check that a traced graph replayed on new inputs does not read a constant captured at trace time.
  Check that a `make_fx` trace records the computation, not an uninitialized allocation.
  Do not disable all active dispatch modes to hide internal ops. Tracing modes then miss the op.
  Check that an outlined subgraph binds symbolic-int placeholders like the main importer.
  Check that an automatic compile path rejects inputs that eager rejects.
- Accepted fix: Put the rewrite in one decomposition that eager and compile share. Catch a transform failure
  at the dispatcher, restore the original arguments, and apply the fallback policy.
  Under an active dispatch mode, run the CompositeImplicitAutograd decomposition.
- Not a defect when: The compile path is a known gap that the change tracks. Label that case Question.
- Label: Important for a wrong result or a new hard error. Question for a tracked parity gap.

### Input validation parity
- Rule: Reject each input that PyTorch CPU rejects. Accept each input that PyTorch CPU accepts.
- Why: A missing check gives a wrong value or a raw compiler error. An extra check rejects valid code.
- Detect: Compare each argument check with the CPU kernel. Look for a negative std, an uneven split size,
  a padding larger than half the kernel, a zero block size, and an empty token dimension.
  When a rewrite adds or forces a dimension (for example `view_as_real`), validate and wrap the user dim
  against the original rank first. See `WrapComplexDim` in `torch_neuronx/csrc/core/dispatch/StructuralComplexOps.cpp`.
  Check that rank checks cover every operand, not only the first two.
  Validate dtypes once on the original arguments, before the downcast. See the `validate_static_inputs`
  hook in `torch_neuronx/python_ops/torch_mlir/kernel.py`.
  For `out=` or `grad_input=`, check that an output that cannot hold the result dtype raises like CPU.
  Check that a lowering accepts each argument form that PyTorch accepts, such as one-element kernel lists.
  When an API removes keyword arguments, check that `**kwargs` does not accept them silently.
  Validate argument counts at the binding, before work goes asynchronous.
- Accepted fix: Add the CPU check before any size arithmetic. Synthetic example:

  ```python
  # before: block_size=0 raises ZeroDivisionError
  n_blocks = k // block_size
  # after: same check and error type as the reference op
  torch._check(block_size > 0 and k % block_size == 0, lambda: f"k={k} is not divisible by block_size={block_size}.")
  ```
- Not a defect when: A guard is more permissive than CPU but still blocks the inputs that give wrong values.
- Label: Important for a wrong value or a rejected valid input. Nit for a CLI or test script argument.

### Error type, message, and check order
- Rule: Raise the same exception type as CPU. Use the CPU message. Run the checks in the CPU order.
- Why: OpInfo `error_inputs` tests and user code match on the type and the first line of the message.
- Detect: Find each check that a case can fail more than once (for example rank and dtype). Compare the
  order with the CPU kernel. Find early returns and skips that run before validation: an empty-output
  shortcut during tracing, or a skip of zero-element pairs before broadcast validation.
  Check that a boolean mask shape is validated before the mask becomes integer indices.
  Find a CPU fallback whose only purpose is to let CPU raise the error.
  Check that an asynchronous error path keeps the native exception type. A rebuilt `runtime_error` loses it.
  Check that a copied message names the correct op.
- Accepted fix: Raise directly with `TORCH_CHECK_INDEX` or the matching `TORCH_CHECK` variant. Do not
  record a fallback. Move preprocessing and validation before the shortcut. Scope a shortcut to the one op
  that needs it. Derive the condition from a sweep of CPU behavior, and test it against CPU.
- Label: Important for a wrong exception type or a skipped check. Nit for message wording.

### Numerics: precision, rounding, and boundary values
- Rule: Match the CPU value at edge inputs and keep the CPU accumulation precision.
- Why: A different formula, a lower-precision carry, or a wrong rounding mode gives a silently wrong result.
- Detect: Check boundary inputs such as 0, -0, inf, and NaN against the PyTorch formula. A mask with `>=`
  instead of `>` changes the gradient at 0.
  Check that a low-precision path computes in the opmath dtype (float32) and rounds once.
  Check that a carried state across tiles stays in float32.
  Check that an integer index or count built with fp32 ops (cumsum, arange) guards sizes above 2^24.
  Check that a decomposed fused op (for example fma) matches the reference at `rtol=0, atol=0`.
  Check a decomposition for terms that can reach inf and then NaN.
  Check that a floor-divide lowering floors. C++ integer division truncates toward zero.
  Check that a masked backward masks the gradient again after the derivative.
  Check that a device fast path does not silently downcast (for example complex128 to float64 lanes).
  Check that a pattern match that samples values covers the full domain, including negative values.
- Accepted fix: Use the decomposition that matches PyTorch at the boundary. Raise above 2^24 so that the
  op runs on CPU. Use floor and ceil division that match the PyTorch shape formula.
- Not a defect when: The variant supports only one output dtype, and the cast order gives the reference
  accumulation for that dtype.
- Label: Important.

### Dtype and shape rules
- Rule: The output dtype, the output shape, and the dtype mapping must match CPU and the meta registration.
- Why: A hard-coded dtype or shape gives a wrong result that tests with default shapes do not show.
- Detect: Look for a hard-coded output dtype. Cast to the target dtype (for example `self.dtype`).
  Use `torch.result_type` for promotion, not hand-written rules.
  Check each dtype that a helper maps, not only the dtypes the fix targets. Example: a float64 entry.
  Check that a packed view does not reinterpret one dtype as another with a different bit layout.
  In a decomposition of a broadcasting op, type each intermediate from its own operand.
  Check hard-coded empty results against the PyTorch shape rule. An all-false mask keeps the
  un-indexed dimensions. See `ZeroSizeIndexResultSizes` in `torch_neuronx/csrc/core/dispatch/NeuronDispatcher.cpp`.
  Apply a default output reshape only to ops whose output shape equals the input shape.
  In MLIR patterns under `third_party/torch-mlir/`, check `hasDtype()` before the code reads the dtype.
  When a lowering removes a dtype upcast, check int8, uint8, and int16 in eager and compile.
  Check that the execution context keeps the original-precision inputs when output dtypes come from it.
- Accepted fix: Compute the shape from the PyTorch rule. Limit a dtype fix to the dtypes it targets and
  return `NotImplemented` for the others.
- Not a defect when: PyTorch makes the result dtype follow `self`, so a cast of a scalar `src` is correct.
  Compare with CPU and the meta registration, not with the current device behavior.
- Label: Important.

### Storage aliasing and input deduplication
- Rule: Two tensors share one buffer only when they need the same bytes at the same offset and layout.
- Why: A wrong merge or a missed overlap makes one view read data that another write changed.
- Detect: In `torch_neuronx/csrc/core/lazy_materialization/LazyTransformationManager.cpp` and in concatenation
  validation, check that the dedup key holds each field that changes the kernel input: storage base,
  offset, shape, and stride. Reject a key that adds a pointer and an offset arithmetically. Two
  allocations can give the same sum.
  Check that a region match accounts for strides. A tensor and its transpose have the same size and offset.
  For a fused list op, check overlap between each destination and each source, and between destinations.
  For an out-of-place identity op (for example `cat` of one tensor), check that the result is a copy.
- Accepted fix: Key on a tuple of raw fields and reuse one key helper. Keep a check only as a guard.
  Require a contiguity proof before a match. Send overlapping list entries pairwise.
  Test two views of one storage that need different base offsets.
- Not a defect when: All tensors at that point are contiguous, so the shape implies the stride.
- Label: Important.

### In-place updates and side effects
- Rule: Keep each side effect of the reference op on every path, including fallback paths.
- Why: A missed in-place update gives stale state with no error.
- Detect: Check that a decomposition performs in-place updates such as running statistics.
  Check that a fallback that runs a functionalized graph copies mutation outputs back to the inputs.
  Check that a graph output that returns an input after an in-place copy uses the mutated value.
  Check that a pass does not run graph-wide dead code elimination on a non-functional Dynamo graph.
  Check that the code does not pop or mutate caller arguments before a `can_handle` check.
  Check that a failed call is not replayed automatically. Version counters do not cover Python side effects.
- Accepted fix: Copy mutation outputs back before the fallback filters outputs. Remove a decomposition
  that drops the side effect. Test that the input tensor is mutated.
- Label: Important.

### Lazy conjugate and negative bits
- Rule: A path that reads raw storage must materialize or reject lazy conj and neg bits.
- Why: `view_as_real` and raw kernels read physical values. The result is silently wrong.
- Detect: Search the diff for `view_as_real`, raw kernel launches, and new `copy_` fast paths. Check
  `is_conj()` and `is_neg()` on the source and on the destination. Test both copy directions.
- Accepted fix: Return false from the fast path for conj or neg inputs so they take the generic path.
  Move the destination bits to the source and redispatch against a bit-cleared destination.
- Label: Important. Pre-existing for a known gap that the change tracks with a test.

### Kernel eligibility gate
- Rule: A gate must reject each input that the kernel cannot handle, so the input falls back.
- Why: A gate that misses a shape, a dtype, or a value sends a valid input to a kernel that fails.
- Detect: List each assumption of the kernel: batch, sequence, and head dims of Q against K and V,
  zero-size dims, element count, dtype, and unique indices. Check that the gate tests each one before
  shape arithmetic. Look for `x or default` where an explicit 0 is valid (for example `scale=0.0`).
  Check that the fallback path does not have the same defect. Test with a shape that reaches the fast kernel.
- Accepted fix: Add the check to the gate and to each sibling gate. Synthetic example:

  ```python
  # before: scale=0.0 becomes the default scale
  scale = scale or 1.0 / math.sqrt(d)
  # after
  scale = 1.0 / math.sqrt(d) if scale is None else scale
  ```
- Not a defect when: Every caller guarantees the assumption (for example unique routing indices) and a
  comment documents it. A dtype is gated in `can_handle`, so a skipped downcast is safe.
- Label: Important.

### Devices
- Rule: Honor the explicit target device, mixed-device lists, and copies between two Neuron devices.
- Why: A fast path that checks only the dtype can copy to the wrong device or fail.
- Detect: For a new `copy_` or cast fast path, check that a different device index still takes a working
  route. For a list op, check device equality across the whole list. In FX rewrites, handle a string
  device as well as a `torch.device`.
- Accepted fix: Gate the fast path on the same device index. Add a multi-device test.
- Not a defect when: A device query returns 0 on a host with no device, so compile-only hosts still work.
- Label: Important.

### Status, partial success, and error-path returns
- Rule: A failure on any sub-operation must reach the caller. A success return must mean success.
- Why: A later success overwrites an earlier failure, or a silent return skips the cleanup.
- Detect: Look for one status out-parameter that several sub-operations share. Look for a success return
  after the code records an exception. Check that error handling covers the failure that actually occurs
  (a silent return), not only an exception. Apply the same status check on the `try` and `catch` paths.
  Check that a narrowed enum branch cannot receive the dropped cases. Record timing in a `finally` block.
  In a long sweep, write each result when it completes.
- Accepted fix: Use one status slot for each sub-operation. Return an explicit result that the caller handles.
- Label: Important for a wrong result or a lost failure. Nit for a metric or a script.

### Flags, defaults, and conditions
- Rule: Each flag and default must select the intended branch in every configuration.
- Why: An inverted default or a flag read at the wrong time changes behavior silently.
- Detect: Check the polarity of each condition and default on a fallback flag. Read the flag through the
  typed getter with the package default, not a local default. Check each call site of a renamed and inverted
  flag. Check that a flag is read at call time, not at import time before the code that sets it runs.
  Check that a feature gate checks the installed state, not only the env var.
  Check that an output layout contract does not depend on an optional feature flag.
  Check that each CLI flag works at boundary values such as 0.
- Accepted fix: Use the typed getter. Gate on installed state. Hard-code a value that is constant at a call site.
- Not a defect when: A boolean literal is the default argument of a getter, not the compared value.
- Label: Important for a runtime branch. Nit for a script.

### Integer arithmetic and bounds
- Rule: Check overflow, division, and fixed limits on values that a caller or the hardware controls.
- Why: An overflow, a zero denominator, or a fixed loop bound gives a wrong size or skips valid entries.
- Detect: Look for a product of user values, a dimension divided by world size, a ratio metric, and a
  fixed loop bound next to a sentinel break. Check dependencies between configuration fields.
  Use integer types for timeouts. Make implicit `int` to `int64_t` conversions explicit.
- Accepted fix: Validate divisibility and non-zero divisors first. Iterate until the sentinel.
- Label: Important for a wrong size or a skipped entry. Nit for a type width cleanup.

### Matching, detection, and identity
- Rule: A matcher, a detector, or an ID must identify exactly the intended target.
- Why: A loose match grades the wrong row. A collision merges two results.
- Detect: Check name matching where one name is a token of another. Check that a fast exact-match path does
  not bypass new glob logic. Use `fnmatchcase`, not `fnmatch`. Check that normalized IDs cannot collide.
  Gate a failure on the op and the state that cause it, not on a module class. Check parameters, buffers,
  and attributes. Keep the execution-mode variant in reported test IDs.
- Accepted fix: Anchor the match. Refuse duplicate normalized IDs. Report when a match is not exact.
- Label: Important when a wrong match changes a result or a gate. Nit for a report label.

### Backward-compatibility break
- Rule: A change to a documented public surface keeps the old behavior, or gives a migration path.
- Why: A user who upgrades gets a different result, a new error, or a cache miss with no warning.
- Detect: List each changed user-visible behavior. Check these surfaces: documented `torch_neuronx` symbols,
  the `torch.neuron.*` device module, the `"neuron"` device, `torch.compile(backend="neuron")`, the variables in
  `docs/environment_variables.md`, on-disk compiled artifacts and cache keys, and documented `_C` bindings.
  Compare the old and new signatures, defaults, return values, and exceptions.
  Search the public docs, the examples, and the callers before you call a `_C` change a break. The `_C`
  extension ships in the same wheel as its Python callers, so an internal caller alone is not a public promise.
- Accepted fix: Add a new parameter after the old ones with a default. Keep the old name as a deprecated alias.
  Make old cache entries miss after a semantics change.
- Not a defect when: The surface is private and no public doc, example, or external caller uses it.
- Label: Important for a break without a migration path. Question for an intentional break that needs an owner decision.

## False-positive traps

- Find the reference first. Compare with CPU and the meta registration, not the current device behavior.
- Follow the full call chain before you report a changed error path. A refactor can keep the same behavior.
- An ATen schema fixes positional argument order. Upstream Python functions do not. Bind those by name.
- A shortcut below the autograd key does not bypass autograd.
- An upper layer can normalize the input (for example a non-zero gather dim) before the backend sees it.
- A size limit can come from a documented kernel or hardware constraint. Ask for the source, not a removal.
- A zero split size is valid in the upstream collective API. That rank must still participate.
- An invariant can hold by construction when there is one caller. Do not ask for a costly per-call check.
- A transient error that is memoized is a Question when a fallback makes it non-fatal.
- An optional import can fail loudly by design when a relocated module means an unsupported torch version.
- Concurrency, ownership, copy semantics, and cache keys go to the shared-state perspective.
