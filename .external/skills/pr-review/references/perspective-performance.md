# Performance Review Perspective

Find the cost that the change adds on a hot path, and find perf claims that the PR evidence does not support.
Compare the changed path against `main`: count transfers, host syncs, kernels, copies, compiles, and locks.
This perspective is path-triggered. Run it when the diff touches the dispatcher, concatenation, `python_ops`,
kernels, the dynamo backend, the allocator, collectives, metrics, benchmarks, or a perf claim in the description.

The review is read-only and has no Neuron hardware. Detect defects from the code, the generated graph that you
can infer, and the numbers in the PR. Do not ask the review subagent to run a benchmark.

## How to review

1. Read the PR description first. Write down each perf claim, each number, and each known regression.
2. Classify each changed function: per-op dispatch path, per-allocation path, compile-time path, or error path.
   A cost on a per-op or per-allocation path is the most important. A cost on a compile path matters only when
   it repeats on each call or serializes compiles.
3. For each per-op path, count against `main`: device-to-host (D2H) and host-to-device (H2D) transfers,
   `synchronize()` calls, `.cpu()` and `.item()` calls, kernels, on-device copies, hashes, and locks.
4. Search the diff for host-sync patterns: `synchronize()`, `.cpu()`, `.item()`, `.tolist()`, `item<`,
   and `cpu_fallback`. Check that each one is on an error path or a compile path, not in each call.
5. Search the diff for new `static_argnums`, Python `bool()` or `if` on a size, `torch._dynamo.disable`, and
   graph-break helpers. Each one can add a recompile or a graph break.
6. For a new lowering or decomposition, write the op sequence that it emits. Compare it with the old sequence.
   Count added elementwise ops, converts, scatters, and fp32 upcasts.
7. For a benchmark or a metric change, check what the number measures. Check scope, sample count, nesting,
   and test placement.
8. Compare the evidence with the claim. A speedup claim needs a baseline, the shapes, the dtype, and the common
   case, not only the target case.
9. Decide the label with the rules in "Labels for deferred work" below.

## Labels for deferred work

Approvers often accept a known perf cost and track it as a follow-up. Use these rules:

- Label `Nit` with a follow-up when the cost is real, the description or a reply states it, and the change is
  a correctness fix or a new feature that has no faster path yet.
- Label `Important` when the description claims a speedup that the evidence does not support.
- Label `Important` when the change adds a host sync, a doubled transfer, or a lock on a per-op or
  per-allocation path, and the description does not state it.
- Label `Important` when the change slows the common case and the description reports only the target case.
- Label `Question` when the fix needs an owner decision, for example a new fusion design or a new mechanism.
- Label `Pre-existing` when the cost is on `main` already and the diff does not make it worse.

## Defect classes

### Host sync or extra host transfer on a device path
- Rule: Keep host syncs and D2H/H2D transfers off the per-op path. Transfer only the bytes that the op needs.
- Why: Each host sync drains the stream and adds a round trip for every call. A doubled bounce doubles the
  copy time. A full-storage read for a small view moves far more bytes than the view.
- Detect: In `torch_neuronx/csrc/core/dispatch/NeuronDispatcher.cpp` and `torch_neuronx/python_ops/`, find new
  `synchronize()`, `.cpu()`, and `.item()` calls. Check bounds checks and validation that read index values.
  Check cross-device paths that reuse a same-device path that already bounces through the host. Check error
  paths that copy all op inputs to the host only to build a message. Check copy paths for non-contiguous
  views that read the whole base storage. Check after a merge of `main` for stale code that main removed.
- Accepted fix: Move the check into the op compute on device. Do one D2H, the host work, and one H2D.
  Capture static shapes as metadata at submit time and copy only the small tensor that the message needs.
  Transfer only the span of the view.
  ```
  # before: two bounces
  local = cast_on_source_device(x)   # D2H + host cast + H2D
  out = move_to_target(local)        # D2H + H2D
  # after: one bounce
  out = to_target(host_cast(x.cpu()))
  ```
- Not a defect when: The sync is on an error path that runs only after a failure. The transfer is on a
  compile-only path. The host bounce replaces a slower element-wise device copy, and the PR states this.
- Label: Important when the cost is on a per-op path and new. Nit with a follow-up when a reply states the
  cost and a device mechanism (prologue, epilogue, or fusion) does not exist yet for the path.

### Per-call host overhead on a cached dispatch path
- Rule: Do the work that depends only on the cache key once. Keep per-call work small on the hot path.
- Why: Per-op dispatch latency is in microseconds. A repeated eligibility check, file read, hash, pairwise
  loop, or rebuilt caller object adds latency to every op.
- Detect: In `torch_neuronx/python_ops/cpp_dispatch_helpers.py`, `torch_neuronx/csrc/core/dispatch/`,
  `torch_neuronx/csrc/core/OperationExecutionEngine.cpp`, and `torch_neuronx/csrc/core/concatenation/`, find:
  - an eligibility check (`can_handle` or similar) that runs on each call when dtype and rank are in the key.
  - static attribute validation (for example index dtype) that runs at dispatch instead of at lowering time.
  - `open(...).read()`, a full sha256, or `.cpu().contiguous()` in a cache key on the hit path.
  - nested loops over all inputs, for example pairwise overlap checks.
  - a scan of a whole shared queue under a lock when only some items changed.
  - a mode branch (for example compile-only) inside the critical execution path.
  - a graph rewrite that runs inside a tight loop.
- Accepted fix: Cache the check result by input signature. Move static validation to lowering time. Cache a
  file hash by path and mtime. Add a cheap pre-pass, for example group by storage pointer. Drain only the
  affected items. Express mode behavior as a kernel property. Hoist the rewrite out of the loop.
- Not a defect when: The code runs once per compile or once per unique signature. The check is data dependent
  and cannot be in the key.
- Label: Important when the cost is on each per-op call and the PR targets dispatch latency. Nit otherwise.

### Benchmark or timing metric that does not measure the claim
- Rule: Make each benchmark number measure one defined scope, per op, with enough context to explain a shift.
- Why: A wrong metric makes a migration or a fallback look like a perf change. Trended data then misleads.
- Detect: In benchmark code and in timing code in the dispatcher, check:
  - an accumulated metric sum read as a per-op time. Composite ops record several samples.
  - one metric name shared by many call sites.
  - nested timed scopes that are summed. The sum can exceed wall clock.
  - a timed scope that contains `cpu_fallback` work, so a fallback op counts as dispatched.
  - a value that can come from two sources with different scope, with no column that records the source.
  - no record of shape, dtype, or software versions next to a trended value.
  - a median picked by a noisy related metric. For host latency, min is the low-noise estimator.
  - a microsecond timing assertion in the default parallel test suite.
- Accepted fix: Divide by the sample count or collect per op. Merge nested intervals and guard against
  impossible values (dispatch time above end-to-end time). Move fallback calls out of the timed scope or
  cancel the scope. Add a source column and context columns. Report min and spread. Move timing tests out of
  the default parallel suite, or run them with one worker.
- Label: Important when the benchmark backs a claim in the PR or feeds a trended dashboard. Nit for context
  columns only.

### Perf claim or perf-sensitive change without evidence
- Rule: Back each speedup claim and each hot-path change with numbers that cover the common case.
- Why: An unmeasured "faster" path can add ops. A change that helps one shape can slow the common shape.
  Default-on telemetry on the allocation path can add cost to every allocation.
- Detect: Read the description for words such as faster, speedup, latency, and overhead. Check for a baseline,
  shapes, dtype, and the command. Check for:
  - a custom call or kernel added for speed that adds ops and removes none on most dtype paths.
  - a correctness fix that adds ops to a hot backward (for example every ReLU backward), measured only in eager.
  - a threshold constant from one op-level microbenchmark, with no model-level evidence.
  - a ragged-size speedup with no aligned-size numbers.
  - new default-on metrics or telemetry with no overhead data.
  - a dispatch-latency PR that reports a total and no breakdown.
  - a training hot-path change with no profile or trace that shows the expected execution pattern.
- Accepted fix: Add an A/B measurement on a typical compiled step. Limit the new path to the cases that gain.
  Remove the path when it has no gain. Make an unproven path opt-in. Report the common case.
- Not a defect when: The PR is a correctness fix, the cost is small, and the PR states it. Numbers in a reply
  count as evidence.
- Label: Important when the description claims a speedup without numbers, or the numbers omit a regression.
  Nit with a follow-up when the PR states the regression and accepts it.

### Redundant copy, buffer, kernel, or subgraph
- Rule: Emit each copy, buffer, kernel, and subgraph only once, and only when the op needs it.
- Why: Each extra copy costs memory bandwidth and HBM. Each extra kernel adds launch cost.
- Detect: Check for:
  - an intermediate buffer that the code fills and then copies into the outputs.
  - a self-copy or a final DMA at the end of a kernel in
    `torch_neuronx/python_ops/torch_mlir/ops/dynamic_kernels/` with no dependency reason.
  - a `.contiguous()` call on an input that is already contiguous.
  - an allocation and copy into a transport buffer when the input already has the target shape.
  - an in-place kernel that also returns a fresh output buffer.
  - a two-step cast through an intermediate dtype where one direct kernel is correct, for example a widening.
  - a lowering that traces the same op twice when one call gives all outputs.
  - a memo map that is local to each recursive call, so shared nested bodies get one copy per parent.
- Accepted fix: Write results directly into the destination tensors. Remove the self-copy. Skip the copy when
  the shape already matches. Route only the narrowing pairs through the intermediate dtype. Pass the memo map
  through the recursion.
- Not a defect when: The copy breaks an alias that the op contract needs. The metadata is local and small,
  not transmitted payload.
- Label: Important when the duplicate grows with the model (lost deduplication, full HBM buffer). Nit for a
  single small copy.

### Lock, syscall, or heap allocation on the allocation path
- Rule: Keep mutexes, event queries, and new heap objects off per-allocation and per-block paths.
- Why: Every tensor allocation runs this path. Lock contention and syscalls scale with the allocation rate.
- Detect: In `torch_neuronx/csrc/core/allocator/`, `torch_neuronx/csrc/core/metrics/NeuronMetrics.cpp`, and
  `torch_neuronx/csrc/core/KernelExecution.h`, find new `std::mutex` locks around stat updates, a resolver
  mutex taken per block in a loop, repeated `query()` calls per allocation, and a new handle object per
  allocation when a core handle type changes. Also check that cross-pool block selection picks the best fit.
- Accepted fix: Use the existing atomic compare-and-swap. Lock only on the rare path, for example a new peak.
  Precompute lookups before the loop. Keep the internal event record in the allocator instead of a public
  handle. Return the block handle directly when no view offset is needed.
- Label: Important for a new lock or heap allocation on each allocation. Nit for a best-fit or polling
  improvement.

### Recompilation, graph break, or serialized compile
- Rule: Keep data-dependent values as runtime operands. Keep compiles async. Measure each new graph break.
- Why: A static argument that varies per call compiles one graph for each value. A graph break can make
  compiled mode slower than eager. A blocking fetch after an async submit serializes compiles.
- Detect: Check new `static_argnums` on an index, an offset, or a count that callers vary. Check Python bools
  made from sizes that can be SymInts, for example `any(padding)`. Check `torch._dynamo.disable` and
  graph-break ops in `torch_neuronx/neuron_dynamo_backend/graph_break_ops.py`. In
  `torch_neuronx/neuron_dynamo_backend/compile.py`, check for a blocking call right after an async submit.
- Accepted fix: Keep the value as a runtime operand, for example a compare mask. Make the op unconditional.
  Defer the blocking fetch to first use. Track the graph break with a measured compile-versus-eager number.
- Not a defect when: The static value has few distinct values in practice. A flattened shape that avoids
  recompiles is much slower at run time; the measured kernel time decides.
- Label: Important for a recompile per data value on a common path, or a serialized compile. Nit with a
  follow-up for a stated graph break in a new distributed op.

### Lowering or kernel that does more work than needed
- Rule: Choose the cheapest correct op sequence and the work split that uses all cores.
- Why: A scatter with i64 indices, an fp32 upcast, or replicated work across logical cores wastes compute.
- Detect: For a new lowering in `torch_neuronx/python_ops/torch_mlir/ops/` or a decomposition in
  `torch_neuronx/neuron_dynamo_backend/decompositions.py`, write the emitted op sequence. Check for scatter
  where pad is enough, a dequantized matmul in fp32 when the input dtype is exact, a kernel where each core
  processes the full input, and a missing hardware DMA mode on an indirect-offset DMA.
- Accepted fix: Rewrite with the simpler op. Do the matmul in the input dtype. Add a TODO for a known hardware
  lowering or a fusion.
- Not a defect when: The cheaper rewrite fails or gives wrong results with the current compiler. The slower
  path matches the reference precision on CPU, and the PR reports the cost. A slow math backend runs only
  for symbolic shapes during export.
- Label: Nit with a TODO or a follow-up. Important when the PR claims the lowering is a perf improvement.

### Unbounded host memory or queue growth
- Rule: Bound the total host objects and queued ops that one logical operation creates.
- Why: Many Python views or many queued spans can exhaust host memory or the runtime queue.
- Detect: Check nested loops that materialize views before a batched call. A per-call cap does not bound the
  total. Check copy paths that submit one op per span. Check a branch that triggers for any dispatch mode,
  because activation checkpointing modes then lose the memory benefit of a fused kernel.
- Accepted fix: Add a tuned total cap with a fallback to the composite path, and a test that forces the
  fallback. Add a maximum span count with a host fallback. Exclude checkpointing modes from the branch.
- Not a defect when: The data is already in memory, and the change only stages it earlier.
- Label: Important when a realistic input can cause a host OOM or a large memory regression.

### CI cost and perf baselines
- Rule: Keep CI suites within their time budget, and keep perf baselines honest.
- Why: A suite with no persistent compile cache recompiles every run. A cache that the consumer can never hit
  always runs cold. A lowered baseline can hide a regression.
- Detect: Check new suites in `tests/pytorch_tests_native/upstream_pytorch_test_distribution_config.json` for
  shard count against setup cost. Check that a read-only cache key matches what the producer writes. Check
  changes to thresholds in `tests/blocks/block_perf/group_configs/`.
- Accepted fix: Enable persistent caching. Reduce the shard count so each shard runs longer than setup.
- Not a defect when: The old baseline was not achievable, and the new baseline has tight tolerances from
  recent runs. The worker count was measured and the run is setup bound.
- Label: Nit for shard sizing. Question for a lowered baseline that the PR explains.

## False-positive traps

- Check the reply thread and the description before you flag a cost. A stated and accepted cost is a Nit.
- A compile-time cost is not a per-op cost. Confirm how often the code runs.
- A meta tensor is not always possible for compile-only inputs. The submit path can need device tensors.
- A suggested shape change to avoid recompiles can be much slower at run time. Do not assert a gain.
- A precision fix that slows an op can be intentional when it matches the reference behavior.
- A slow fallback can be limited to export with symbolic shapes. Concrete tensors still use the kernel.
- Metadata that the kernel contract needs is not redundant, even when you can derive it.
- A lowered perf baseline is not a hidden regression when the PR explains the old value.

## Checklist

- Avoid unnecessary CPU-to-device and device-to-CPU transfers.
- Keep per-call values, addresses, and timestamps out of a compilation cache key.
- Avoid Python loops over tensor elements.
- Materialize a contiguous tensor only when the operation requires it.
- Back each performance claim with a reproducible public command and a baseline.
- Add a stable regression check for a fixed performance defect when possible.
