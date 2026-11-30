# Design and Intent Review Perspective

Ask one question: does the change solve the stated problem in the right place, with one owner for each behavior?
Compare the diff against the linked issue, the PR description, the existing helpers, and the upstream PyTorch mechanisms.
This perspective runs on every pull request.
Most findings here are owner decisions, so the default label is `Question`: the finding goes to the human reviewer without a severity.

## How to review

1. Read the linked issue and the PR description first. Write down the stated intent in one sentence.
2. List each changed file. For each file, state how it serves the intent. Mark the files that you cannot connect.
3. For each new function, class, script, config file, flag, or environment variable, search for an existing one with the same job.
   Use `git grep` on the key nouns of the new code, for example "runner", "cache key", "retry", "registry", "emit".
4. For each new copy of logic, find the sibling copies. Compare their conditions, edge cases, and cast rules line by line.
5. For each fix, find the place where the bad state starts. Compare that place with the place that the diff changes.
6. Find each new branch keyed on one op, test, error code, or subgraph kind. Ask what happens to the next case.
7. For each global or shared change, list the other callers, backends, and modes that see it.
   Search the callers of a changed shared helper with `git grep`.
8. Read the PR replies and the description before you report. The author often states the reason there.
   If the reason is valid and stated, do not report the item.
9. Decide the label. A design issue that already gives a wrong result, a hang, or a crash belongs to Correctness.
   Report it there as `Important`, and name the design cause in the finding.

## Defect classes

### Two copies of one behavior that can diverge

- Rule: Keep one implementation for one behavior. Sibling paths must call one shared helper.
- Why: Copies drift. Two copies with different conditions give different results for the same input.
  A later fix or a workaround removal then lands in one copy only.
- Detect: Look for a new block that nearly repeats a block in the same file or a sibling op.
  Compare the guards, for example a rank check written as `ndim <= 2` in one copy and `dim() <= 4` in the other.
  Look for two host-bounce or copy paths with different cast rules.
  Look for a failure-handling block next to a near-copy, for example in `torch_neuronx/csrc/core/OperationExecutionEngine.cpp`.
  Look for a cache key format string that a call site builds inline instead of with the owner function.
  Look for one membership set that both C++ and Python track.
- Accepted fix: Extract one helper and route every sibling through it. Remove the old copy and any stale fallback.
  ```python
  # Before: two ops align scalar operands, each in its own way.
  # After: both ops call one helper.
  def lift_scalar_operands(a, b): ...
  ```
- Not a defect when: The two functions have different signatures by an established pattern, for example collective variants.
- Label: `Important` under Correctness when the copies already disagree on a real input. Show the input.
  `Nit` when the copies agree today and a helper only reduces the risk.

### A parallel mechanism instead of the existing one

- Rule: Extend the existing runner, config, registry, pipeline, or type before you add a new one.
- Why: A second mechanism splits the maintenance work. Improvements such as retry, summaries, and caching land in one copy only.
  The other copy falls behind.
- Detect: Check new test runners and matrix emitters against `tests/pytorch_tests_native/runner/run_upstream_tests.py` and `tests/pytorch_tests_native/runner/emit_upstream_matrix.py`.
  Check a new test-distribution config file against `tests/pytorch_tests_native/internal_test_distribution_config.json`. A new node in the existing config is usually enough.
  Check a new test registry format against `tests/pytorch_tests_native/neuron_test_registry.py`.
  Check a new dispatch path against `DispatchWithCasting` and `ShouldUseComplexDecomposition` in `torch_neuronx/csrc/core/dispatch/`.
  Check a new wait or timeout binding against the existing `synchronize` path.
  Check a new artifact, options, or stats type against the existing types in the same module.
  Check a new script in `tools/` against the existing scripts that could take one more option.
- Accepted fix: Delete the new mechanism. Route the work through the existing one, with a small extension if needed.
  Add a field to an existing match rule instead of a near-superset field.
- Not a defect when: The description shows data for the new path, for example speed numbers.
  Not a defect when the kernel output does not match the ATen schema, so a dedicated handler must post-process it.
  Not a defect when the existing type belongs to a different layer and is the wrong public data model.
  Not a defect when the suite does not fit the shared runner model, for example C++ or accuracy suites.
- Label: `Question`. Use `Important` only when the duplicate already misses a fix that the original has.

### Re-implementing an upstream PyTorch mechanism

- Rule: Reuse the upstream mechanism. Fix an upstream test or filter upstream, not with a local override.
- Why: A local copy of upstream logic is a maintenance cost. It drifts when PyTorch changes.
- Detect: Look for custom graph hashing in a compile cache. Dynamo and AOTAutograd already compute `compiled_fx_graph_hash`.
  Look for a Python shim that repeats upstream dispatch logic for collectives.
  Look for CUDA-named test flags that the harness reuses for Neuron, instead of a PrivateUse1 equivalent.
  Look for environment hacks in `tests/pytorch_tests_native/conftest.py` that override upstream device filters.
- Accepted fix: Call the upstream helper. Move the test fix to an upstream PR and remove the local override.
- Not a defect when: The upstream path needs a feature that the backend does not have yet. Ask for a tracking note.
- Label: `Question`. Deferred fixes are common here.

### A hand-maintained list or a special case instead of a general rule

- Rule: Derive lists from one source of truth. Key general behavior on the class of cases, not on one name.
- Why: A hand-kept list fails silently for the next entry. A pass, a test, or an error code that someone adds later gets no coverage.
- Detect: Look for a list of passes for a secondary path. The FX passes in `torch_neuronx/neuron_dynamo_backend/fx/passes/` declare `runs_on_region_bodies`; a new list must use that attribute.
  Look for a list of specific test names in a pytest hook. Prefer a general hook for all tests.
  Look for behavior keyed on one hard-coded compiler error code.
  Look for a filter that matches an error message substring instead of the real condition.
  Look for a parameter that repeats data the frontend or the framework already provides.
  Look for a decorator or an instrumentation call that each op adds. Put it once in the common caller or the registration wrapper.
  Look for committed data tables. Ask if a generator from an upstream source, such as `native_functions.yaml`, can produce them.
  Look for a CI dimension, such as a platform, that code hard-codes or expands in secret.
- Accepted fix: Add a per-item attribute and build the list from it. Replace the name list with a general hook.
  Generalize the error-code check to the failure class. Read the flag from the source of truth.
  ```python
  # Before: BODY_PASSES = [PassA, PassB]   (a new pass is skipped)
  # After:  class PassA(NeuronFXPass): runs_on_region_bodies = True
  ```
- Not a defect when: The static values act as a fallback when the automatic source does not run.
- Label: `Question`. Use `Important` when the list already skips an entry that needs it.

### Logic in the wrong layer

- Rule: Put each behavior in the layer that owns the state and the context to do it right.
- Why: Logic in the wrong layer misses cases, duplicates across callers, or leaks low-level types upward.
- Detect: Check for op-specific logic in a generic class, for example op code in `torch_neuronx/csrc/core/dispatch/NeuronDispatcher.cpp` or concatenation logic in `torch_neuronx/csrc/core/streams/StreamImpl.cpp`.
  Check for error recovery, such as an OOM retry, in an allocator in `torch_neuronx/csrc/core/allocator/`. The central error path in the runtime worker owns recovery.
  Check for a CPU fallback after a runtime device fault. A dedicated error path must report the error.
  Check for runtime types built in a kernel class. Keep `c10::ScalarType` in the class and map to runtime types in `torch_neuronx/csrc/core/runtime/NRTHandler.cpp`.
  Check for a contiguity or dtype rejection in the dispatcher instead of in `torch_neuronx/csrc/core/lazy_materialization/TransformationRegistry.cpp`.
  Check for a timeout in a binding instead of in the compilation service.
  Check for feature init in `torch_neuronx/__init__.py` that belongs in its own module.
  Check for a fix that runs on a dispatch path that the affected ops never reach.
- Accepted fix: Move the code to the owner layer. Remove it from the other layer. Extract a module when the feature is self-contained.
- Not a defect when: The shared layer lacks the context. For example, a general resize cannot know if a tensor is an `out=` argument.
  Not a defect when an op needs data-dependent host values, so it cannot be a traced decomposition.
  Not a defect when the proposed extra layer adds more complexity than it removes.
- Label: `Question`. Use `Important` under Correctness when the wrong layer already causes a wrong result or a lost error.

### An API surface that is not cohesive

- Rule: Keep each API small and self-contained. Extend an existing API before you add a new entry point.
- Why: Many entry points force callers to choose. A bloated base interface is hard to change. A return type changed for one caller affects all callers.
- Detect: Look for two submit functions where one function can route internally.
  Look for a new binding in `torch_neuronx/csrc/core/NeuronBindings.cpp` that repeats an existing binding with one more capability.
  Look for new methods on a light base class such as `torch_neuronx/csrc/core/KernelExecution.h`.
  Look for a flag that overlaps an existing predicate. Prefer a parallel predicate, for example `RequiresExecution` next to `RequiresCompilation`.
  Look for a runtime primitive that gains batch semantics. Prefer a sequence of single primitives.
  Look for a side effect inside a bind step. Prefer a separate primitive kernel.
  Look for a signature that makes a function scan a shared queue to find its inputs.
  Look for a new user API outside the namespace and naming style of its siblings.
  Look for a tensor argument where the function needs only the shape.
- Accepted fix: Collapse to one entry point. Extend the existing API. Use an optional out-parameter instead of a new return type.
- Not a defect when: Each new field or parameter has a concrete consumer, for example a key needed at execute time.
- Label: `Question`. Use `Important` for a public API that later changes would break.

### A fix for the symptom, not the root cause

- Rule: Find where the bad state starts. Fix it there, or explain why the fix must stay downstream.
- Why: A symptom fix hides the defect. The next path that reaches the same bad state fails again.
- Detect: Look for a try/except loop over a superset, such as `range(device_count())`, instead of the exact valid set.
  Look for a late override that resolves two conflicting states of one object.
  Look for a lazy-init guard in a hot accessor, or an extra init call that makes a path work.
  Look for a dedupe step that hides a duplicate producer.
  Look for a whole-buffer rejection that works around a coarse key, such as a key by base address only.
  Look for one more mode exception in a branch that depends on the active modes.
  Look for a numeric fix that is really a compiler workaround with no tracking note.
- Accepted fix: Compute the exact set. Fix the init order at the source. Remove the mode-dependent branch and dispatch normally.
  Mark a compiler workaround and name the condition for its removal.
- Not a defect when: The root cause is outside the control of the library, for example the Linux default `fork` start method. A fail-fast guard is then the correct fix.
  Not a defect when a stated follow-up PR owns the root fix. This PR must be a strict improvement, such as an error instead of a hang.
  Not a defect when a heuristic is behind a flag with a plan to relax it.
- Label: `Question`. Use `Important` under Correctness when the symptom fix leaves a reachable failure. Show the path.

### A change outside the stated scope

- Rule: Each change must serve the stated intent. Ask for a split when unrelated work makes the review harder.
- Why: Unrelated edits hide behavior changes. A refactor with an incidental signature change is hard to verify.
- Detect: Use the file list from step 2 of "How to review". Look for changed CI runner labels, shared reusable workflows, or C++ test flags.
  Look for a new default or flag in a launcher or script that the feature does not need.
  Look for a migration PR that also moves unrelated ops.
  Look for a refactor that changes a call signature or a scheduling hint.
  Look for extensions to deprecated test wrappers.
- Accepted fix: Revert the unrelated change. Move it to its own PR. Keep the package defaults unless there is a stated reason.
- Not a defect when: The description or a reply connects the file to the goal. An example is per-mode result rows for new CI coverage.
  Not a defect when only one sibling config owns the feature, so only that config changes.
  Not a defect when a "removed" path is dead code or a redundant forwarding wrapper.
  Not a defect when a rename is simpler than a refactor of the code that uses it.
- Label: `Nit` for a small separable change. `Question` for a large one. Use `Important` only for a hidden behavior change.

### Unneeded complexity: a mode, knob, gate, or hop

- Rule: Keep the solution no more complex than the requirement.
- Why: Each mode, knob, and branch needs tests and maintenance. Custom parsing and defensive casts add failure points.
- Detect: Look for a mode or a knob that no requirement needs, for example a layout mode for a random generator.
  Look for custom unit-suffix parsing of a size variable. Plain bytes match the runtime APIs.
  Look for a recheck of a cache after the code already has a valid result. Use one insert-if-absent pattern.
  Look for a `dynamic_cast` on a hot path. Restrict the call site to the known type.
  Look for a walk back to a root object to recompute offsets when the direct child operation works.
  Look for a new skip predicate where a branch in the existing structure can handle the edge case.
  Look for an extra fallback branch where the sibling uses an ordered priority list.
  Look for a gate condition, such as a core-count check, copied from a kernel docstring.
- Accepted fix: Remove the mode or the knob. Take plain values. Insert the result directly. Add the branch in the existing structure.
- Not a defect when: The extra hop carries a real invariant, for example a stable snapshot under concurrent re-recording.
  Not a defect when the simpler check needs data that the tool does not record.
  Not a defect when cached state is needed because the environment is restored before an async worker runs.
- Label: `Nit` when the simplification has no behavior change. `Question` otherwise.

### A global side effect on other callers

- Rule: Limit a change to the callers, graphs, and modes that the feature targets. Do not change state that the package does not own.
- Why: A global change alters behavior for models, backends, or modes that do not use the feature.
- Detect: Look for a graph scan or rewrite that walks all higher-order-op subgraphs when it targets one kind.
  `gm.modules()` also returns `cond` branches, checkpoint bodies, and flex-attention graphs.
  Look for in-place mutation of shared subgraph bodies.
  Look for `os.environ.pop` or a write to a variable that another component owns.
  Look for silent rerouting of work to another stream with injected events.
  Look for a rename or a path change in a shared helper. Check every caller, for example both eager and compile.
  Look for a configuration value that an environment variable hides. Prefer an explicit argument.
  Look for one default with two owners, for example a default in both Python and C++.
- Accepted fix: Collect only the target subgraphs. Validate a foreign variable and raise an error that names the fix.
  Fail clearly and name the supported options instead of a silent reroute. Keep one owner for each default.
- Not a defect when: Native helpers read the environment, so the API applies options as temporary overrides and restores them.
- Label: `Important` under Correctness when another caller already changes behavior. `Question` otherwise.

### A contract that callers must enforce

- Rule: Make a function self-contained. Do not rely on comments that tell callers what to do.
- Why: One caller forgets the rule. The result is a corrupt state, a race, or a use-after-free.
- Detect: Look for comments such as "callers must discard", "caller must hold the lock", or "call in this order".
  Look for public members that only tests or a friend class need.
  Look for a default argument, such as a default stream, that lets callers skip a required decision.
- Accepted fix: Move the clone and rollback into the mutating function. Take the lock inside the helper.
  Put a required cleanup sequence in one function. Make internal state private with friend access.
- Label: `Question`. Use `Important` when a caller in the diff already breaks the contract.

### A removal or deprecation that changes semantics

- Rule: A deprecation removes the old path. A collapse of an API option keeps each distinction that still drives behavior.
- Why: A rename that keeps the old path is not a deprecation. A lost distinction changes behavior, for example cacheability.
- Detect: Check a "deprecate" PR for the old code. Check that a removed enum value had no behavior of its own.
  In `torch_neuronx/python_ops/torch_mlir/operation_registry.py`, the `Preprocessing` values decide cacheability.
  Check that each enum value has one meaning. Prefer a table that forces each new value to declare its behavior.
- Accepted fix: Remove the old path. Restore the distinction as one knob.
- Not a defect when: The API is internal only and the change was announced. Then a transition is not needed.
  Not a defect when the removed path is dead code. Not a defect when no op needs a separate value today.
- Label: `Important` under Correctness for a public API break. `Question` otherwise.

### A divergence from the PyTorch reference contract

- Rule: Match the behavior of the reference backend, such as CUDA streams, devices, and redispatch.
- Why: User code written for the reference backend expects the same contract.
- Detect: Check claims about stream semantics against `record_stream` and `wait_stream`.
  Check for implicit cross-stream waits that the reference leaves to the user.
  Check redispatch code against the upstream pattern that uses the incoming key set.
- Accepted fix: Match the reference contract. Document a gap that stays.
- Not a defect when: The code is a port with a planned alignment. Not a defect when the handler does not get the key set.
  Not a defect when callers that need other streams must use explicit streams by design.
- Label: `Question`. Most comments in this class were intentional.

## False-positive traps

- Read the description and the replies first. Most rejected design comments asked a question that the description already answered.
- A "why do we need this" finding with no evidence is not a finding. State the concrete cost or the concrete failure.
- Do not ask for reuse of a mechanism that does not fit. Check the inputs, outputs, and layer of the proposed mechanism first.
- Do not report a dedicated path that has performance data in the description.
- Do not report a test-setup suspicion as a defect before you check it. Many skips are real product gaps or are tied to a world size.
- Do not report a skip as "can run on Neuron" when the test body hard-codes another backend.
- Do not ask for a split when the "unrelated" file serves the goal. Ask how it relates only when you cannot connect it.
- Do not report a deferred root fix as missing when a linked follow-up PR owns it.
- Do not report a pinned dependency version that the team validated.
- Do not report a CLI tool choice that has a stated reason, such as speed.
- Do not ask for a deprecation transition for an internal-only API.
- Do not report a removed path as a regression before you confirm it had callers.
- A design suggestion is not a defect. Label it `Question` unless it causes wrong behavior now.
