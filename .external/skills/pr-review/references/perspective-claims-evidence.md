# Claims and Evidence Review Perspective

Question: are the claims about the change true for this revision?
Treat each test, each sentence of the title and description, each comment, and each doc line as a claim.
Compare each claim with the final diff, the current code, and the test plan in the description.
This perspective runs always.

## How to review

1. Read the title, the description, and the test plan first. List each claim: what is fixed, what is tested, where it ran, and what numbers it states.
2. Read `docs/AI-testing.md`. It defines how tests run in CI, the markers, and the registry rules.
3. For each bug fix, find the test that guards it. Ask: does this assertion fail on `main`? Trace the old code path to answer.
4. For each new branch in the diff (a dtype route, a threshold, a flag value, an error path, a fallback), find the test that enters it.
5. For each new test, check how it runs in CI. Search for `importorskip`, `skipif`, version gates, markers, and env vars that the test needs.
6. Search the test for `track_neuron_ops`, `assert_op_runs_on_neuron`, and `get_fallback_ops`. These helpers are in `tests/utils/neuron_test_utils.py` and `torch_neuronx/__init__.py`.
7. For each new or changed entry under `tests/pytorch_tests_native/skip_registry/`, read the reason and the description. Look for evidence of the cause.
8. Grep the diff for changed behavior words (default, mode, flag, lazy, async, padding). Then grep comments, docstrings, and docs that still describe the old behavior.
9. Grep each added line of shipped text for internal names, ticket IDs, PR numbers, and private repository references.
10. For each command, link, path, or example in a changed doc, confirm that it exists or runs. Use `ls` and read-only commands only.
11. Check the description against `.github/PULL_REQUEST_TEMPLATE.md`. Confirm a `Fixes #<issue>` line for an actionable issue. Report each empty or inaccurate required section as a Nit, unless the section states a wrong behavior.

## Defect classes

### New branch or variant without a test
- Rule: Each new branch, variant, and recovery path has a test that enters it.
- Why: An untested branch ships a wrong result that no CI job can catch.
- Detect: List each new `if`, dispatch threshold, dtype route, flag value, error path, and fallback. Look for each in the tests. Check `.out`, in-place, scalar, broadcast, empty, non-contiguous, backward, and mixed-dtype variants. Check a non-last axis, a shape that crosses a tile boundary, and a combination of two interacting options. Check the compile path when the change claims `torch.compile` support. For a stateful transform or a cache key change, check more than one step and a full serialize and restore round trip. For a new C++ utility, a new parser, or a new tool, check for unit tests at that layer.
- Accepted fix: Add a parametrized case for each missing variant. Add a C++ test registered in `tests/csrc/BUILD.bazel` for new C++ logic. Add a negative test for each fallback path and a positive test next to a new validation error.
- Not a defect when: An existing test, named in the description or the code, already enters the branch.
- Label: Important when the branch can change a result, raise, or hang. Nit for a formatting-only branch.

### Test passes without the fix
- Rule: A regression test fails on `main` and passes with the fix.
- Why: A vacuous test reports a fix that does not exist, and it guards nothing later.
- Detect: Trace what the assertion reads on the old path. Look for these patterns:
  - The test checks a tracker or counter that the old path never writes.
  - The test asserts only the absence of unwanted ops, so a blind mechanism also passes.
  - The test compares a value with itself, or it reapplies the whole patch set.
  - The test asserts device execution for an input, such as an empty tensor, that never reaches the op.
  - The test checks equal values when the claim is about aliasing or a copy.
  - The test runs in a mode where the claimed ordering is already guaranteed.
  - The test uses `pytest.mark.xfail(raises=...)` to pin an error message. The marker has no `match` parameter.
  - An assertion references a symbol that the change removed.
- Accepted fix: Assert a deterministic signal that differs between the old and the new path, such as compilation cache growth. Add a control case that still takes the old path. Assert that the expected ops are seen, not only that unwanted ops are absent. Use `pytest.raises(..., match=...)` to pin an error. Assert distinct data pointers for an out-of-place result.
  ```python
  # Before: passes on main, because the old path never records fallbacks.
  assert "aten::foo" not in torch_neuronx.get_fallback_ops()
  # After: a signal that the old path cannot produce.
  assert cache_size_after == cache_size_before + 1
  ```
- Not a defect when: The author shows that the test fails after a revert of the fix, or an IR dump shows that the new pattern runs.
- Label: Important.

### Test does not run the production path
- Rule: The test enters the code path that users run, in the configuration that users run.
- Why: The test can pass on a path that the change did not touch, so the claim of coverage is false.
- Detect: Look for these patterns:
  - An unimplemented op falls back to CPU, so the test compares CPU with CPU. Look for a missing `assert_op_runs_on_neuron`.
  - A test injects internal state or uses a test-only hook instead of the public API.
  - An opt-in feature is not enabled inside the test.
  - A `.cpu()` call synchronizes, so a sync path and an async path look the same.
  - Only one side of a kernel-selection threshold is tested.
  - The test casts the whole model to one dtype when the bug needs mixed dtypes.
  - Inputs are changed to degenerate values to force a stable result.
  - The test depends on a default-on flag but does not pin the flag or test both modes.
- Accepted fix: Wrap the test in `track_neuron_ops()` and assert that each target op runs on Neuron. When a test forces a CPU fallback, assert that the op is in `get_fallback_ops()`. Force each kernel path by shape and assert the dispatched kernel. Run end to end through `torch.compile(backend="neuron")` on device. Reproduce the original bug configuration on each path that the fix touches.
- Not a defect when: The failure is an execution error. `TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION` defaults to `True` in `docs/environment_variables.md`, so an execution error does not fall back to CPU.
- Label: Important.

### Upstream, end-to-end, or model-level evidence is missing
- Rule: A default change, a hot-path change, a dispatch change, or a new lowering has suite-level evidence from this revision.
- Why: Unit tests miss regressions in the upstream PyTorch suites and in real workloads. A default change can turn passing tests into failures.
- Detect: Read the test plan. For a new op lowering or decomposition, look for the upstream test results of the op and its backward. Look for registry entries that the change makes stale. For a default change, look for a full sweep of the affected suites. For a dispatch change, look for evidence that the compile path did not change and that the disable flag restores the old behavior. For a CI-gating fix, look for a run on the commit that showed the original failure. For a concurrency change in a core path, look for a full model run.
- Accepted fix: Run the relevant upstream test file or node with `tests/pytorch_tests_native/runner/run_upstream_tests.py`. State the command and the result. Compare against a baseline from the same `main` commit. Enable now-passing upstream tests and remove their skip entries. Add the end-to-end reproducer to the PR as a device test.
- Not a defect when: The change does not touch a shared path, and its unit tests cover every branch.
- Label: Important for a default change or a hot-path change with no evidence. Question when the owner must decide the scope of the run.

### Internal names in shipped text
- Rule: Shipped code, comments, docs, file names, flag names, and registry reasons contain no internal names.
- Why: The repository is public. Internal names leak private information and mean nothing to external readers.
- Detect: Grep added lines for internal tool names, system codenames, ticket IDs, ticket links, personal aliases, team names, and private repository names. Check README text, CLI flag names, file names, skip reasons, and provenance comments. Check skill and agent docs too.
- Accepted fix: Replace the name with a neutral description of the behavior or the consumer. Use public handles in ownership files. Remove the provenance line.
- Label: Important for a ticket link, a private repository name, or a personal alias. Nit for planning jargon.

### Title or description does not match the diff
- Rule: The title and the description describe the mechanism that runs in the final revision.
- Why: A squash merge makes the title the commit subject. A false description misleads reviewers and later readers of the history.
- Detect: Compare each sentence with the diff. Look for these defects:
  - The text describes an earlier design.
  - The text claims a speedup for a path that the change does not touch.
  - Counts disagree with the diff, or the text says "all" for a filtered set.
  - A bundled bug fix or a changed default is not stated.
  - A change that enforces reference semantics is framed as a workaround.
  - The text cites code that is only on an unmerged branch.
  - The text claims a root cause without a log.
  - A cherry-pick differs from its source commit.
  - The scope changed, but the title and the test sections did not.
- Accepted fix: Rewrite the title and the description for the final mechanism. State each changed default with its reason and impact. Remove claims that a reader cannot verify. Fill every section of the template.
- Not a defect when: The behavior change is small and the code makes it clear. Use a Nit at most.
- Label: Important for a false claim about behavior, tests, or root cause. Nit for wording or length.

### Skip or xfail entry without a true cause
- Rule: Each new skip or xfail entry states the true root cause briefly, and the evidence supports it.
- Scope: This class checks that the stated cause is true. The code quality perspective checks the registry form and placement.
- Why: A wrong reason hides a backend defect and blocks the removal of the entry when the defect is fixed.
- Detect: For each new entry under `tests/pytorch_tests_native/skip_registry/`, check these items:
  - The reason describes Neuron behavior, not copied GPU text or only the error text.
  - A skip reason states why it is not an xfail, for example a hang.
  - The description says whether the test passed before.
  - A claimed version skew is not a backend registration side effect.
  - Every test in a group has the same cause.
  - New xfails for an upgrade really fail on the current compiler and runtime.
  - A fix PR that adds more xfails than it removes justifies each one.
  - A glob or pattern matches the intended tests.
- Accepted fix: Rewrite the reason with the root cause. Remove entries that already pass or that another group covers. Explain each new block of entries in the registry and in the description.
- Not a defect when: The author shows the cause. Valid causes include a new upstream test that waits for a PyTorch version, a harness change, a known precision limit, or an extra profiler event on Neuron.
- Label: Important when the reason is false or the test passes. Question when only the evidence is missing. Nit for wording.

### Device numerics change without an on-device test
- Rule: A change to device numerics, a custom call, a lowering, or a compiler path has a test that runs on Neuron and compares with CPU.
- Why: IR-shape tests and lit tests check structure only. They miss numeric errors and compile failures.
- Detect: For a new custom call, a lowering, or a NKI kernel, look for a Python test that runs on device and compares against CPU. For C++-only tests, look for a Python test that asserts no CPU fallback. For a removed guard or a hardware-specific config, look for a device run on each affected hardware generation.
- Accepted fix: Add a device test across dtypes and edge values with `torch.testing.assert_close` against a CPU or float64 reference. Assert that the op runs on Neuron. Gate tests that need one hardware generation on that platform.
- Label: Important.

### Test does not run in CI
- Rule: Each new test runs in a CI job under the pinned dependency versions.
- Why: A test that always skips in CI gives no protection, but it looks like coverage.
- Detect: Check for `importorskip` on an optional package that CI does not install. Check for a version gate above the pinned version. Check for a mode that the CI runner never sets, a test that needs an env var that only one script sets, and a CI target that was not run. Read `tests/pytorch_tests_native/internal_test_distribution_config.json` for the node that runs the file. Check that a workflow output rename updates the CI infrastructure tests.
- Accepted fix: Add a small stub for the optional dependency, and keep `importorskip` only for tests that need the real package. Set the needed mode inside the test module with the marker from `docs/AI-testing.md`. Run the exact CI target before merge. If every test skips, record the manual run and track a follow-up.
- Label: Important.

### Comment or docstring does not match the code
- Rule: Each comment and docstring states the current behavior with the exact condition.
- Why: Stale text from an earlier revision misleads the next developer, who then trusts it over the code.
- Detect: For each changed mechanism, grep nearby comments, docstrings, test docstrings, and marker descriptions for the old behavior. Check terms (a wider type is a widening, not a downcast). Check claims such as "all entry points", "cached", "optional", "frees memory", and "no MLIR on this path". Check each place that repeats a term, such as reason strings. When a change uses a path that a comment says triggers a compiler bug, confirm that the bug is fixed.
- Accepted fix: Rewrite the text for the new behavior and its condition. Update a comment that is still true for some cases instead of deleting it. State the mode limits of a flag. State the user-visible cost of a parity choice. Describe the expected behavior in a test docstring, not the old behavior.
- Not a defect when: The claim is true. For example, a function with `functools.lru_cache` is cached. A value can match the config that it was traced from.
- Label: Nit. Important when the false text describes safety, ownership, or a public contract.

### Doc claim does not hold
- Rule: Each documented command runs, each link resolves, each example works, and each documented mode works.
- Why: Users copy commands and examples. A broken one costs them time and erodes trust in the docs.
- Detect: Do not run a command from a changed doc. Confirm that its script, flags, and paths exist. Confirm that the suite it runs is in a workflow. Confirm that each path exists. Check that a docstring example has the type annotations that registration needs. Check that a documented mode does not need compiler support that is missing. Check that support labels agree across sibling APIs. Check that a tutorial step that the change removes is really no longer needed.
- Accepted fix: Remove stale commands and modes. Fix the example. Link to the official route for an install method.
- Not a defect when: A link targets a page that a pending docs change creates, and the description says so.
- Label: Important for a broken command, example, or mode in a user-facing doc. Nit for an internal doc.

### Docs not updated for a changed behavior
- Rule: The change updates each doc that describes the changed behavior.
- Why: Users and agents read the docs, not the diff. A stale default or a missing flag gives them wrong instructions.
- Detect: For a new or changed env var, read `docs/environment_variables.md`. For a new stats or metrics API, read the user-facing stats docs. For a new component, read the architecture doc that lists components. For a new suite or tool, read the README for the run command, inputs, and result schema. For a vendored-tree regeneration step, read the vendor-update recipe. For a new user entry point, check that the docs give its import path. For a deprecated flag, check that the docs mark it deprecated.
- Accepted fix: Update the doc in the same change. State the exact flag, value, and dependency. Mark a flag deprecated before its removal.
- Label: Nit. Important when the doc now states a wrong default or a wrong requirement.

### Test removed without replacement coverage
- Rule: When a change deletes or rewrites a test, the covered behavior is still tested.
- Why: A refactor can drop coverage silently. A removed validation can leave a test that expects the old error.
- Detect: List deleted test functions. For each, find the named replacement. When a check is removed, find tests that expect the old error. When upstream tests are skipped as a group, ask whether local tests cover the same behavior.
- Accepted fix: Update the old test for the new behavior. Name the replacement test in the description. Turn an obsolete failure test into a correctness test over the inputs proven on hardware.
- Not a defect when: The description names a replacement test that covers the same behavior.
- Label: Important when coverage is lost. Nit when only the name of the replacement is missing.

### Test is flaky or depends on order
- Rule: The test result does not depend on timing, random luck, test order, or state from earlier tests.
- Why: A flaky test hides real failures behind retries and blocks unrelated changes.
- Detect: Look for wall-clock timing asserts. Compute the miss rate of a statistical assertion. Look for a cold-cache test that depends on a unique shape. Look for process-wide caches and registries that teardown does not reset. Look for a stats read without a synchronize before it. Check `torch.randint` bounds, because the upper bound is exclusive.
- Accepted fix: Replace a timing assert with a deterministic signal, and keep the numbers in the description. Bound statistical checks so the miss rate is negligible. Check the cache state directly. Reset global state in teardown. Synchronize before each stats read. Use explicit synchronization instead of a retry delay in a race test.
- Label: Important for a gating test. Nit otherwise.

### Performance claim without numbers
- Rule: A performance claim in the title, the description, or a doc has a measured number against `main`.
- Why: An unmeasured claim cannot be checked, and it can hide a regression.
- Detect: Look for "faster", "speedup", "reduces latency", and quoted latency numbers. Check that the numbers name the shape, the revision, and the breakdown.
- Accepted fix: Add before and after numbers to the description. Remove numbers that are not measured.
- Label: Important for a false speedup claim. Nit for a missing number.

### Comment cites history or code outside the repository
- Rule: Comments and docstrings explain the code as it is. They do not cite PR numbers, review history, consumer motivations, or files outside the repository. They do not tell the story of the PR: what was tried, what an earlier revision did, or why a reviewer asked for the change.
- Why: These references go out of date, and a reader cannot verify them.
- Detect: Grep added comments for PR numbers, "previously", "before this fix", "now", "instead of", "we tried", script names, and the names of consumers. Confirm that each cited file exists.
- Accepted fix: Remove the reference. When code mirrors upstream PyTorch, name the upstream function or file it mirrors.
- Label: Nit.

### Doc wording is vague or off scope
- Rule: Docs use exact terms, define team vocabulary, and stay on their topic.
- Why: Vague words such as "legacy" or "a setting" force the reader to read the code.
- Detect: Look for undefined terms, labels without a meaning, a tutorial that claims more than it does, statements with no use to the reader, and how-to content in a design doc. Look for one process described with different terms in two docs.
- Accepted fix: State the concrete behavior. Add a legend for terms. Move off-topic sections to their own doc.
- Label: Nit.

## False-positive traps

- Check the effective config before you call a setting redundant. A directory `conftest.py` can set a flag that the test then overrides on purpose.
- Distinguish a unit test fixture from the real configuration before you question its coverage.
- Do not ask for a hang reproducer when the trigger cannot be removed in the process. A test on the real path can be accepted.
- An edit to existing tests in a feature PR can be correct. For example, device RNG differs from CPU RNG, so inputs move to CPU.
- A reference template file that does not execute can keep its placeholders.
- A test helper can assume the package default mode. Confirm the default before you report it.
- A name-level check can be an accepted gate when its limits are documented. Report it only when the docstring claims more.
- A new upstream test that waits for a PyTorch version is a valid xfail cause.
- A test file added to a label-triggered selection list can already run in the upstream suite.
- A named constant or a literal argument can be documented in a header. Read the header before you ask.

## Checklist

Read `docs/AI-testing.md` before you apply the test items.

- Add tests for new behavior. Add a regression test that fails without each bug fix.
- Add, remove, or narrow entries under `tests/pytorch_tests_native/skip_registry/`. Apply the rules in `tests/pytorch_tests_native/skip_registry/REVIEW.md`.
- Do not accept a source test patch that hides a backend defect.
- Put operation tests under `tests/python_ops/`, backend pass tests under the matching unit or component directory, and collective tests under `tests/distributed/`.
- Create a new test file only for a new feature area.
- Register each new C++ test in Bazel. Add it to CMake only when the CMake build supports its dependencies.
- Use `torch.testing.assert_close` for tensor comparisons.
- Build correctness inputs on CPU and move them to Neuron explicitly. Compare against the CPU implementation when it defines the contract.
- Use repository profiling tools, not wall-clock timing, in correctness tests.
- Restore modified global runtime state with a fixture. Reuse the Dynamo reset fixture of the same test area.
- Use the multi-device marker and filename conventions of the repository.
- Parametrize repeated dtype and shape cases. Use `pytest.raises(..., match=...)` for expected failures.
- Give each skip a specific public issue or registry reason.
- Cover empty tensors, scalar tensors, broadcasting edges, and boundary dtypes.
- Cover non-contiguous input when the operation claims to support it.
- Cover the functional and output variants when both are public. Cover forward and backward for a differentiable operation.
- Cover cache reuse with calls that differ in each output-changing constant.
- Cover repeated import for new registration logic.
- Make the change description match every affected subsystem.
- Update `docs/environment_variables.md` for each environment-variable change.
- Update the owning compiler documentation for each compiler CLI flag change.
- Update `README.md` for a user-visible backend contract change. Update `CONTRIBUTING.md` for a new contributor workflow.
- Use the recipe in `docs/AI-python-ops.md` for an operation workflow change.
- Keep each code sample runnable, and show only a supported path.
