# Code Quality Review Perspective

Question: does the code fit how this repository is written?
Compare the change against `AGENTS.md`, the review rules, and the code next to the change.
This perspective runs on every pull request.
Conventions can be Important. Dead code is a Nit unless it hides a defect. Style is always one grouped Nit.

## How to review

1. Read the "Coding style" and "Writing style" sections of `AGENTS.md`.
2. List the changed files. Sort them into registry, environment, logging, test, source, and workflow files.
3. For each registry file under `tests/pytorch_tests_native/skip_registry/`, read the full new entry and the group around it.
4. For each new symbol, search the tree for its definition and its callers. Search the `.cpp` file, not only the header.
5. For each removed path or renamed item, search for the old name. Find readers, docs, and tests that still use it.
6. For each new literal number, string set, or environment variable, search for an existing constant, enum, or getter.
7. For each new file, compare its directory and name with sibling files of the same kind.
8. Read the diff for content that is not part of the stated change: debug output, scratch files, notes, and unrelated edits.
9. Collect all style findings. Report them as one Nit at the end.

## Defect classes

### Stale or stray skip and xfail entries
- Policy: The registry rules are in `tests/pytorch_tests_native/skip_registry/REVIEW.md`. The classes below are how to detect a break of them.
- Rule: Remove an entry for a test that the change makes pass. Do not add an entry for a test that passes.
- Why: A skip never runs, so the registry cannot report a recovered test. A stray xfail hides a passing test.
- Detect: When the change fixes an op or a lowering, search the registry for that op name. Check registry diffs after a merge conflict.
- Accepted fix: Run the affected tests on device. Remove the entries that pass. Keep the entries that still fail and say why.
- Not a defect when: Another registry entry, for example a pattern in an unimplemented-ops registry, still covers the test for a different cause.
- Label: Important.

### Skip versus xfail classification
- Rule: Use a skip for an unsupported feature, a hang, or a crash. Use an xfail for a defect with a planned fix.
- Why: The pass rate counts supported features. An xfail for an unsupported feature, for example native float64, changes that rate.
- Detect: Read the reason string. Words such as "not supported" in an xfail group, or "wrong result" in a skip group, show a mismatch.
- Accepted fix: Move the entry to the correct registry file and group. Skip a test only when it cannot pass on any accelerator.
- Not a defect when: A strict xfail would report an unexpected success that fails the job, and the author documents that.
- Label: Important when the class hides a test that can pass or misstates support. Otherwise Nit.

### Skip group, reason, and registry choice
- Scope: This class checks the registry form and placement. The claims and evidence perspective checks that the stated cause is true.
- Rule: Group entries by root cause. Put the reason in the group, not in a comment. Use the registry of the component that causes the failure.
- Why: The skip marker shows only the group reason. A broad bucket hides the real cause from readers and triage.
- Detect: Look for new entries in catch-all files such as `tests/pytorch_tests_native/skip_registry/xfail_tests/other.py`. Look for comments that explain one entry in a list.
- Accepted fix: Reuse an existing group for the same cause. Add a new group with a specific reason for a new cause. Move an aten defect out of a suite registry.
- Not a defect when: The entries fail for different reasons, for example at different world sizes. The reason already names the compiler error.
- Label: Important for a global skip that removes coverage from a full-suite run. Otherwise Nit.

### Registry layout
- Rule: Keep registry files short and readable. Put long test lists in list modules and reference them.
- Why: Readers use the registry files to see current skips. Long inline lists make them hard to read and review.
- Detect: Count new inline test names in a `*_registry.py` file. Look for many entries that differ only in dtype or class suffix.
- Accepted fix: Move the list under `tests/pytorch_tests_native/skip_registry/skipped_tests/` or `tests/pytorch_tests_native/skip_registry/xfail_tests/`. Use a glob pattern or a folder entry instead of a long list.
- Not a defect when: The list is short, or a pattern would match same-named tests in other classes.
- Label: Nit.

### Operation tracking and fallback marks
- Rule: Mark an op that runs on CPU as a fallback. Mark an op that runs on device as executed. Never mark one op as both.
- Why: The op tracker feeds tests and fallback reports. A wrong mark reports a CPU op as a device op.
- Detect: Search the diff for `markFallbackLogged`, `markExecutedLogged`, and `logOperationExecuted` (see `torch_neuronx/csrc/core/NeuronOpTracking.h`).
- Detect: Check that a new early branch does not bypass the `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS` check for a case that still goes to CPU.
- Accepted fix: Mark a full CPU fallback under the plain op name. Mark a host bounce inside a device op under its own bracketed name.
- Accepted fix: Put the mark after the fallback completes. Do not add a second warning where the mark helper already warns once.
- Not a defect when: The path runs on CPU and the change uses the fallback mark. That is the correct mark.
- Label: Important for a wrong mark or a bypassed fallback policy. Nit for a duplicate warning or a per-call warning on a hot path.

### Environment variables
- Rule: Add a new variable only when no existing variable can serve. Use the `TORCH_NEURONX_` prefix. Document it in `docs/environment_variables.md`.
- Why: Each variable is a public contract. Inconsistent parsing makes `true` work for one flag and fail for the next.
- Detect: Search for raw `os.environ.get(...) == "1"` in code that has typed getters, such as `torch_neuronx/neuron_dynamo_backend/settings.py`.
- Detect: Check for two variables that select the same mode. Check for a variable read on every dispatch instead of once.
- Accepted fix: Read the flag through the shared getter. Cache a C++ lookup in a static. Gate all new feature logic behind its flag.
- Accepted fix: When a change makes a variable a no-op, mark it deprecated in the docs and name the replacement.
- Not a defect when: The variable must be set before Python starts, so the runner config sets it. A beta path needs its own off switch.
- Label: Important for an undocumented user-facing variable, a removed variable with no migration, or ungated feature logic. Otherwise Nit.

### Project logging and error helpers
- Rule: Use the project logging macros, the module logger, and the existing error and status helpers.
- Why: Ad hoc prefixes and macros confuse users. A bypassed status helper leaks error handling into callers.
- Detect: Look for `[Tag]` prefixes in warnings, root `logging.*` calls in a file with a module logger, and hand-written start and end timers.
- Detect: Look for `assert` used for a runtime check. Python removes asserts under `-O`.
- Accepted fix: Use `TORCH_NEURONX_LOG` or a subsystem macro from `torch_neuronx/csrc/core/NeuronLogging.h`. Use `TORCH_NEURONX_TIMED_SECTION` for hot-path timing.
- Accepted fix: Consume runtime status through the wrappers in `torch_neuronx/csrc/core/runtime/NRTHandler.h`. Raise an explicit exception with a message.
- Accepted fix: Keep the error log on an unexpected path. Log the full error text. Use `assert_raises` from `tests/utils/neuron_test_utils.py` in negative tests.
- Not a defect when: The `stacklevel` points at the user call site. A generic log replaced a specific one because recovery code now reports the cause.
- Label: Important for `assert` as a runtime check or a dropped error signal. Otherwise Nit.

### Local override instead of an upstream fix
- Rule: Fix a test defect in the PyTorch test fork or upstream. Do not add a local patch that hides a backend defect.
- Why: Monkeypatches of PyTorch internals break when upstream changes. Each override must be maintained by hand.
- Detect: Read new code in `tests/pytorch_tests_native/neuron_overrides.py` and `tests/pytorch_tests_native/conftest.py`. Ask if the patched behavior is correct.
- Accepted fix: Change the test in the fork that `tests/pytorch_tests_native/README.md` names. Blocklist a framework-only test that does not target an accelerator.
- Not a defect when: The override uses a downstream-backend hook such as the `privateuse1` device, or a path shim that upstream bare imports need.
- Label: Important when the override hides a backend defect. Question when the upstream path is unclear.

### Workaround and follow-up tracking
- Rule: Track each workaround with a public issue. Put the same TODO and issue reference at each location of the workaround.
- Why: An untracked workaround stays after the compiler or dependency fix lands. A broad skip without a plan becomes permanent.
- Detect: Search for the same workaround pattern in Python and C++. Check new xfail groups and class-level skips for an owner or an issue.
- Accepted fix: Add `TODO: <action> when <condition> (<issue>)` at each site and cross-reference the sites. Put a version requirement in the build, not in a comment.
- Not a defect when: The removal condition is documented and depends on a release outside the repository, for example the OS release.
- Label: Important for a whole-class skip with no long-term plan. Otherwise Nit.

### Magic numbers and hard-coded values
- Rule: Replace a literal with a named constant, a derived value, or a documented setting.
- Why: A hard-coded device size or core count breaks on another platform. A test that asserts an internal number breaks on a tuning change.
- Detect: Look for new literals in guards, launch grids, timeouts, and tolerances. Look for string sets that act as an enum.
- Accepted fix: Use an existing helper such as `get_lock_timeout` in `torch_neuronx/kernels/cache_utils.py`. Use `torch.iinfo`, `std::numeric_limits`, or an enum.
- Accepted fix: Make platform constants depend on the platform. Key dtype tables by dtype objects, not names.
- Not a defect when: The value is a measured bound with a recorded rationale and a setting can override it.
- Label: Nit. Important when a hard-coded hardware value can cause a wrong result on another device.

### File and module placement
- Rule: Put code, tests, and infrastructure in the directory that sibling files of the same kind use.
- Why: Misplaced files are hard to find and can drop out of the runs that collect them.
- Detect: Compare each new path with its siblings. Upstream test tooling lives under `tests/pytorch_tests_native/runner/`. Shared test infrastructure lives under `testing/`.
- Detect: Look for generic helpers in a feature module, private names imported across packages, and edits to deprecated test infrastructure.
- Accepted fix: Move generic dtype helpers to `torch_neuronx/dtype_utils.py`. Add tests to the existing test file for the feature. Use `.cpp` for new C++ sources.
- Accepted fix: Keep workaround helpers private. Use directory and wildcard rules in `.github/CODEOWNERS`.
- Not a defect when: The suggested directory is excluded from the unit test run, or the file follows the existing placement of similar kernels.
- Label: Important for a change to deprecated infrastructure or a test that no run collects. Otherwise Nit.

### Incomplete diff
- Rule: Every symbol, import, and include that the change uses must exist in the change or in the tree.
- Why: A missing file fails the build or the import on a clean checkout.
- Detect: For each new call, import, binding, or include, search for its definition. For each new binding, search for its caller.
- Accepted fix: Add the missing file to the change, or fix the include.
- Not a defect when: The definition or the caller is in the matching `.cpp` file or another file that the search did not cover.
- Label: Important.

### Dead and superseded code
- Rule: Remove unused functions, parameters, fields, exports, files, and the legacy path that the change supersedes.
- Why: Dead code misleads readers and keeps old paths alive that nobody tests.
- Detect: After a migration, search for the removed class or mode. Look for values computed and never read, unused parameters, and duplicate declarations.
- Detect: Look for long-disabled CI jobs, unused workflow exports, and old runner scripts that a new runner replaces.
- Accepted fix: Delete the dead path and its tests. Remove a null check on a value that is never null, or replace it with an assert.
- Not a defect when: Another live path still uses the class or helper. Search eager dispatch, the C++ collective backend, and concatenation first.
- Not a defect when: The author marks the branch as a deliberate defensive fallback, or the flag gates a path that is not active yet.
- Label: Nit. Important only when the dead code hides a live defect or misleads a reader about behavior.

### Duplicated logic
- Rule: Define a message, a key format, a constant, or a loop once and reuse it.
- Why: Copies drift. Two cache-key builders with different formats cause misses or collisions after one edit.
- Detect: Compare each new block with blocks in the same file. Look for repeated setup and teardown in public API functions.
- Accepted fix: Extract a shared helper or a context manager. Extend an existing helper with a parameter. Parametrize one test across ops.
- Not a defect when: A helper changes semantics, for example it isolates RNG state. The duplicate is short test setup that RAII order needs.
- Label: Nit. Important when the copies already disagree.

### Redundant parameters, defaults, and configuration
- Rule: Remove a parameter, a default, or a config field that has no effect or that repeats the default.
- Why: Defaults on internal APIs hide missing data. A boolean that turns a function into a no-op splits one job across two places.
- Detect: Look for `None` defaults followed by `x or DEFAULT`, config fields equal to the default, and two fields that select one mode.
- Accepted fix: Put the real default in the signature. Let the caller decide whether to call the function. Let the runner derive values it can derive.
- Label: Nit.

### Missing docstring on a new public API
- Rule: Each new public callable has a docstring. It states what the callable does, its arguments, its return value, and the errors that it raises.
- Why: A user reads the docstring, not the code. A public API with no docstring has no stated contract, so a later change can break callers with no warning.
- Detect: List each new public function, class, and method in the diff. A public name has no leading underscore and is under `torch_neuronx/`, in `__all__`, or in `torch.neuron.*`. Check each one for a docstring.
- Accepted fix: Add a short docstring in the style of the neighboring public functions. State the contract only. Add a runnable example only when the call is not obvious.
- Not a defect when: The callable is private, is a test, or overrides a base method that documents the contract. A one-line docstring is enough for a simple getter.
- Label: Nit.

### Stray content
- Rule: Remove debug output, scratch files, committed findings, temporary markers, generated data, and accidental submodule pointers.
- Why: Stray content ships to users, confuses readers, and makes the diff larger than the change.
- Detect: Look for files with no reference, `TEMPORARY` or "remove before merge" comments, smoke configs, large JSON files, and investigation notes in source tables.
- Accepted fix: Delete the content. Generate data at run time. Follow the existing pattern for generated defaults.
- Not a defect when: The line is not part of the diff. Confirm the line is in the change before you report it.
- Label: Nit. Important for a temporary CI config or a large generated artifact that would merge.

### Unrelated changes
- Rule: Keep the diff to the stated change. Move files and do refactors in a separate commit or pull request.
- Why: Unrelated edits hide the real change and make review slower.
- Detect: Look for edits to files that the change does not need, comments added to unchanged code, and whole-file line-ending churn.
- Not a defect when: A pre-commit hook made the edit, or the comment edit reflects a real behavior change.
- Label: Nit.

### Build flags and third-party code
- Rule: Scope a warning or error suppression flag to the third-party targets that need it. Keep license attribution for derived code.
- Why: A global `-Wno-error` also weakens checks on first-party sources. Derived code without attribution is a license risk.
- Detect: Read changes to `.bazelrc` and `BUILD.bazel` files for global copts. Ask whether new files copy code from an open source project.
- Accepted fix: Apply the flag to the third-party target only. Add the license header and attribution.
- Label: Important.

### Style
Report every finding in this class as one grouped Nit. Never block on style.
- Comments: Apply the coding style in `AGENTS.md`. Also remove comments that narrate the design process or give history, banners, timings, and references to work that has not landed.
- Docstrings: Keep a docstring to the contract. Remove text that restates the signature, repeats the body line by line, or tells the story of the PR.
- Comments: Put a function comment in its docstring. Keep a comment at the site of the behavior. Keep useful comments that a rewrite deleted.
- Comments: Add a short why comment for a non-obvious choice, for example a cache key, an ignored argument, or an early break.
- Names: Name a thing for what it holds or does. Do not name a full suite after one subset. Do not use vague labels such as "legacy".
- Names: Use one term for one concept across an API. Rename the backing field with the accessor. Qualify generic words such as "cache" in metrics.
- Structure: Split a long function into named steps. Group parallel arrays into a struct. Use typed records instead of raw dicts.
- Structure: Prefer a two-pass collect-then-remove loop over an in-place swap-and-erase loop. Avoid `const_cast` in a read-only method.
- Tests: Write a test as a normal test function, not as a code string in a subprocess or a parameter, unless isolation is required.
- Not a defect when: The name or the separator follows the existing convention in the same file. The `X as X` import form marks an explicit re-export.
- Label: Nit, one grouped finding.

## False-positive traps

- Search the whole tree before you report an unused symbol. Callers often live in the `.cpp` file, not the header.
- Before you remove "dead" infrastructure after a migration, check every live consumer. Shared classes often outlive the removed path.
- Confirm that a line is part of the diff before you ask for its removal.
- Accept a measured or documented constant. Ask for the rationale only when none is recorded.
- Accept a duplicate when a helper would change semantics, for example RNG state or RAII order.
- Accept a separate environment variable when the two paths have different maturity or different defaults.
- Accept a `sys.path` shim in the upstream test harness. Upstream files use bare sibling imports.
- Accept naming and layout that match the existing convention of the same file, even when a different style is cleaner.
- Do not ask for an upstream fix for behavior that only a downstream backend needs.

## Checklist

- Keep state explicit at module construction or object construction.
- Reject hidden cross-file flags that change behavior through `getattr` or `setattr`.
- Use separate functions or classes for fundamentally different code paths.
- Document each new Python-to-C++ and operation-to-kernel contract: inputs, outputs, invariants, ownership, and cleanup duties.
- Match the established pattern in the same file and subsystem.
- Avoid speculative abstractions and one-use trivial helpers.
- Keep registration and initialization order explicit. Make repeated import and registration safe.
- Re-export each intended public callable from a documented package surface. Document new `torch.neuron.*` APIs in the change description.
- Avoid hidden control flags on a public function.
- Search for an established decorator, fixture, and registration pattern first.
- Check type hints, documentation, discoverability, and future compatibility of a new API.
- Use names that state intent. Use comments only for non-obvious context.
- Remove unused code. Do not comment it out.
- Keep the solution no more complex than the requirement.
- Preserve package entry points unless the change is intentional and tested. Keep `_autoload` safe under repeated import.
- Define environment defaults at the package initialization boundary.
- Register custom tensor containers with `torch.utils._pytree`.
- Use project logging, not `print()`, in production paths.
- Use traceable shape and dtype checks in operation implementations.
