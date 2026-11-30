# Review instructions

These rules apply to every pull request review, by a person or by an agent.
A `REVIEW.md` file in a folder adds rules for changes under that folder.
`AGENTS.md` and `CLAUDE.md` are also review rules. A change that breaks one of their rules is a finding.

## What Important means here

Report a finding as Important when the change can cause one of these:

- A wrong result: values, dtype, shape, error type, or side effects that differ from PyTorch on CPU.
- A silent failure: a swallowed error, a silent CPU fallback, or a partial result reported as success.
- A hang, a deadlock, a race, or a use-after-free.
- A stale compiled artifact, or a cache key that misses an input.
- A backward-compatibility break of a documented surface without a migration path.
- A security defect: untrusted input in a shell, a token available to pull request code, or private data made public.
- A false claim: a test that cannot fail without the fix, a test that does not run in CI, or a description that does not match the diff.
- A missing test for new behavior, or a missing regression test for a bug fix.

Report other actionable defects as Nit.
Report a missing template section, a missing `Fixes #` line, or a missing test command as Nit. A description that states a wrong behavior is still Important.
Report a defect that the change did not introduce as Pre-existing.
Put a design question that needs an owner decision in "Questions for the human reviewer". Do not label it.

## Cap the nits

Report at most five Nits in one review.
Report all style findings as one grouped Nit.

## Do not report

- Anything that CI or `pre-commit` already enforces: lint, formatting, import order, and type errors.
- A test failure that a CI check already reports.
- Vendored code under `third_party/`, unless the change edits it.
- Generated code, for example `torch_neuronx/protos/hlo_pb2.py`.
- Praise, and preferences that do not change behavior or clarity.

## Always check

- Each bug fix has a regression test that fails without the fix.
- Each new behavior has a test that runs in CI, on Neuron when the behavior depends on the device.
- Each new skip or xfail entry has a true root cause. The rules are in `tests/pytorch_tests_native/skip_registry/REVIEW.md`.
- Each changed default, environment variable, or public signature has a compatibility classification.
- The pull request title and description match the final diff.

## Evidence

- Cite a `file:line` in the source for each finding. Do not infer behavior from a name.
- State the input or state that triggers the defect, or the guard that is missing.
- State the consequence before the requested action.
