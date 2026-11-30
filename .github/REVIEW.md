# Review instructions: CI workflows

Perspectives: `ci-security`.

## What Important means here

- A pull request title, branch name, label, or dispatch input interpolated into `run:` or a script body.
- A token or a write credential available to code from a pull request branch.
- A cache, golden file, stable tag, or release asset that an untrusted run can write.
- Private test results, logs, or artifacts published to a public report.
- A gate job that reports success when its real work fails, or outputs that do not reach the consumer on every path.

## Always check

- Each third-party action is pinned to a commit SHA.
- A new test job is added to the shared reusable workflow, not to one caller.
