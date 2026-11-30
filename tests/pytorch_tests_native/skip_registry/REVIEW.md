# Review instructions: skip and xfail registry

## What Important means here

- A skip or xfail entry that hides a defect that the pull request claims to fix.
- An entry whose reason is not the true root cause.
- A skip for a whole test class with no tracked long-term fix.

## Rules

- Use a skip for an unsupported feature or a hang. Use an xfail for a defect with a planned fix.
- Put the entry in the correct registry and in an existing skip group or category.
- Group entries by root cause. Put the reason in the group, not in a comment.
- Explain why a test that passed before now fails.
- Do not add a global skip for an issue in one suite.
- Remove stale entries for tests that now pass.
- Prefer a pattern to a long list of test names.
