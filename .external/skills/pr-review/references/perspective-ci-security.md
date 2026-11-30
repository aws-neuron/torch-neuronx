# CI, Security, and Release Review Perspective

Question: can the change leak data, run untrusted code, write a shared artifact from an untrusted run, or report a wrong status?
Compare the change against the workflow triggers, inputs, tokens, runners, callers, and sibling workflows on `main`.
This perspective is path-triggered. Run it when the diff touches `.github/`, `tools/build`, release tooling, a Dockerfile, or CI runner code under `tests/pytorch_tests_native/runner/`.
Also run it for these topics in any path: subprocess calls, credentials, pickle or `torch.load` input, and uploads.

## How to review

1. Read the trigger block (`on:`) of each changed workflow first. Note who can start it: a pull request, a fork, a label, a dispatch, a schedule, or a push.
2. For each `${{ ... }}` expression in a `run:` block or a `github-script` body, ask if a person outside the maintainers can set the value.
3. For each token, secret, or write-capable credential, find the code that runs in the same job. Ask if a pull request branch controls that code.
4. For each upload, cache write, golden refresh, tag move, or release publish, list every gate that limits it to a trusted branch and workflow.
5. For each gate or verdict job, trace the exit code and each output to the consumer. Check the `needs.<job>.outputs.<name>` references and the `if:` conditions.
6. Find the callers of each changed reusable workflow (`_reusable-*.yml`) and the siblings that use the same image tags, runner labels, or matrix.
7. Read the workflow README, when one exists, for the intended flow. Trust the workflow file when the two differ.
8. Run read-only checks only. Use `git grep`, `git log -p`, and `gh api` for reads. Do not dispatch a workflow.

Useful searches:

- `git grep -n '\${{ *\(inputs\|github.event\|github.head_ref\)' .github` finds expressions that can carry untrusted text.
- `git grep -n 'pull_request_target\|workflow_run\|repository_dispatch' .github/workflows` finds privileged triggers.
- `git grep -n 'GH_TOKEN\|GITHUB_TOKEN\|secrets\.\|id-token' .github` finds credential use.
- `git grep -n 'release-\|contribute-\|refs/heads/main' .github tests/pytorch_tests_native/runner` finds branch gates.
- `git grep -n 'always()\|!cancelled()\|continue-on-error' .github/workflows` finds verdict-sensitive conditions.

## Defect classes

### Shared artifact write from an untrusted run

- Rule: Only a trusted workflow on a protected branch can write a shared cache, golden file, stable tag, or release asset.
- Why: A pull request run, a manual run, or a run on a look-alike branch can poison data that every later run trusts.
- Detect: Find each write path and the conditions that enable it. Check the ref regex in `tests/pytorch_tests_native/runner/persistent_cache.py`, `.github/workflows/_reusable-block-perf.yml`, and each wheel publish workflow. Check the `branches:` filter of each release workflow. Look for a `startsWith`, a `release-*` glob, or an unanchored regex. Look for a manual workflow input that turns on an upload.
- Accepted fix: Remove the write input from manual workflows. Anchor the ref pattern to a numeric version, and apply the same pattern at every site. Use more than one independent gate: the caller input, the write credential, and a branch check in the runner. For a branch prefix that any writer can create, also require a repository variable or a protected branch. Read the storage location from the environment that the runner supplies. Do not hard-code it.

  ```text
  before: release-.*            (matches release-test, release-x)
  after:  ^release-[0-9]+\.[0-9]+(\.[0-9]+)?$
  ```
- Not a defect when: The run only reads the shared data. A read-only path can fail open to a cold build.
- Label: Important.

### Untrusted input in shell or script source

- Rule: Do not interpolate a dispatch input, a pull request title, a branch name, a label, or a commit message into `run:` or a `github-script` body.
- Why: The expression expands before the shell parses the text. A quote, a backtick, a newline, or a heredoc terminator in the value runs as a command.
- Detect: Search `${{ inputs.* }}` and `${{ github.event.* }}` inside `run:` and `script:`. Pay attention to `.github/actions/run-test-suite/action.yml`. It wraps `test-command` in single quotes, and `.github/actions/run-test-suite/run_test.sh` parses it again. A caller that puts `${{ inputs.X }}` inside `test-command` is injectable.
- Accepted fix: Pass the value through a step `env:` and read it as a shell variable or with `process.env`. Some self-hosted runner setups forward only the `run:` text and drop the step `env:`. On those runners, read the value from `$GITHUB_EVENT_PATH` or from a JSON file with `jq`, as `.github/workflows/_reusable-upstream-tests.yml` does. Validate free-form values with a strict grammar in a hosted preflight job. Prefer a `choice` input or a checked-in profile.

  ```yaml
  # before
  run: echo "${{ inputs.ids }}"
  # after
  env:
    IDS: ${{ inputs.ids }}
  run: echo "$IDS"
  ```
- Not a defect when: The value is a fixed set, for example a `choice` input, a `boolean` input, `github.run_id`, or a job output that the workflow computes from trusted data. A complex file-based handoff is often the injection fix. Do not flag it as needless complexity.
- Label: Important. Write access is necessary to dispatch, but it is not a defense.

### Token available to pull request code

- Rule: A step that holds a token or a write credential must run only code from the default branch.
- Why: A pull request branch can edit the script that the step runs and take the token.
- Detect: For each job with `GH_TOKEN`, a GitHub App token, `id-token: write`, or a secret, check the `actions/checkout` ref and the trigger. Check `pull_request_target` jobs for a checkout of the head. Check that a fork pull request cannot reach a self-hosted runner without the `safe-to-test` label. Check that `permissions:` is as narrow as the job needs. Check that a step gets a token only when it calls an API.
- Accepted fix: Require `github.ref_name == github.event.repository.default_branch` on the job. Bind the job to an environment that permits only `main`. Narrow the App token permissions. Remove a token that the step does not use. Set `persist-credentials: false` on checkout.
- Not a defect when: A `pull_request_target` job does not check out or run pull request code, as in `.github/workflows/labeler.yml`.
- Label: Important.

### External code import without a pinned, approved head

- Rule: An automation that imports an external pull request must pin the exact validated commit and recheck approval on that commit.
- Why: A pull request number can advance to a new commit after validation. Two pull requests can share a commit SHA. The import then takes code that no maintainer approved.
- Detect: Read the import workflow and the import tool configuration. Check that the job requires an open, non-draft pull request, a maintainer trigger, and a maintainer approval on the current head. Check that the importer gets the validated SHA as a fixed ref. Check that it selects by pull request number, not by SHA alone.
- Accepted fix: Pass the validated head SHA as an expected fixed ref. Recheck the label, the state, and the head approval just before the import. Pin the downloaded import tool to a version and a SHA256.
- Label: Important.

### Wrong or missing verdict

- Rule: A gate job must fail when its real work fails, and its outputs must reach the consumer on every path.
- Why: A merge gate that is always green lets regressions in. A gate that is always red blocks every merge.
- Detect: Check these patterns:
  - A reusable workflow declares `outputs:` inside `inputs:`. The consumer then reads an empty value.
  - An early return in a gate script skips the output write, for example in `tests/pytorch_tests_native/runner/aggregate_upstream_results.py`.
  - A tool can exit 0 after a partial run, and no job grades the result artifact.
  - A diagnostic step has no `if: always()` of its own. A failed earlier step then skips it.
  - A parsed value (a request ID, an image URI) can be empty, and later jobs use it.
  - A job only echoes, and the real side effect happens elsewhere.
  - Two flags conflict, for example a smoke-only run that reports as the full suite.
  - A soft-fail setting goes on more suites than the change needs.
  - Broken YAML indentation silently changes the structure.
- Accepted fix: Declare outputs at the workflow level and wire them to job outputs. Emit the gate outputs on every exit path, including the fail-closed path for no data. Put the gate decision in a pure function with a unit test. Add an aggregation job with `if: always()` that fails on a missing or failing row. Fail the step when a required value is empty. Reject conflicting flags in the preflight.
- Not a defect when: The author documents a manual check for a rare operation and tracks a follow-up. Label that as Question.
- Label: Important.

### Release order and sibling drift

- Rule: Each image, tag, cache, and upload must exist before a consumer uses it. Each sibling workflow must use the same scheme.
- Why: A consumer that reads a tag that only a not-yet-green producer publishes fails on every run. A promotion that moves a shared tag to a new base breaks consumers that expect the old base.
- Detect: When the diff changes an image tag, a runner label, a build arg, an OS version, or a matrix dimension, list each workflow that uses the same value. Check `.github/workflows/merge-queue.yml`, `.github/nightly-wheel-matrix.json`, and each nightly and promote workflow. Check that every image build in the job passes the matching build args. A default arg can select the old OS. Check that a change can go to a release branch with a different build config.
- Accepted fix: Keep consumers on the current tags until the producer publishes the new ones. Keep old tags on old bases until all consumers move. Update every sibling in the same change. Run the full suite before a stable tag moves. Before a cherry-pick to a release branch, wait for a green nightly and run the release workflow.
- Not a defect when: The workflow tests with the previous release artifacts because the new artifacts do not exist yet. An external process creates the tag from the repository and branch name.
- Label: Important for a break on merge. Question for a follow-up that the author tracks.

### Test coverage outside the shared suite

- Rule: Add a new test job to the shared reusable workflow that nightly, dependency guard, and release call. Do not add it to one caller.
- Why: A job in one caller skips the other pipelines. A duplicate workflow or a private schedule runs the same suite twice and wastes device runners.
- Detect: Look for a new job in a nightly or dependency-check workflow that a reusable workflow such as `.github/workflows/_reusable-full-wheel-tests.yml` should own. Look for an `if:` that limits coverage to one caller. Look for a new `cron:` on a test workflow. Look for two files for one suite, a reusable file without the `_reusable-` prefix, a commented-out deprecated matrix, or a temporary workflow that triggers on a feature branch.
- Accepted fix: Move the job into the shared reusable workflow. Remove the caller-specific condition. Delete the duplicate or temporary file. Remove the deprecated matrix and add the current configuration.
- Label: Important when a pipeline loses coverage or a stray workflow runs. Nit for structure only.

### New gate not wired or not exercised

- Rule: A new test suite or a new blocking node must be registered in every selection config. The merge-queue run must execute it before merge.
- Why: A suite that is missing from a selection config never runs. A required check that is not in the required list does not gate merges.
- Detect: For a new suite, check `tests/pytorch_tests_native/upstream_pytorch_test_distribution_config.json` and `tests/pytorch_tests_native/label_test_selection.json`. Check that a new gate passes the same PyTorch version input as the suite that it mirrors. Check that a new validator for contributed content runs in CI.
- Accepted fix: Register the suite in each config. Add the full-suite label so that the merge-queue run includes the new node. Ask the owner to add the job to the required checks.
- Not a defect when: A wheel validation workflow only checks that release artifacts install. It does not need every new test.
- Label: Important.

### Shared path or result overwrite

- Rule: Each relayed artifact and each aggregated result needs a key that is unique for the run and the mode.
- Why: Without a run ID in the path, each nightly overwrites the previous data. Without a mode in the key, one mode overwrites the other.
- Detect: Check the order of the step that stamps a run ID and the step that writes or uploads. Check the key of each aggregation index when the same tests run in two modes. Check that a smoke config that seeds a shared cache uses the same sharding as the full config.
- Accepted fix: Stamp the file after the last write. Key results by artifact name and test ID. Add a regression test. Match the shard count.
- Not a defect when: The author changes the storage layout on purpose and moves the consumers in a tracked change. Ask about downstream readers as Question.
- Label: Important.

### Private data in public output

- Rule: Private test results, logs, internal locations, and internal-only docs must stay out of public reports and the public mirror.
- Why: The repository mirrors to a public repository. A report step or a doc can publish private failure data.
- Detect: Check each step that posts results to an external dashboard or to a public repository. Check new docs and skills for internal names, locations, and links. Check that local tool settings files are in `.gitignore`. Check logs: a helper that prints each command line, such as a release helper that runs commands, can print a token that the command carries as an argument.
- Accepted fix: Limit reporting to the intended scope and state the scope. Mark internal-only content so that the mirror excludes it. Pass a credential through the environment, not the command line.
- Label: Important.

### Free-form or late-validated inputs

- Rule: An input that selects behavior is a `choice` or a structured list. Validate all inputs in a hosted preflight before an image build or a device job.
- Why: An unsupported value is silently ignored, or it fails only after a long build and a device allocation.
- Detect: Look for comma-separated ID strings, string inputs with a closed set of valid values, and numeric inputs used in shell arithmetic.
- Accepted fix: Use a `choice` input. Add a preflight job that rejects non-integers and invalid relations, for example a timeout that is not greater than a copy buffer.
- Label: Important when the input reaches shell or selects the wrong workload. Nit for maintainability only.

### Timeouts

- Rule: Each CI job timeout is near the real run time. A long subprocess has an inner timeout below the job limit.
- Why: A long timeout holds a device runner on a hang. Without an inner timeout, the job ends before it copies outputs, and the diagnostics are lost.
- Detect: Compare `timeout-minutes` with the run time and with nearby jobs. Values above 240 minutes need a reason. Check that a runner subprocess stops before the job limit minus a copy buffer.
- Accepted fix: Lower the timeout to the agreed budget. Add an inner timeout and keep a cleanup buffer.
- Not a defect when: The author lowers a timeout on purpose to end hung shards sooner.
- Label: Important for a missing inner timeout. Nit for a high cap.

### Path filters and labeler globs

- Rule: A path filter or a labeler rule matches every input it guards, and a negation pattern has an effect.
- Why: In `actions/labeler`, each `any-glob-*` pattern matches on its own, so a negation does nothing. A wrong label selects the wrong tests.
- Detect: In `.github/labeler.yml`, find rules that combine a positive glob with a `!` glob under `any-glob-to-any-file` or `any-glob-to-all-files`. In `.pre-commit-config.yaml` and workflow `paths:`, check that each generator input is in the pattern.
- Accepted fix: Use `all-globs-to-any-file` or `all-globs-to-all-files` with the negation. Add a comment that states why. Add the missing input to the pattern.
- Label: Important for the labeler. Nit for a hook pattern.

### Unpinned dependencies and actions

- Rule: Pin each third-party action, downloaded tool, and installed package. Explain each pin.
- Why: An unpinned install changes behavior between runs and is a supply-chain risk.
- Detect: Look for `pip install <pkg>` without a version in a workflow step. Look for a tool download without a checksum. Look for a SHA pin without a version comment.
- Accepted fix: Pin the version, or ship the package in the CI image. Add a SHA256 check for a download. Add a comment with the version next to a SHA pin.
- Not a defect when: A reference follows the same branch ref as the upstream reference workflow on purpose. Label that as Question.
- Label: Nit. Important for a tool that runs with a token.

### Wasted CI work

- Rule: A job runs on the cheapest runner that can run it, and it reuses outputs that already exist.
- Why: Device runners are scarce. A redundant build or a test without hardware needs on a device runner delays other jobs.
- Detect: Look for a test without hardware needs on a device runner. Look for a new job that repeats work that another job exposes as an output. Look for `always()` on a downstream job whose consumer skips on cancel. Use `!cancelled()` there.
- Accepted fix: Move the job to a hosted runner. Read the value from the existing job output. Change the condition to `!cancelled()`.
- Label: Nit or Question.

### Subprocess, deserialization, and logs in Python tooling

- Rule: Pass subprocess arguments as a list. Do not load caller-provided pickle data or call `torch.load(..., weights_only=False)` on it.
- Why: `shell=True` with interpolated input runs commands. A pickle payload runs code when it loads.
- Detect: Search the diff for `shell=True`, `os.system`, `pickle.load`, and `torch.load`. Check where the loaded file comes from.
- Accepted fix: Use a list of arguments. Use `weights_only=True` or a safe format.
- Not a defect when: The file is a build artifact that the same trusted job wrote.
- Label: Important.

## False-positive traps

- One approval from any listed owner satisfies a CODEOWNERS rule with several teams. That is the documented GitHub behavior.
- GitHub artifact retention and the retention of external storage are separate settings. A short artifact retention does not delete stored data.
- A per-job runner label that includes the run ID only needs to be unique within one attempt. Do not flag it for a re-run without evidence.
- A test checkout that tracks `main` while the job reuses one built wheel is intentional.
- An environment flag that turns off writes for a feature that the change does not support is intentional.
- A wheel validation workflow that only fetches release artifacts does not need the full test list.
- A concurrency change that is not related to the change is out of scope. Do not ask for it.
- A manual update path for a baseline can be intentional, so that a person verifies each change. Label it as Question.
- A follow-up that the author tracks in the description is Question, not Important, unless the change breaks a pipeline on merge.

## Checklist

- Do not load caller-provided pickle data. Do not call `torch.load(..., weights_only=False)` on caller-provided content.
- Keep credentials and non-public locations out of logs and artifacts.
- Pass subprocess arguments as a list. Do not interpolate user input into a command with `shell=True`.
- Do not let untrusted input select an environment-variable name.
- Validate paths before a compiler or artifact process writes to them.
- Read untrusted workflow input from the event file or an environment variable, not from shell interpolation.
- Keep tokens away from code that a pull request branch controls.
- Keep private results, logs, and artifacts out of public reports.
- Make a workflow job fail when a required step fails.
