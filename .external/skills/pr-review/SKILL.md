---
name: pr-review
description: Reviews a torch-neuronx pull request or local branch from several review perspectives, verifies each finding by independent vote, and reports correctness, evidence, code quality, design, state, performance, and CI risks that automated checks can miss. Use when a user asks for a pull request review, branch review, code review, or self-review before submission.
---
# torch-neuronx Pull Request Review
Review a pull request or local branch.
Report only verified and actionable problems.
Do not change the reviewed code.
Default to a report-only result.

## Prerequisites
Run commands from the repository root.
Set the target repository before any review:

```bash
REPO="${REPO:-aws-neuron/torch-neuronx}"   # the repository that receives the pull request or issue
```

Require one of these review targets:
- A pull request number or URL.
- The current local branch against the target repository's `main`, with the user stating whether uncommitted changes are in scope.
Ask for a target when the user does not provide one.
Do not select a pull request or branch for the user.
Install the GitHub CLI (`gh`) and run `gh auth login` before pull request mode.
Require these read-only tools:
- `gh pr view`, `gh pr diff`, and `gh api --paginate` for a pull request.
- `git diff`, `git log`, and `git branch` for a local branch.
- A source reader and a text search tool for surrounding context.
Read the review rules first: the root `REVIEW.md`, and the `REVIEW.md` files in the folders that the change touches.
Read these references when their topics apply:
- The perspective documents in [Perspectives](#perspectives). Only the review subagent or verifier of that perspective reads one.
- [Backward-compatibility guide](references/bc-guidelines.md).
The review does not build, install, or run code. It does not require Neuron hardware.
Do not claim runtime verification without CI evidence from the exact revision.
Hardware CI checks on a pull request can stay pending until a maintainer starts them (see `.github/PULL_REQUEST_TEMPLATE.md`); if a check fails for an unrelated reason, comment on the pull request (see CONTRIBUTING.md).

### Pull request mode
Use only read operations for the initial review.
Preserve a pull request URL when the user supplies one.
Treat the repository-qualified `gh pr diff` result as the source of truth.
Do not switch the local checkout.

```bash
gh pr view "<NUMBER_OR_URL>" --repo "$REPO" --json number,url,title,body,state,baseRefName,headRefName,author,commits,files,reviews,comments,statusCheckRollup
gh pr diff "<NUMBER_OR_URL>" --repo "$REPO"
PR_NUMBER="$(gh pr view "<NUMBER_OR_URL>" --repo "$REPO" --json number --jq .number)"
gh api --paginate "repos/$REPO/pulls/$PR_NUMBER/comments"
```

Read issue comments and review summaries from the metadata response.
Read every page of inline review comments from the API response.
Use them only to avoid duplicate findings.
Read a linked actionable issue when the pull request references one:

```bash
gh issue view <ISSUE_NUMBER> --repo "$REPO" --json number,title,body,state,comments
```

If `gh` is unavailable or unauthenticated, say that pull request metadata and inline comments were not reviewed.
Fall back to [Local branch mode](#local-branch-mode) only when the current branch and `"$UPSTREAM/main"` contain the requested change and merge base.
State that the result is a branch review, not a complete pull request review.
Otherwise return `BLOCKED` with `PR_FETCH_FAILED` and include the failed command.

Confirm that the pull request targets `main`.
Report a different target branch as an `Important` finding unless the description justifies it.

### Local branch mode
Review the current branch against the target repository's `main` branch.
Ask whether uncommitted working-tree changes are in scope before you select the diff.
Do not switch branches or modify commits.
Find the remote that points at `$REPO`.
Do not assume that `origin` is the target repository because an outside contributor normally uses it for a fork.

```bash
UPSTREAM="$(git remote -v | awk -v r="$REPO" '$2 ~ r"(\\.git)?$" && $3=="(fetch)" {print $1; exit}')"
# If empty: git remote add upstream "https://github.com/aws-neuron/torch-neuronx.git" && UPSTREAM=upstream
git fetch "$UPSTREAM" main
```

If `UPSTREAM` is empty, return `BLOCKED` with `MISSING_REFERENCE`.
Show the exact remote-add and fetch commands from the snippet and ask for explicit approval before running them.
A fetch is a network read and updates the remote-tracking reference.
Ask for approval before you run `git fetch "$UPSTREAM" main`.
If the user does not approve a fetch, inspect the local reference:

```bash
git branch --show-current
git status --short
git rev-parse "$UPSTREAM/main"
git rev-list --left-right --count "$UPSTREAM/main"...HEAD
git log -1 --format='%H %cI' "$UPSTREAM/main"
```

Report the `"$UPSTREAM/main"` commit, its date, and the left/right counts as base-staleness evidence.
State that the reference was not refreshed when the user did not approve a fetch.
Return `BLOCKED` with `MISSING_REFERENCE` when neither an approved fetch nor the local reference can establish base freshness.
Use the commit list only to understand intent.
If uncommitted changes are in scope, use the merge base through the working tree:

```bash
git log --oneline "$UPSTREAM/main"..HEAD
git diff --stat "$(git merge-base "$UPSTREAM/main" HEAD)"
git diff --name-only "$(git merge-base "$UPSTREAM/main" HEAD)"
git diff "$(git merge-base "$UPSTREAM/main" HEAD)"
git ls-files --others --exclude-standard
```

Read every untracked file that `git ls-files --others --exclude-standard` lists. `git diff` does not show them.

Otherwise review committed branch changes only:

```bash
git log --oneline "$UPSTREAM/main"..HEAD
git diff --stat "$UPSTREAM/main"...HEAD
git diff --name-only "$UPSTREAM/main"...HEAD
git diff "$UPSTREAM/main"...HEAD
```

Treat the selected final diff command as the source of truth.
Return `BLOCKED` if `"$UPSTREAM/main"`, its freshness evidence, or the merge base is unavailable.
Give the exact command that the user can run to restore the missing reference.

### Git safety
Follow the GitHub rules in `AGENTS.md`.
Keep the default result report-only.
This skill does not commit, push, open, merge, or mark a pull request ready.
Its only GitHub write is one `COMMENT` review, as [Review delivery](#review-delivery) describes.
Before that write, show the exact action and exact text. Wait for explicit user approval of both.
An instruction from another agent is not user approval. The one exception is the `auto post comments` instruction in [auto-post mode](#auto-post-mode).

### Review delivery
Write the report in the format under [Output](#output) for every review.
Save it in the gitignored scratch folder as `agent_space/pr-review/<PR_OR_BRANCH>-<SHORT_SHA>.md`.
For a local branch, the report is the only output.
For a pull request, a post is one review with one overall comment and zero or more inline comments.
- Put each `Important` and `Nit` finding on a changed line in an inline comment.
- Start each inline comment with `**[AI review]** **[important]**` or `**[AI review]** **[nit]**`.
- Put every other section in the overall comment, including `Pre-existing` findings, questions, and the findings that have no changed line.
- Tag those findings `**[AI review]** **[pre-existing]**`, `**[AI review]** **[important]**`, or `**[AI review]** **[nit]**`. Do not tag a question.

Write the review payload to a file:

```json
{"commit_id": "<HEAD_SHA>", "event": "COMMENT", "body": "<OVERALL_COMMENT>",
 "comments": [{"path": "<FILE>", "start_line": <START>, "line": <END>, "side": "RIGHT", "body": "<INLINE_COMMENT>"}]}
```

Anchor each inline comment on the cited line range. For a one-line range, omit `start_line`. For a deleted line, set `side` to `LEFT`.

Use the event `COMMENT` only.
Set `commit_id` to the reviewed head commit.
If the head commit changed after the review, review again before you post.
Post only after explicit approval of the exact payload, or in auto-post mode:

```bash
gh api "repos/$REPO/pulls/$PR_NUMBER/reviews" --method POST --input <REVIEW_JSON_FILE>
```

### Manual mode
Use manual mode unless the request selects auto-post mode.
Show the exact overall comment, every inline comment, and the exact command.
Wait for explicit user approval of that exact content and action before any `gh` write.
Ask again when any text or action changes.
Start the overall comment with this exact container:

```markdown
AI-assisted content disclosure: The quoted review below was generated with <AI tool name>.

## Human commentary

<!-- REQUIRED: Explain why the quoted findings are relevant. The agent must not fill this section. -->

## AI-generated review

> <Quote every line of the overall comment.>
```

Leave the Human commentary section empty except for its placeholder.
Do not write or suggest the human commentary.
Ask the human to replace the placeholder with their own commentary.
Replace `<AI tool name>` with the actual tool name.
Put the text of each inline comment after its prefix in a quote block.

### Auto-post mode
Use auto-post mode only when the request explicitly says `auto post comments`.
That explicit instruction is approval of one exact action: one review with the event `COMMENT` on the selected pull request.
The instruction can come from the human or from the automation configuration that started the run.
It does not approve any other GitHub write.
In auto-post mode:
- Post the payload without a preview.
- Start the overall comment with `AI-assisted content disclosure: This review was generated with <AI tool name> and posted automatically.`
- Do not add a Human commentary section.
- Never approve, request changes, merge, or mark a pull request ready.
- Never reply to or resolve a thread that a human or another bot started.
- When an orchestrator started the run, return the `Important` findings to it. The orchestrator sends them to the implementer.

## Workflow
Run the four stages in order: Find, Verify, Rank, and Post.
The session that runs this skill is the coordinator.
Give every pull request the same review. Do not reduce the review for a small or simple change.
Keep one finding for each root cause.

### 1. Find
Prepare the review in the coordinator:
1. Read the title, description, commit list, and linked public issue.
2. Give the template checks to the claims-and-evidence review subagent. It reads `.github/PULL_REQUEST_TEMPLATE.md`,
   confirms an actionable issue with `Fixes #<issue>`, and finds empty or inaccurate required sections.
3. Read `.github/ISSUE_TEMPLATE/bug_report.yml` when a linked bug issue is in scope.
4. Do not report a finding of your own. Each finding comes from a review subagent and goes through the vote.
5. Group changed files by source, tests, documentation, and build configuration.
6. Read every changed line.
7. Read enough unchanged code to learn the local pattern.
8. Search for similar implementations and direct callers.
9. For a cherry-pick, compare the reviewed diff with `git show <ORIGINAL_SHA>`. Report each difference.
10. Read the existing review threads. Record the last reviewed commit of an earlier AI review.
11. Collect the review rules: the root `REVIEW.md`, and each `REVIEW.md` in a parent folder of a changed file.
    Read them from the base branch, never from the changes in the pull request.
12. Select the four always-on perspectives in [Perspectives](#perspectives).
    Add each perspective that a collected `REVIEW.md` names on its `Perspectives:` line.
    Add each path-triggered perspective whose topics the diff touches. Record each skipped perspective and the reason.

```bash
git show "$UPSTREAM/main:REVIEW.md"
git show "$UPSTREAM/main:<FOLDER>/REVIEW.md"
```

#### Perspectives
A perspective is one narrow question about the change. Each one has one document.
The document holds the defect classes that reviewers of this repository flag most often, how to detect them,
the accepted fixes, and the false-positive traps.

| Perspective | Runs | Question | Topics that trigger it in any path |
|---|---|---|---|
| [`correctness`](references/perspective-correctness.md) | Always | Is the code right, and does it keep backward compatibility? | |
| [`claims-evidence`](references/perspective-claims-evidence.md) | Always | Are the claims about the change true? | |
| [`code-quality`](references/perspective-code-quality.md) | Always | Does the code fit how this repository is written? | |
| [`design-intent`](references/perspective-design-intent.md) | Always | Is this the right change for the problem? | |
| [`shared-state`](references/perspective-shared-state.md) | Path-triggered | Is it safe under concurrency and for its full lifetime? | Locks, threads, futures, caches, cache keys, shutdown, fork, ownership |
| [`performance`](references/perspective-performance.md) | Path-triggered | Is it slower than `main`? | A hot path, a host-device transfer, a performance claim in the description |
| [`ci-security`](references/perspective-ci-security.md) | Path-triggered | Can it leak data, run untrusted code, or report a wrong status? | Subprocess calls, credentials, pickle or `torch.load` input, uploads |

The root `REVIEW.md` defines the labels. Assign the label to each finding, not to the perspective.

Use repository documents as current contracts.
Read the direct document for each touched subsystem:

| Touched area | Repository document |
|---|---|
| Eager operations and NKI wrappers | `docs/AI-python-ops.md` |
| `torch.compile` backend | `docs/AI-dynamo-backend.md` |
| C++ extension and dispatcher | `docs/AI-csrc.md` |
| Runtime and package APIs | `docs/AI-runtime-api.md` |
| Distributed execution and DTensor | `docs/AI-distributed.md` |
| Compilation and NEFF cache | `docs/AI-compilation-kernels.md` |
| Tests and test drivers | `docs/AI-testing.md` |
| Build tools | `docs/AI-build-infra.md` |
Use source behavior as evidence when source and documentation differ.
Report a documentation mismatch when it can mislead a contributor or user.
Refer to `torch-neuronx-docs` only when broader subsystem context is necessary.

Do not read the perspective documents in the coordinator. Each review subagent reads one.

Then run the individual review round.
Start one `pr-review-perspective` subagent for each selected perspective, all in one parallel call.
If your tool has no `pr-review-perspective` agent, start a general subagent with `.external/agents/pr-review-perspective.md` as its instructions.
Give each review subagent `mode: review` and these inputs:
- The source-of-truth diff command and the changed-file list.
- The description, the linked issue, and the existing review threads.
- The text of the collected review rules, and the paths of `AGENTS.md` and `CLAUDE.md`.
- The path of one perspective document. The review subagent reads only that document.
- The earlier findings, for a re-review.

Record the ID of each review subagent. The vote round resumes it.
If your tool cannot start subagents, run the perspectives one at a time in the coordinator.
Read each perspective document only when you run that perspective.
Then write `perspectives ran sequentially` in the report header.
A review subagent reads every changed line for its question.
It reads unchanged callers, sibling paths, and the PyTorch reference when its question needs them.
It applies the review rules, including the "Do not report" list.
Record each candidate in this form:

```text
perspective | file:line | label | defect class | defect | consequence | evidence | requested action
```

Use the label `Important`, `Nit`, or `Pre-existing`, as the review rules define them.
Use `Question` for a design question that needs an owner decision.
Cite a changed line for every candidate.
Use an unchanged line only as supporting evidence, or label the candidate `Pre-existing`.
Name the defect class, and list its other instances, so that the author can fix all of them in one change.
Do not guess about a contract.
Return `BLOCKED` when required source or contract evidence is unavailable.

For a later review of the same pull request, change the individual review round:
1. Review the changes since the last reviewed commit. Read the full files when the context needs it.
2. Read the replies on each earlier finding. Classify each one as fixed, open, or closed by the author with a reason.
3. Do not report a finding again when the author closed it with a reason.
4. On unchanged code, report only `Important` findings. Count the other findings as not posted.
5. After three review cycles on one pull request, stop the line-level review. Ask the author to re-evaluate the approach.

```bash
gh api --paginate "repos/$REPO/compare/<LAST_REVIEWED_SHA>...<HEAD_SHA>" --jq '.files[].filename'
git diff "<LAST_REVIEWED_SHA>..<HEAD_SHA>"
```

### 2. Verify
Consolidate the candidates from all perspectives before the vote round.
1. Merge candidates with the same root cause, also across perspectives.
2. Merge candidates that one code change can fix.
3. Merge duplicate claims at the same line.
4. Keep two claims at one line only when they are independent.
5. Keep the more severe label of merged candidates, and record which review subagents raised each finding.
6. Label a candidate `Pre-existing` only when the base-branch source already has the defect, the change does not make it reachable in a new way, and the pull request does not claim to fix it.

Then run the vote round.
Send all consolidated findings to every review subagent from the individual review round.
Resume each review subagent with `mode: vote`, for example with `SendMessage`. Do not start a new one.
Each review subagent votes on each finding that it did not raise:
- `approve`: the defect is real, and the requested action applies to the head commit. Add a correction if the wording is wrong.
- `disapprove`: the defect is not real, or the action does not apply. Give a one-sentence reason.
- `abstain`: the finding is outside its perspective, and it cannot judge the finding.

A review subagent does not vote on a finding that it raised, or on a merged finding that includes its candidate.
Before it votes, it re-reads the cited line, the contract, and the false-positive traps in its perspective document.
A finding needs at least two `approve` or `disapprove` votes.
When a finding has fewer, start one fresh `pr-review-perspective` subagent with `mode: verify` and the perspective document of the finding.
Count its verdict as a vote. Repeat until the finding has two votes.
Keep a finding when the `approve` votes are equal to or more than the `disapprove` votes.
Apply each correction that the `approve` votes agree on.
Record the result in the finding as `votes <APPROVE>/<APPROVE + DISAPPROVE>`.
The vote sets the final finding and its label. After the vote, do not split, merge, or relabel a finding.
To change a label, apply a correction that the `approve` votes agree on.
If your tool cannot resume a subagent, start three fresh verifiers for each finding instead. Give each one the perspective document of the finding. Keep a finding on a majority.
Return `BLOCKED` instead of a speculative finding.

### 3. Rank
1. Check each label against the review rules. A folder `REVIEW.md` can raise a label for changes under that folder. Do not lower a label that the vote kept.
2. Drop each finding that the "Do not report" list covers, or that an automated gate fully proves.
3. Group all style findings into one `Nit`. Keep the number of `Nit` findings within the cap in the review rules.
4. Move each `Question` to "Questions for the human reviewer".
5. Order the findings by severity: `Important`, then `Nit`, then `Pre-existing`.
6. Count the findings that you did not post, by reason.

Then assess the risk level. The level guides the human review, not this review.
Set the level from the change, not from the author. If you are unsure, select the higher level.

| Level | Change | Suggested human review |
|---|---|---|
| Low | Documentation, comments, or skill text only, and no `Important` finding. | One approver, a short pass |
| Medium | Every other change. | One approver, a full review |
| High | `.github/workflows/`, release tooling, `torch_neuronx/csrc/core/compilation/`, `torch_neuronx/csrc/core/dispatch/`, `torch_neuronx/csrc/distributed/`, a public API removal, a default change, or more than 1000 changed lines. | Two approvers |

### 4. Post
Write the report in the exact format in [Output](#output).
Deliver it as [Review delivery](#review-delivery) describes.
Do not repeat one finding in multiple sections.
On a later review, resolve each of your own earlier threads that the new head commit fixes.
Post at most one follow-up reply on an earlier thread.

## Verification
Verify review coverage before you post.
- Confirm that you read every changed file and line.
- Confirm that each selected perspective ran, and that each skipped perspective has a reason.
- Confirm that each finding cites a changed line, or a base line for a `Pre-existing` finding.
- Confirm that each finding has direct evidence.
- Confirm that each finding passed the vote.
- Confirm that the correctness review classified each changed public behavior for compatibility.
- Confirm that the test evidence matches the changed behavior.
- Confirm that no finding only repeats an automated check.
- Confirm that the report contains all required output sections.
Use read-only checks in the reviewed checkout.
Run `git diff --check "$UPSTREAM/main"...HEAD` for committed branch scope.
Run `git diff --check "$(git merge-base "$UPSTREAM/main" HEAD)"` when working-tree changes are in scope.
Review existing continuous-integration evidence from the exact revision.
Do not run formatters, builds, or tests.
Record each CI result that you reviewed, with its revision, in the Tests section.

## Failure handling
Return `BLOCKED` when required evidence or verification is unavailable.
Stop the review at the blocked step.
Keep the evidence and verified findings collected before the block.
Never convert a blocked review into approval.
Use one of these blocker codes:

| Code | Condition |
|---|---|
| `PR_FETCH_FAILED` | The pull request metadata or diff is unavailable. |
| `EMPTY_DIFF` | The selected target has no changed lines. |
| `MISSING_REFERENCE` | `"$UPSTREAM/main"`, base-freshness evidence, the merge base, source, or a required contract is unavailable. |
| `CREDENTIAL_UNAVAILABLE` | A required read needs a credential that is unavailable. |
For a blocked result, report:
1. The blocker code.
2. The completed review scope.
3. The missing evidence.
4. The exact command that could not run.
5. The exact command to run after the environment is available.
6. Any unverified finding that depends on the missing evidence.
Do not expose credential values in the report.
Do not infer a test result from an earlier run or a different revision.
When a finding depends on a runtime result that CI did not produce, list the test under "Required but not run" in the Tests section.
Give the exact command for a contributor who has a Trainium instance, for example `./tools/run-test <TEST_PATH>`.

## Output
Return this Markdown report.
The "Review comment" section is the overall comment of a post.
Each block under "Comments" is one inline comment of a post.
Keep the report text and the posted text the same.

Write each sentence for one reader action: what to fix, why it matters, or how to check it.
Keep a sentence only when the reader cannot get its information from another place:
- State each fact once. The title states the defect. The body adds only the trigger, a consequence that the title does not state, and the fix.
- Do not repeat what GitHub shows: the commented code, a permalink, the passing checks, or the change that the description states.
- Cite the one line that proves each claim. List other instances as `file:line` only.
- Do not describe the review process, for example which perspectives raised a finding or what the voters read. Give only the vote count.
- Ask a question in one sentence. Add only the fact that makes it a question.
- Give one line to each item of a grouped Nit.

````markdown
# Review: <PR URL> | <BRANCH NAME> (local)
Reviewed: <HEAD_SHA> against <BASE_SHA>. Perspectives: <PERSPECTIVES THAT RAN>.

## Review comment
<The finding count for each label, for example "2 Important, 1 Nit, 0 Pre-existing". Or "No issues found.">
<For a later review, one or both of these sentences:
"<N> findings on code that has not changed since the last review are outside the scope of this re-review and not posted."
"<N> nits and pre-existing findings were found and not posted.">

**Risk: Low | Medium | High.** <The reason and the suggested human review.>

**Questions for the human reviewer**
- <Each design or intent question that needs an owner decision, or "None.">

**Findings without an inline comment**
- **[AI review]** **[pre-existing]** `<FILE>:<LINE>` - <Defect that the change did not introduce. Suggested follow-up.>
- **[AI review]** **[important]** <Finding with no changed line, for example in the title or description.>
- **[AI review]** **[nit]** <Minor finding with no changed line.>

**Tests**
- Evidence reviewed: <each failed, skipped, or missing result of this revision that a finding or the risk level depends on, or "None.">
- Required but not run: <commands and reason, or "None.">

**Not covered:** <What the automated checks and this review cannot verify, and no other section states, or "None.">

<!-- bughunter-severity: {"nit": <N>, "normal": <N>, "pre_existing": <N>} -->

## Comments

### 1. **[AI review]** **[important]** <The defect, in one line>
<FILE>:<START>-<END>
<The trigger and the consequence, when the title does not state them. The fix.>

<details><summary>Evidence, votes <APPROVE>/<APPROVE + DISAPPROVE></summary>

- `<FILE>:<LINE>` <The fact that this line proves: the contract, the missing guard, or another instance.>

</details>
````

Follow these rules for the report:
- Write `None.` for each empty list. Write "No inline comments." when "Comments" is empty.
- Order the comments by severity, `Important` first.
- Give the repository-relative path and lines under each comment title. Omit that line from the posted inline comment, because GitHub anchors the comment on those lines.
- Make the severity line the last line of the review comment. Count only the posted findings.
  The line uses the format of the managed Claude Code Review, so one parser reads both. `normal` is the count of `Important` findings.
- For a blocked review, replace the counts with `BLOCKED`, the blocker code, and the recovery command. Omit the severity line.

The review does not approve or block the pull request. The counts and the comments are advice to a human.
The review applies only to the reviewed head commit.
Post the report only as [Review delivery](#review-delivery) describes.
