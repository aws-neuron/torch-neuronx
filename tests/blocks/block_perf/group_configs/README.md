# Block Perf Group Configs

## Golden Model

Each test has separate MFU seeds for its platform and execution mode. The `mfu` map applies to streams. The `mfu_hostcc` map applies to HostCC. Each calibrated entry contains `baseline`, `baseline_date`, `threshold`, and `tolerance_percent`.

Streams MFU uses the third-fastest measured iteration. HostCC MFU uses the median of all measured iterations. The standard configuration uses 20 warmup iterations and 20 measured iterations. At least five measured iterations are required. `median_time_ms` remains a diagnostic for the full sample; `mfu_time_ms` records the time used for MFU. Previous median-based streams MFU values are not directly comparable. Each result records its `mfu_statistic`.

Each threshold equals `baseline * (1 - tolerance_percent / 100)`, rounded to two decimals. A promotion updates the baseline and threshold automatically while preserving the tolerance. For example, baseline 11.61 with 2% tolerance gives threshold 11.38. Tolerances differ because measured variation differs by model, platform, and mode. A promotion does not require manual tolerance changes. Changes to the benchmark or its variation require a separate calibration review.

### Current seeds

The seeds dated 2026-10-27 use main-branch nightly and Dependency Guard measurements from October 1 through October 27. Each variant starts from the first-week median of presumed-healthy nightly first attempts. A chronological replay then applies the five-qualifying-nightlies promotion rule described below. The final promoted baseline becomes the checked-in seed. Platforms and modes remain separate throughout calibration.

The final tolerances use the full calibration history, including observed retry pairs. Known regression episodes are excluded from the healthy reference set and used to check detection. Missing retries remain unknown. This historical fit does not guarantee future pass rates. [PR #2596](https://github.com/aws-neuron/private-torch-neuronx/pull/2596) records the calibration method, evidence summary, and source-run references. The model JSON files contain the current seed values; the README does not duplicate them.

## Persistent Refresh

PR and Dependency Guard jobs read the cache. The canonical nightly can write it. The workflow checks its caller, branch, and refresh input. Public release and contribute nightlies also require `CI_CACHE_REFRESH_ENABLED`. The refresh path requires a threshold multiplier of 1.0.

- A cold or changed seed starts with an empty history. The seed does not count as an observation.
- A first-attempt pass appends its MFU, rounded to two decimals, to the last-five history.
- All five observations must meet or exceed the current baseline before promotion to their median.
- The baseline never decreases. The history remains a rolling window after promotion.
- A failed first attempt clears that test's history. A passing retry still passes the test, but cannot promote its golden.
- The writer persists these resets even when every first attempt fails. Other tests retain their own baselines.
- Recorded workflow run IDs persist with the cache. A repeated ID does not append another observation, even after an intervening run.
- Each write refreshes the seven-day cache TTL, even without a promotion.

One retry remains available for an MFU failure. It waits 60 seconds and preserves the first result as `<test>.attempt1.json`.

Cache objects use `block-perf-goldens/v2/<platform>/<group>.json`. HostCC objects use `block-perf-goldens/v2/hostcc/<platform>/<group>.json`. Both use payload schema v3. Old `v1` readers and writers remain isolated from this measurement. The first eligible nightly creates missing `v2` objects from the new seeds.

A missing or expired object falls back to the checked-in seed. An unreadable or invalid existing object also falls back, but cannot be overwritten. Failed writes emit a warning. If a job never reaches refresh, or a reset cannot be written, the cache cannot record that missing observation. The next reader can retain the earlier history. The consecutive-observation rule therefore applies to successfully recorded outcomes, not every scheduled workflow.

Each test has a seed digest for its benchmark configuration and active platform golden. A changed digest resets only that test to its seed. Keep the namespace separate when changing the measurement definition, even if a seed value happens to stay equal.

## Updating Checked-In Seeds

Collect repeated results on the target platform with the standard warmup and measurement counts. Retain the config, source commit, image, and dependency versions. Separate known regression episodes from the healthy calibration sample. Validate candidate seeds and tolerances on subsequent observations before deployment.

Use `--skip-mfu-threshold` for an explicit capture. It cannot be combined with persistent refresh. For HostCC captures, set `TORCH_NEURONX_ENABLE_STREAMS=1` and `TORCH_NEURONX_ENABLE_HOST_CC=1`.

Update the baseline, threshold, `tolerance_percent`, and calibration date together. The threshold must equal the baseline times `(1 - tolerance_percent / 100)`, rounded to two decimals. The store retains this exact tolerance after each promotion. A single fast observation is not a suitable seed. Do not mix platforms or timing definitions. The model JSON files contain the current seeds and thresholds. The skipped GPT-OSS TP4 compile case remains skipped and is not calibrated here.

## Config Structure

Eager and compile tests for each model are co-located in one JSON file:

- `qwen3.json`: all active Qwen3 eager and compile tests
- `gpt_oss.json`: all GPT-OSS eager and compile tests, including the intentionally skipped TP4 compile case
- `infra.json`: single-core eager and compile tests plus collective benchmarks; these are correctness/performance runs without MFU gates
- `nanochat.json`: the nanochat d24 pretrain test, with a step-time gate and no MFU gate (see below)

`groups.json` lists the groups that the block perf workflow runs. Each entry has the group `id`, the
`display_name` of its job, its `config`, its `platforms` (`trn2`, `trn3pds-b1`), the caller `suites` that run it
(`pr` for pull request checks, `full` for Nightly, Dependency Guard and SDK release) and `both_modes` (true runs
streams=1/HostCC=0, then the `host_cc` entries at streams=1/HostCC=1). The plan job of the workflow runs
`plan_groups.py` to select the groups of the caller suite and the platforms of the run. A platform runs only when
the caller selects it. To add a group, add its config file and its `groups.json` entry. To skip a group without a
code change, add its ID to the comma-separated repository variable `BLOCK_PERF_DISABLED_GROUPS`.

Tests with `exec_mode: compile` wrap the block in `torch.compile(backend="neuron")`; the first warmup run absorbs compile cost. Tests without `exec_mode`, or with `exec_mode: eager`, use standard eager execution.

The reusable block workflow runs model groups at streams=1/HostCC=0, then repeats entries marked `host_cc: true` at streams=1/HostCC=1 on the same node. Those entries use FSDPv2. Both passes run for every caller, including pull requests, nightly, dependency guard, and SDK release. The infra group runs once at streams=1/HostCC=0 because it has no FSDPv2 entries. CI sets the baseline flags explicitly; the package default is unchanged by this PR.

Each mode has separate output and compiler-cache directories. Cache paths, including persistent cache URLs, have a `streams` or `hostcc` suffix. With MFU enforcement enabled, both passes check their own goldens. Only eligible canonical nightlies can refresh goldens under the caller, branch, and opt-in guards described above. Other callers have read-only access.

The workflow passes `--both-modes` for model groups and does not enable `--hostcc-advisory`. Failures from either pass fail the group. Each pass prints its status. The runner writes `block-perf-status.json` under the output directory after each child exits. This receipt records each mode's status, exit code, and whether its failure is advisory. A parent `KeyboardInterrupt` also writes the receipt before it propagates. Unstarted modes have status `not-run`.

## HostCC MFU enforcement

All configured HostCC MFU gates are enforced on both platforms. There are no `mfu_hostcc_advisory` entries in the model configs. An MFU miss gets one retry; a second miss fails the group. Execution errors, timeouts, and signals remain failures. Each mode writes `mfu-status.json` with the actual results and attempt measurements.

The runner retains two optional advisory overrides. The whole-pass `--hostcc-advisory` flag requires `--both-modes` and treats a positive HostCC child exit code as advisory. Streams failures, interrupted children, and parent launch errors stay strict. The per-test `mfu_hostcc_advisory` map applies only to a completed MFU failure after retry. Execution errors, timeouts, and signals stay strict with the per-test map. CI does not enable either override.

Each recorded nightly clears the history of tests selected by the per-test advisory map, so those tests cannot promote goldens. A changed seed invalidates that test's cached golden and history; removing an advisory entry alone preserves compatible cached state. Promotion requires five consecutive qualifying nightly first attempts.

## nanochat Pretrain Step-Time Gate

`nanochat.json` has one test, `nanochat-d24-pretrain`, with the `nanochat` runner. The test trains the nanochat
d24 model for 100 optimizer steps on 64 LNC2 ranks of one TRN2 node. It uses the pretrain recipe of
`runs/speedrun_trn.sh` on the `optimized_b` branch of the
[nanochat fork](https://github.com/aws-neuron/nanochat-contribution-fork): BF16, micro-batch 2 with 4
gradient accumulation steps, sequence length 2048 and no activation checkpointing. One step is one optimizer step
(4 micro-batches). The `env` map holds the recipe environment.

- The runner exports `nanochat_ref` (default `origin/optimized_b`) from the image clone at `/opt/nanochat` with
  `git archive`. The test follows the branch head at the image build time. The log and the result JSON record the SHA.
  Set `NANOCHAT_CLONE_DIR` to use a different clone.
- `nanochat_pretrain.py` builds the model, the optimizer and the per-Block compile with the nanochat code. Each rank
  trains on fixed, seeded batches of random tokens (one for each micro-batch), so the test needs no dataset,
  tokenizer or network. It does not run `scripts/base_train.py`, because that script needs packages and files that
  the CI image does not have (see the `nanochat_pretrain.py` docstring).
- The gate is the median step time over the steps from `measure_from` to `steps`. The test fails when the median is
  more than `step_time.<platform>.threshold_ms`, when a loss is not finite, when the last loss is not less than
  the first loss, or when the Neuron compile backend compiles a graph after step `measure_from - 1`. The result JSON
  records step 0 (the cold compile) and the number of compiled graphs separately. The MFU in the log is for
  information only. A failed step-time gate runs one more time after 60 seconds, as a failed MFU gate does.
  The first result is kept as `nanochat-d24-pretrain.attempt1.json`. `mfu-status.json` records the step time and
  the limit of each attempt.
- In `groups.json`, the group runs only on TRN2, only in the `full` suite (Nightly and Dependency Guard), and only
  once, at streams=1/HostCC=0 (`both_modes` is false). Pull requests do not run it. To skip it, add
  `nanochat-group` to the repository variable `BLOCK_PERF_DISABLED_GROUPS`.
- The persistent MFU goldens and the five-qualifying-nightlies promotion do not apply to this test. The checked-in
  `step_time` value is the only gate. A change to it needs a new capture (see below).
- `--skip-mfu-threshold` also skips the step-time gate. A `--mfu-threshold-multiplier` below 1.0 divides
  `threshold_ms`, so it also loosens this gate.

| Field | Purpose |
|-------|---------|
| `step_time.<platform>.baseline_ms` | Median step time of the capture runs |
| `step_time.<platform>.threshold_ms` | Gate value passed to `--max-step-ms` |
| `step_time.<platform>.baseline_date` | Capture date in `YYYY-MM-DD` format |

To capture the baseline, run the group three or more times on an idle TRN2 node with the CI environment:

```bash
TORCH_NEURONX_ENABLE_STREAMS=1 TORCH_NEURONX_ENABLE_HOST_CC=0 \
TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1 \
python tests/blocks/block_perf/run_group.py \
  --config tests/blocks/block_perf/group_configs/nanochat.json --platform trn2 --skip-mfu-threshold
```

Set `baseline_ms` to the median of the run medians in `outputs/nanochat-d24-pretrain.json`. Set `threshold_ms` to
`baseline_ms` multiplied by 1 plus the tolerance. Record the nanochat SHA and the image in the PR description.

The current TRN2 baseline is 1413.6 ms with a 5% tolerance (threshold 1484.3 ms). It was captured on 2026-10-28
with nanochat 875c922, torch-neuronx 2.14.3.0.2215, neuronx-cc 2.0.420725 and nki 0.8.0b1. The test follows the
branch head, so capture the baseline again when a change on `optimized_b` changes the step time.
