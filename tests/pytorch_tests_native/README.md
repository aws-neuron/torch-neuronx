# PyTorch Native Enablement

Run upstream PyTorch tests directly on Neuron — no wrappers, no JSON specs, no dynamic class generation. Tests are cloned from PyTorch, patched minimally for backend registration, and executed with pytest.

## Architecture

```
tests/pytorch_tests_native/
├── conftest.py                 # Overlay setup + skip/xfail hook + test duration
├── neuron_test_registry.py     # Single source of truth for skip/xfail
├── clone_tests.py              # Clone upstream tests (TODO: migrate)
├── torch/testing/_internal/    # Testing library overlay (cloned)
└── test/                       # Upstream PyTorch tests (cloned)
    └── distributed/
        └── _composable/fsdp/   # FSDP v2 tests
```

## Setup

Clone PyTorch tests from our pytorch fork. You might need access to this.

Then run the clone script which clones the testing module and the tests to the Eager package

```sh
git clone git@github.com:amazon-contributing/upstream-to-pytorch.git
python tests/pytorch_tests_native/clone_device_agnostic_tests.py --source-repo ../upstream-to-pytorch
```

Install the nightly and reinstall TorchNeuronEager:

```sh
# If you want to install another version replace the /cpu with what you want
# Ex: https://download.pytorch.org/whl/nightly/cu126

uv pip install -e .[dev] && \
uv pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu126 --reinstall-package torch
./tools/build
```

`uv pip list | grep torch` should show something like this, the version will differ `torch==2.12.0.dev202604+cu126`

## Running Tests

Ensure you have the right setup and try running one of the DDP tests

```sh
# Run pytorch test files directly
pytest tests/pytorch_tests_native/test/distributed/algorithms/ddp_comm_hooks/test_ddp_hooks.py::DistributedDataParallelCommHookTest::test_ddp_comm_hook_allreduce_hook -v -rs
```

Use `-rs` to show skip reasons in the summary. Use `-rx` to show xfail reasons.

## Internal FSDPv2 HostCC coverage

Internal test runs include one `dist-fsdp2-collective-overlap` node alongside normal coverage. This applies to PR checks, nightly, release, dependency guard, and manual unit tests. The node follows the existing merge-queue no-op setting. Normal coverage keeps its existing matrix and package default (streams=1/HostCC=0). Redundant legacy 0/0 passes are removed; tests that explicitly exercise the streams-disabled contract keep their own mode setup.

The node uses the shared Python runner with `--node dist-fsdp2-collective-overlap`. Its entries in `internal_test_distribution_config.json` set `execution_config` to `hostcc`. The runner uses the same mode implementation as upstream tests: streams=1/HostCC=1 with separate temporary compilation caches. The first pass selects the copy, packing, and optimizer primitives used by local FSDPv2 tests. This pass uses eight workers with the existing per-worker core isolation. Retries follow the shared runner's worker limit. Each pytest pass has its own report and retry cache. Persistent NEFF caching is disabled for this node.

The same node then runs four process-group stream tests. Each test launches two ranks with `torchrun` and reports one result through pytest. A failure on either rank fails that result. Child pytest processes do not write shared reports or retry caches. This pass has its own report and retry cache, and uses no additional nodes.

The final pass runs the three local FSDPv2 auto-compile tests at LNC=1 with one worker. Their eight-rank HostCC topology is supported at LNC=1; Trn2 LNC=2 keeps its unsupported-topology skip. All three passes run sequentially on the same node. The separate 64-rank multistream test keeps its existing placement.

The HostCC node uses the normal failure policy. Test, setup, and report failures fail the job and workflow.

## Persistent NEFF cache (CI)

NEFF compilation dominates the upstream suite wall-clock (a cold `test_ops`
shard recompiles ~27K NEFFs, ~50 min). The internal-compute fleet offers a
repo-scoped persistent cache for GitHub workloads, backed by S3: the runner
hydrates it to local NVMe so runs reuse compiled NEFFs instead of recompiling
from cold. It is fail-open: a missing label, missing env, or S3 error degrades
to a cold local compile and never blocks the run. The whole feature lives in
`runner/persistent_cache.py` (`PersistentNeffCache`); the runner just
instantiates it.

**How access works.** A job that carries the persistent-storage label
`neuron.internal_compute.persistent-storage:read` (or `:write`), alongside the
existing `neuron.internal_compute` label, gets the storage bucket and key-prefix
env vars injected into the pod (their names are the `STORAGE_BUCKET_ENV` /
`STORAGE_PREFIX_ENV` constants in `runner/persistent_cache.py`), pointing at this
repo's isolated cache. `read` grants read; `write` grants read + write.
`_reusable-upstream-tests.yml` adds this label automatically from the workflow inputs
(`:write` when the run uploads, else `:read`). Cache entries auto-expire after 7
days, so treat it as a reconstructible cache, not a source of truth.

`run_upstream_tests.py` flags:

| Flag | Effect |
|------|--------|
| `--download-neff-cache` | Before the run, download the NEFF cache to `/tmp/neff_cache` and enable HLO-derived NEFF keying (`TORCH_NEURONX_NEFF_KEY_FROM_HLO=1`), so NEFFs are reused whenever the lowered HLO is unchanged regardless of commit. |
| `--refresh-neff-cache` | After the run, upload the local cache back. Only effective with `--download-neff-cache`, the `:write` label, AND the `main` branch (enforced in the runner). |

Within the storage prefix the layout is keyed on compiler version and job name
(Hive-partitioned), so a `neuronx-cc` bump invalidates the cache automatically
and each shard owns its own prefix:

```
<storage-prefix>/version=<compiler>/<job_name>/neff_cache/
```

Standalone NKL adds `nki-library=<version>/nki-library-private=<version>/` before `<job_name>`. Both installed versions participate in the key. An NKL upgrade therefore cannot reuse a bundled or older standalone library's NEFFs.

`<job_name>` is derived internally from the run's items + shard (the same stem
used for report artifacts), so it is unique per matrix node across the full
suite (no need to thread it in from the workflow). Nightly, Dependency Guard,
and Merge Queue use the same shard names. Each workflow can reuse the cache.

**Who reads vs writes.** Reads are on by default (`download-neff-cache: true`),
so the merge-queue gate and dependency-guard hydrate the seeded cache with no
extra config. Main Nightly and main Dependency Guard set
`refresh-neff-cache: true`. The runner permits uploads only from `main`.
PR and Merge Queue runs only read the shared cache.

Each job drops a `cache_metrics.json` sidecar (download/upload bytes + seconds,
NEFF count before/after, `persistent_cache_present`) that the aggregator folds
into the `cache_metrics` parquet table; `persistent_cache_present` is also
stamped onto `run_metrics`.

To bring up or verify S3 access on a small subset, dispatch
`manual-upstream-tests.yml` with `download-neff-cache: true`. Manual runs read
the cache but never upload. Main Nightly and main Dependency Guard seed it.

## Skip/Xfail Registry

`neuron_test_registry.py` is the single source of truth for all tests that need to be skipped or xfailed on Neuron. Applied automatically via `conftest.py` — no upstream patches needed.

### How it works

Each entry is a `SkipGroup` tied to one root cause. When the root cause is fixed, delete the entire group and all its tests are re-enabled.

```python
SkipGroup(
    reason="NCCL log comparison does not apply to Neuron",
    tests=["test_fully_shard_force_sum_both_reductions"],  # exact component match in nodeid
    patterns=["*nccl*"],                                     # glob against any nodeid component
    folders=["inductor/"],                                   # skip entire directory
)
```

Three granularity levels:
- **folders** — skip all tests under a directory (e.g., `"distributed/"`)
- **tests** — exact component match against the nodeid. The nodeid is split by `::` and `/` into components, and entries are matched as contiguous subsequences. This means you can target at any specificity:
  - `"test_coo"` — a single test function (across all files/classes)
  - `"TestSparse"` — an entire class (across all files)
  - `"test_sparse.py"` — an entire file
  - `"test_sparse.py::TestSparse"` — a class in a specific file
  - `"TestSparse::test_coo"` — a test in a specific class
  - `"test_sparse.py::TestSparse::test_coo"` — fully qualified
  - `"distributed::test_comm.py::TestComm"` — a class in a specific folder/file

  Partial prefixes never match: `"test_add"` won't match `"test_add_scalar"`.
- **patterns** — glob patterns matched against class and test name only (the `::` separated parts of the nodeid, excluding the file path). E.g., `"*WithLocalTensor"` matches a class, `"*nccl*"` matches a test method containing "nccl".

### Reason naming convention

Use a short, standardized label that describes the **capability gap**, not the symptom:

| Reason | What it covers |
|--------|---------------|
| `"Contiguous tensor required"` | Ops that fail because Neuron only supports contiguous tensors |
| `"Complex dtypes not supported"` | Tests using complex64/complex128 |
| `"Sparse ops not implemented"` | COO, CSR, semi-structured sparse |
| `"Float64 precision required"` | Tests that need true float64 (not just gradcheck tolerance) |
| `"FFT ops not implemented"` | torch.fft.* family |
| `"CUDA-specific feature"` | cudagraphs, NCCL, cuda streams |
| `"Op not implemented: <op_name>"` | Single missing aten op (use sparingly — group when possible) |
| `"Gradcheck float32 tolerance"` | Gradcheck failures from float64→float32 autocast |

### Rules

1. **Group by root cause, not by test file.** A `SkipGroup` for "Complex dtypes not supported" should contain tests from `test_ops.py`, `test_linalg.py`, `test_fft.py`, etc. — wherever complex tests live.
2. **One fix = one group deleted.** If fixing contiguous tensor support wouldn't also fix complex dtype tests, they belong in separate groups.
3. **Don't duplicate.** A test should appear in at most one group. The first matching group wins (skips checked before xfails).
4. **Prefer patterns over listing individual tests.** `"*_neuron_complex*"` is better than listing 200 test IDs — unless the pattern would over-match.
5. **Use xfail (not skip) when the test runs but gives wrong results.** Skip = crashes/hangs/missing feature. Xfail = runs but fails with known wrong output.

### Adding entries

Add a `SkipGroup` to `SKIP_GROUPS` (test can't run at all) or `XFAIL_GROUPS` (test runs but produces wrong results):

```python
SkipGroup(
    reason="Brief description of root cause",
    tests=["test_something", "test_another"],
)
```

## Design Principles

1. **No upstream modifications** — all customization via overlay, conftest hooks, and registry
2. **Root-cause grouping** — every skip/xfail is tied to a reason; fix the cause, delete the group
3. **Generic PrivateUse1** — solutions work for any PrivateUse1 backend, not Neuron-hardcoded
4. **100% categorized** — every test is passing, skipped-with-reason, or xfailed-with-root-cause


## HostCC FSDPv2 coverage

Every caller of the reusable upstream workflow includes HostCC coverage through the normal distribution config. This includes nightly, release, dependency guard, manual runs, and PR workflows that select the relevant upstream suites. Label selection still applies. For a manual nightly run, clear `upstream_smoke_only` to include the FSDPv2 node. The smoke configuration does not contain it. HostCC failures fail the job and count toward the existing aggregate gate. Their `soft_fail` value stays false, so aggregation retains their results. Existing soft-fail suites retain their policy.

The HostCC entry lists native FSDPv2, checkpoint, DTensor, and composability selectors in `upstream_pytorch_test_distribution_config.json`. It adds one node, `distributed-fsdp-v2-collective-overlap`. Existing nodes keep their selectors and run at streams=1/HostCC=0. The workflow selects this mode explicitly for every non-HostCC node. This change does not change the package default. Pass `--execution-config hostcc` to `runner/run_upstream_tests.py` for flags `1/1`. Both upstream item runs and internal `--node` runs use this option. The optional `--execution-config streams` sets `1/0`. Omit the option to inherit the environment.

HostCC report and artifact names contain `-collective-overlap`. Canonical pytest IDs stay unchanged for selection, skips, and retries. Each HostCC invocation uses temporary HLO, NEFF, local NEFF, NKI trace, NKI compile, compiler, and Inductor caches. Both upstream and internal runs use these paths from the shared runner. Pytest retry state is separate for each report. These caches last through retries and persistent NEFF upload, then are removed. Persistent NEFF keys use the report name or internal node ID. Default cache paths stay unchanged.

The summary shows each suite by its artifact label, including suites with only skipped tests. CSV and Parquet exports include `artifact_label`. Aggregation keeps retries within their suite and removes duplicate artifact copies. Parquet uses `distributed-collective-overlap` for upstream HostCC results and keeps `distributed` for default results. Legacy labels ending in `-hostcc` use the same overlap component. The `overall` component counts each result once.

Existing native CPU-collective skips still apply to unshard-before-lazy-init and one-dimensional and two-dimensional process-group initialization tests. Selection does not establish executed coverage for these cases. No deprecated wrapper adaptation is added. Trn2 HostCC skips at LNC=2 retain the known eight-core routing exclusions. The HostCC-only state-dict xfail retains the known aliased-buffer plan issue on Trn2 and Trn3 at LNC=2.
