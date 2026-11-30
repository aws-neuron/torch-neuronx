# Environment Variables

This document provides an overview of the different environment variables available to configure `torch_neuronx` behavior.

## `neuron` backend for `torch.compile`

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_DEBUG_DIR` | str | `/tmp/neuron_backend` | Directory where compilation artifacts (FX graphs, StableHLO IR, NEFF files) are saved. |
| `TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS` | bool | `False` | When `1`, writes the debug dumps of each compilation (FX graphs, Torch IR, StableHLO) and keeps them and the compiler work directory after execution. Useful for debugging via IR inspection. When unset, no debug dumps are written. |
| `TORCH_NEURONX_DUMP_PASS_FX` | bool | `False` | With `TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS=1`, also save the FX graph after each post-AOT FX pass (`transformed_fx/*.pass_<n>_<name>.fx.txt`). Each one is a `print_readable` of the whole graph, so for a large model they add tens of seconds to every compile. The graph before and after the passes is saved without it. |
| `TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION` | bool | `True` | When `1`, disables CPU fallback on Neuron execution failure. Fails fast instead. |
| `TORCH_NEURONX_COMPLEX_DECOMPOSE` | bool | PyTorch >=2.13: `True`; older: `False` | Enables framework decomposition of complex operations before lowering. Set to `0` to use native lowering or fallback. |
| `TORCH_NEURONX_RETAIN_DEVICE_MODE` | bool | `False` | When `1`, each compiled output goes to the device that the trace gives it, instead of the Neuron device. A CPU input or an explicit `device="cpu"` gives a CPU output. |
| `TORCH_NEURONX_DYNAMO_DISABLE_CPU_AUTOCOPY` | bool | `False` | When `1`, raises error if CPU tensors are passed as inputs instead of auto-copying to Neuron. |
| `TORCH_NEURONX_COMPILE_ONLY` | bool | `False` | When `1`, compile to NEFF without device execution. Ops compile but never run; `nrt_init` failure is non-fatal. Also set by `torch_neuronx.compiler.compile_only()`. |
| `NEURON_PLATFORM_TARGET_OVERRIDE` | str | (query live instance) | Target platform (e.g. `trn2`, `trn3`) for cross-compilation on a device-less host. Also set via `CompileOptions(target=...)`. |
| `TORCH_NEURONX_ATEN_HIERARCHY` | bool | `False` | When `1`, appends aten op hierarchy metadata to the graph for hierarchy based micro-modules flow compilation. |
| `TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH` | bool | `False` | When `1`, imports the body of each `torch.compiler.nested_compile_region` at each call site, and its ops get the module hierarchy of that call site. This gives the same graph as without the region. By default the body is one private function, with a `func.call` at each call site. Then only the FX passes that change single nodes run on the body (flex attention, bool scalars, row scatter_add, index indices, DTensor redistribute, collectives); the vocab sharding SPMD passes do not. |
| `TORCH_NEURONX_DYNAMO_TENSOR_DUMPS` | str | `""` | Configures input/output tensor dumping during execution. Format: semicolon-delimited `key=value` pairs. Keys: `inputs`, `outputs`. Values: `all` (dump for all ranks) or comma-separated rank ints. Example: `inputs=all;outputs=0,1`. |
| `TORCH_NEURONX_SLICE_SCATTER_PAD_SELECT_MAX_BYTES` | int | `1048576` (1 MB) | Largest destination size (bytes) for which `aten.slice_scatter` lowers to a zero-padded copy and a select. A larger destination keeps the `stablehlo.scatter` lowering, whose cost scales with the written span. Set to `0` to always keep the scatter. A destination with a symbolic size always keeps the scatter. |
| `TORCH_NEURONX_FLEX_NKI_COMPILE_BUDGET_S` | float | `250` | Largest estimated NKI compile time, in seconds, accepted for a flex attention kernel. `FlexAttentionNKILowering` estimates each `flex_attention` operator, forward and backward, logs the estimate at `INFO`, and leaves the operator for `FlexAttentionLegalization` to decompose when the estimate exceeds the budget. The budget bounds compile time only, so shapes whose NKI kernel is much faster at run time are skipped too. Set `0` or a negative value to always compile the NKI kernel. |
| `TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY` | int | token count / 32, at most `max(token count / 128, 512)`, at least `2` | Sets the size of the document table (the `cu_seqlens` entries) for a `flex_attention` call with a document mask on the varlen kernels. The token count is the batch size times the sequence length. With `TORCH_NEURONX_FLEX_VARLEN_FAST_PATH=0` the default is `max(2, token count / 128)`. A call can have at most this value minus 1 documents. In a compiled graph, a call with more documents returns NaN output and gradients. In eager mode, such a call runs the default `flex_attention` path. A larger value adds time to every call. Increase it for data with a short mean document length, for example packed chat or SFT samples. Set `0` to use the default. |
| `TORCH_NEURONX_FLEX_VARLEN_FAST_PATH` | bool | `True` | When `0`, `flex_attention` and `varlen_attn` take the earlier kernels and routes, without the fast path: a compiled graph of one `flex_attention` call compiles instead of running on the eager kernels, eager calls choose their kernels as before the fast path, the document capacity is token count / 128, the varlen and packed flash forwards scale the scores and fold the scale into Q as before the fast path, a compiled varlen call runs on the nkilib kernels, and eager varlen `cu_seq` tensors are not padded to a sequence bucket. `varlen_attn` with `num_splits=1` or a causal sliding window still runs, and a compiled `mask_mod` that reads its batch or head index still goes to the ATen ops. Set it before the first attention call. |
| `TORCH_NEURONX_DEVICE_SORT` | bool | `True` | When `1`, under `torch.compile`, `torch.sort` and `torch.argsort` of one row of 1024 or more elements, and `torch.topk` of one row that the compiler TopK cannot compile (or of 16384 or more elements with k >= 64), lower to an NKI bitonic sort. Eager `torch.topk` uses it for a float row that the compiler TopK cannot compile. int32 and int64 calls use it at every size it serves, also with more than one row, because the compiler TopK rounds integers to fp32. It serves up to 2^19 elements at LNC2 and 2^18 at LNC1. A graph computes int64 on the low 32 bits, so it sorts int64 keys on their low 32 bits too, the same as the packed int64 mode. In a graph, any other int32 or int64 sort, argsort, topk, median, nanmedian or kthvalue breaks the graph and runs on CPU. An eager int32 topk that the device sort cannot serve, and an eager int64 topk, run on CPU. The packed int64 mode keeps the low 32 bits in eager, so its int64 topk takes the int32 path. The sort is stable. Set to `0` to turn it off. Float calls then use the compiler TopK, or break the graph where it cannot compile them, integer calls in a graph break, and an eager int32 topk runs on CPU. |

### Artifact Directory Structure

Both `torch.compile` and eager execution use the same unified job-based artifact hierarchy.
The working directory used by all neuronx-cc calls is preserved under TORCH_NEURONX_DEBUG_DIR.

```
{TORCH_NEURONX_DEBUG_DIR}/
├── neuron_dynamo_backend/
│   └── rank{rank}/
│       └── {job_id}/
│           ├── fx_graphs/{model}_{ts}.fx.txt
│           ├── transformed_fx/{model}_{ts}.transformed.fx.txt
│           ├── raw/{model}_{ts}.torch_raw.mlir
│           ├── stablehlo/{model}_{ts}.stablehlo.mlir
│           ├── torch_mlir_error/{model}_{ts}.mlir
│           ├── inputs/inp-{rank_3digit}-{count}.p
│           └── outputs/out-{rank_3digit}-{count}.p
└── neuronx-cc/
    └── {hash}/
        ├── log-neuron-cc.txt
        ├── module.mlir
        ├── module.neff
        ├── metadata.txt
        └── compiler_args.txt
```

Input/output dump files (`inp-*.p`, `out-*.p`) are only written when `TORCH_NEURONX_DYNAMO_TENSOR_DUMPS` is set.
Each file is a pickled dict mapping `"input0"`, `"input1"`, ... (or `"output0"`, ...) to numpy arrays.

The per-job dumps of the FX-to-StableHLO lowering (the FX graph, transformed FX, raw Torch IR, StableHLO, and its Torch-MLIR error files) are written only when `TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS=1`. Then all directories and their contents are preserved for debugging and analysis. Without it, a compilation writes no debug dumps: it writes only its `neuronx-cc/{hash}/` work directory, and removes it when the compilation ends. Tensor dumps are separate: `TORCH_NEURONX_DYNAMO_TENSOR_DUMPS` turns them on, and they go to the job directory when the graph runs.

## Concatenation

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_DISABLE_CONCATENATION_FUSIBLE_BOUNDARIES` | bool | `False` | Set to `1` to select `NoFusibleBoundaryStrategy`. Other values select `MatMulToMatMulStrategy`. |

Set this flag before process startup. The default factory reads it when creating a concatenation core.
An exact value of `1` selects `NoFusibleBoundaryStrategy`; other values select `MatMulToMatMulStrategy`.
Existing cores and explicitly supplied strategies retain their policy when the environment changes.
The flag requires `TORCH_NEURONX_ENABLE_CONCATENATION=1` to affect execution.
It disables both fusible boundary detection and the corresponding accumulation restart trigger.
Non-fusible boundaries and explicit flushes still apply.

```bash
TORCH_NEURONX_ENABLE_CONCATENATION=1 \
TORCH_NEURONX_DISABLE_CONCATENATION_FUSIBLE_BOUNDARIES=1 \
python training.py
```

## Compiler

See [Neuron Compiler CLI Reference](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/neuronx-cc/api-reference-guide/neuron-compiler-cli-reference-guide.html) for available flags.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `NEURON_COMPILE_SERVICE` | bool | `True` | When `0`, compile in the process with `LocalCompilationBackend`. By default, a compilation service compiles in worker processes. If the service does not start, compilation falls back to the local backend. |
| `NEURON_COMPILE_SERVICE_NCC_WORKER` | bool | `True` | When `0`, the compilation service runs neuronx-cc directly for each compile. By default, the first compile starts a worker that imports the compiler once. The worker stays alive until the service stops. Set this variable before the service starts. |
| `NEURON_COMPILE_SERVICE_WORKERS` | int | max(4, vCPUs / 4) | Number of compiler workers in the compilation service. The maximum is 128. |

## Persistent NEFF / HLO Cache

Compiled NEFFs and lowered HLO entries are cached on disk to avoid recompilation across runs. The cache is content-addressed; entries from one run can be reused by another as long as the inputs (HLO bytes, compiler config, compiler version) are unchanged.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_NEFF_CACHE_DIR` | path | `/tmp/neff_cache` | Directory for persistent NEFF cache. Point at a shared mount (e.g. FSx) to reuse compiled NEFFs across runs and instances. |
| `TORCH_NEURONX_PER_WORKER_NEFF_CACHE` | bool | `False` | (Test suite only) When `1`, the repository `conftest.py` gives each `pytest-xdist` worker its own NEFF cache at `$TORCH_NEURONX_NEFF_CACHE_DIR/<worker id>`, for example `gw0`. Use it for tests that call `_clear_compilation_cache()`. That call deletes all NEFFs in the directory, also the NEFFs of the other workers. It has no effect when `TORCH_NEURONX_NEFF_CACHE_DIR` is not set or when pytest does not use xdist. |
| `TORCH_NEURONX_HLO_CACHE_DIR` | path | `/tmp/hlo_cache` | Directory for persistent HLO cache, shared by the eager and `torch.compile` entry points. |
| `TORCH_NEURONX_HLO_CACHE` | str | `read_hint` | Selects the persistent HLO cache of eager ops, keyed by the dispatch key. `read_hint`: an eager op that a previous process lowered skips its Python lowering. The dispatch metadata of each op is stored next to its HLO in `TORCH_NEURONX_HLO_CACHE_DIR`, and a hint from each compile key to its NEFF is stored in `TORCH_NEURONX_NEFF_CACHE_DIR`. On a NEFF cache hit, the op reads neither the HLO nor the lowering. On a miss, it reads its HLO from the HLO cache. The metadata is keyed by `global_version_hash()` and by the variables that change a lowering (`kLoweringEnvironment` in `DispatchCacheRecord.cpp`, see the note below this table). `read_hlo`: each process runs the Python lowering of an op, and the lowering reads the HLO from the cache. `off`: no HLO cache. The old values `1` and `0` select `read_hint` and `off`. An unknown value selects `off`. |
| `TORCH_NEURONX_HLO_COMPILE_CACHE` | bool | `False` | (Experimental) When `1`, `torch_neuronx` caches the StableHLO lowering on disk, keyed by the FX graph, so a repeated graph skips FX to StableHLO. This covers only the `torch_neuronx.compiler` API (`fx_to_neff`). Full `torch.compile(backend="neuron")` is not supported, and that path bypasses the cache. The key omits a custom kernel's source, so keep the cache off while you edit kernel code. Also gated by `TORCH_NEURONX_NEFF_DISABLE_CACHE`. |
| `TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR` | path | `/tmp/local_cache` | Local directory for filelocks and scratch. **Must stay on a local POSIX filesystem** (NFS/Lustre lock semantics are unreliable). |
| `TORCH_NEURONX_NEFF_DISABLE_CACHE` | bool | `False` | When `1`, disables the persistent NEFF cache entirely, including the lookup in the pre-compiled pack (see `TORCH_NEURONX_DISABLE_PRECOMPILED`). Every compile runs fresh. The per-key compile lock is also off, because no process can read another process's result. |
| `TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT` | int | `12000` | Total seconds to wait for the per-key compile lock. After this time the compile fails with a lock timeout. A waiter never breaks the lock, so a live holder keeps it until it finishes. The failure is not cached, so a later request for the same key can compile or read the published NEFF. Set this value above the longest expected compile. Two other locks read the same variable, but their default is `1200`: the lock that lets one rank lower an FX graph to StableHLO for `torch_neuronx.compiler.fx_to_neff` with `TORCH_NEURONX_HLO_COMPILE_CACHE=1` while the other ranks wait, and the lock of the `torch_neuronx.kernels.neuronx_cc_wrapper` command-line wrapper. |
| `TORCH_NEURONX_NEFF_KEY_FROM_HLO` | bool | `True` | The persistent NEFF key comes from the lowered HLO bytes plus the compiler config. A change in the lowering, the compiler, or the IR gives different bytes and a different key, so a stale entry is never reused. One entry also persists across versions and sessions. Set to `0` to get the legacy key, which derives from the in-memory base_key and therefore breaks on any source or version change. Use `0` only to diagnose a suspected key problem. |
| `TORCH_NEURONX_DISABLE_PRECOMPILED` | bool | `False` | The NEFF cache reads a NEFF that is not in the cache directory from the pre-compiled pack in the package, if the pack matches the platform target, the LNC and the neuronx-cc version. `torch_neuronx.precompiled.status()` gives the reason when the pack is not used, and the `Precompiled.Hits` counter counts the NEFFs that it serves. When `1`, the pack is off and the other caches stay on. `TORCH_NEURONX_NEFF_DISABLE_CACHE=1` also turns the pack off. |
| `TORCH_NEURONX_BUILD_PRECOMPILED` | bool | unset | (Build only) The Bazel build (`setup.py build_ext`) compiles the calls of `torch_neuronx/precompiled/manifest.py` into the pre-compiled packs of the package. When `1`, the build does this step. Otherwise it skips the step. The CI nightly wheel build sets `1`. A wheel gets the packs only from a `build_ext` step before `bdist_wheel`. The step needs neuronx-cc. Install the final neuronx-cc before this step: a pack records the neuronx-cc version, and a process with another version does not use it. A failure only gives a warning: a failed call is not in the pack, and a target and LNC with no NEFF has no pack. The step runs again only when its inputs change. |
| `NKI_ENABLE_TRACE_CACHE` | bool | `True` | When `1`, the NKI kernel compile cache will be persisted across processes at `/var/tmp/nki-trace-cache-uid<uid>/` (or `NKI_TRACE_CACHE_URL` if set). Note that only files under a `site-packages`/`dist-packages` tree that map to an installed wheel get captured in the caching process. An editable install, a vendored copy, or any tree with no `.dist-info` does not resolve to a version and will not be tracked, potentially resulting in a stale cache hit. Additionally, the kernel is assumed to be a pure function of its declared arguments and its source. Any value that steers control flow / which code path is taken should be passed as an argument to the kernel, otherwise a change to that value might not be detected and could also result in a stale cache hit. |
| `TORCH_CACHING_PRECOMPILE` | bool | `False` | When `1`, enable the PyTorch Dynamo precompile cache, which caches the backend result of the dynamo trace of any torch.compile-ed modules or functions. These will be automatically saved at TORCHINDUCTOR_CACHE_DIR (which is by default /tmp/torchinductor_<username>/) split by subdirectories per rank if applicable. For the neuron backend the HLO result will be cached, separate from the HLO cache. The TORCHINDUCTOR_CACHE_DIR should be deleted to clear this cache. Off by default. |
| `TORCHINDUCTOR_CACHE_DIR` | path | `/tmp/torchinductor_<username>/` | Directory for the torch inductor cache. Note that this is a PyTorch variable, and affects the location of other caches as well. Please refer to the PyTorch documentation for details on other caches. |

**Note for contributors: a new variable that changes a lowering.** The dispatch cache key and the HLO cache key do not hold the environment. They hold only the variables in `kLoweringEnvironment` (`torch_neuronx/csrc/core/dispatch/DispatchCacheRecord.cpp`), through `global_version_hash()`. If an eager lowering or a dispatch entry starts to read a new environment variable, add the variable to `kLoweringEnvironment`. Otherwise a cache entry made under one value serves a process with another value. If the code reads the variable only once, for example at import or in a C++ `static`, give the entry a `value_in_use` function. The `lowering-environment` pre-commit hook (`tools/check-lowering-environment`) fails for a variable that the lowering code reads and that is in neither `kLoweringEnvironment` nor the `NOT_LOWERING` list of that check.

## General

These variables affect eager execution (non-compiled operations), unless the row says otherwise.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `NEURON_LAUNCH_BLOCKING` | bool | `False` | When `1`, forces synchronous execution. Useful for debugging. |
| `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS` | bool | `False` | When `1`, only falls back to CPU for unimplemented ops, not execution errors. An op's `cpu_fallback_if` predicate (for example, int64 and the int32 shapes that the device sort does not serve in `aten::topk`) still runs a call on CPU. |
| `TORCH_NEURONX_ENABLE_STACK_TRACE` | bool | `False` | When `1`, captures Python stack traces per operation. Adds overhead. |
| `TORCH_NEURONX_DISABLE_NEFF_CACHE` | bool | `False` | When `1`, disables NEFF caching. Forces recompilation every time. |
| `TORCH_NEURONX_LOG_LEVEL` | int | `0` | When `3`, enable debug logs. |
| `TORCH_NEURONX_MODULE_AUTO_COMPILE` | bool | `False` | When `1`, enables bounded AutoCompile discovery for eager modules. |
| `TORCH_NEURONX_MODULE_AUTO_COMPILE_DEBUG` | bool | `False` | When `1`, prints module auto-compile discovery, promotion, and blocking diagnostics to stderr. |
| `TORCH_NEURONX_USE_PINNED_MALLOC` | bool | `False` | (Experimental) When `1`, uses driver-pinned host memory. |
| `TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS` | bool | `True` | Routes supported shapes of the dynamic-shape ops (for example `grouped_mm`, `scatter_add`, `index_put`, `index`, `gather`) to the dynamic NKI kernels. These kernels compile once for many shapes. Set the value to `0` to use the default lowering for every call. |
| `TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST` | bool | `True` | When `1`, only the allow-listed dynamic NKI kernels serve the registry ops. Set the value to `0` to use all the registered dynamic NKI kernels. `grouped_mm` is not affected by this setting. |
| `TORCH_NEURONX_DYNAMIC_NKI_BETA_LIST` | bool | `True` | When `1`, the beta dynamic NKI kernel `_fused_adamw_` serves its op. Set the value to `0` to use the default lowering for this op, also when the allowlist is off. |
| `TORCH_NEURONX_USE_TILED_GROUPED_MM_KERNELS` | bool | `False` | When `1` and `TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0`, `grouped_mm` runs on the tiled NKI kernels for 2D x 3D and 2D x 2D calls with `offs`, in eager mode and in `torch.compile` graphs. The tiled kernels take `offs` that are not aligned, with no padding. A call with a `bias`, or with an `out_dtype` that is not the input dtype, does not use them. When the dynamic NKI kernels are on, they have priority. |
| `TORCH_NEURONX_STALL_TIMEOUT` | int | `600` | Sets the stall timeout in seconds. The value also limits the RDMA P2P batch timeout. Set the value to `0` to disable stall detection. |

### Module AutoCompile

`Module.to`, `Module.to_empty`, and `Module.neuron` seed bounded module-tree
discovery. A module that starts directly on Neuron needs a later tree seed.
Without that seed, the module stays on the exact eager path.

AutoCompile uses one static Dynamo signature with the Neuron backend. Eligible
leaf modules are compile regions. Parent modules and checkpoint owners stay
eager. Distributed lifecycle hooks also stay eager. An eligible leaf compiles
inside the active checkpoint or SAC mode. The compiled partition applies the
active SAC policy.

An inference candidate needs a real Neuron forward executor. A training
candidate needs real Neuron forward and backward executors.

A graph break, compiler fallback, unprofitable graph, guard miss, checkpoint-kind
change, or SAC-policy change makes the candidate terminal eager. AutoCompile
returns the current result once. It does not replay the module call.

A retained or higher-order eager graph makes the candidate terminal eager.
After promotion, higher-order autograd uses the captured differentiable eager
backward. Normal calls remain compiled.

## Neuron Runtime
- See [Neuron Runtime Configurable Parameters](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/neuron-runtime/nrt-configurable-parameters.html) for all runtime variables.
- See [Logical NeuronCore Configuration](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-features/logical-neuroncore-config.html) for LNC details.

## Metrics

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_ENABLED_METRIC_TABLES` | str | `""` | Comma-separated metric tables to enable for CSV export. |
| `TORCH_NEURONX_METRICS_DIR` | str | `/tmp` | Directory for metric CSV files and the op timeline files. |
| `TORCH_NEURONX_CONCATENATION_METRICS_ENABLED` | bool | value of `TORCH_NEURONX_METRICS_ENABLED` | Set to `1` or `0` to turn the concatenation counters and group records on or off, separately from the framework metrics. Without collection, `torch_neuronx.get_concatenated_ops()` and `torch_neuronx.get_concatenated_op_execution_counts()` return an empty mapping. `torch_neuronx.metrics.set_concatenation_metrics_enabled()` overrides the value at run time. |
| `TORCH_NEURONX_CONCATENATION_PROFILING` | bool | `False` | When `1`, records the merge time and the group size of each concatenation. `torch_neuronx.metrics.set_concatenation_profiling_enabled(True)` does the same. |

## Profiling

When `torch.profiler.profile` gets `ProfilerActivity.PrivateUse1` and no `NeuronConfig` in `experimental_config`, `torch_neuronx` starts a default Neuron profiling session. These variables set the session options. A `NeuronConfig` overrides them. CPU-only profiling does not start a session, and a run without the profiler is not affected.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_PROFILE_DEFAULT_SESSION` | bool | `1` | Set to `0` to disable the default session. Then `ProfilerActivity.PrivateUse1` without a `NeuronConfig` records no Neuron data. |
| `TORCH_NEURONX_PROFILE_MODES` | str | `runtime,cpu_util,host_memory` | Comma-separated profile modes. Add `device` for the device profile. The device profile reserves device memory for hardware notifications. |
| `TORCH_NEURONX_PROFILE_RANKS` | str | `0` | Comma-separated global ranks that capture a profile. The rank comes from the `RANK` environment variable. |
| `TORCH_NEURONX_PROFILE_MAX_EVENTS_PER_NC` | int | `10000000` | Maximum number of system trace events for each NeuronCore. |
| `TORCH_NEURONX_PROFILE_CAPTURE_NC` | str | `0,1` | NeuronCore indices or ranges to capture, for example `0,1,2-5`. |
| `TORCH_NEURONX_PROFILE_OUTPUT_DIR` | path | `neuron_profile` | Directory for the profile session output. |

With the `device` mode, the session copies the NEFFs from `TORCH_NEURONX_NEFF_CACHE_DIR` (default `/tmp/neff_cache`) to the `neffs` directory in `TORCH_NEURONX_PROFILE_OUTPUT_DIR`. The device profile needs these NEFFs.

The op timeline records the compilation and execution times of each operation. It does not use a profiler session.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_OP_TIMELINE` | bool | `0` | Set to `1` to write the op timeline files to `TORCH_NEURONX_METRICS_DIR` (default `/tmp`). |

Each process writes these files:

- `op_timeline_<host>_<pid>[_rank<RANK>].jsonl`: a header, one record for each completed operation and, at normal exit, a summary record. Times are `steady_clock` nanoseconds. Add `steady_to_system_offset_ns` from the header to get Unix-epoch nanoseconds.
- `compile_stats_rank<RANK>.json`, or `compile_stats_<host>_<pid>.json` without `RANK`: a small cold-start report that the process writes at normal exit. It has the summary milestones, each neuronx-cc run, the intervals in which a stream waits for a NEFF, and the top-level `dynamo_timed` spans. Times are Unix-epoch nanoseconds. When `TORCH_NEURONX_METRICS_ENABLED=1`, the `metrics` key has the output of `torch_neuronx.metrics.get_metrics_dict()`.

At normal exit, each process also prints a milestone summary to stderr. The summary gives the first and last neuronx-cc and execution times for all, `torch.compile` and eager operations. A process that stops on a signal, a crash or `os._exit` prints no summary and writes no stats file. A process that runs no operation, for example the torchrun launcher, writes no files.

## Distributed

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_ENABLE_STREAMS` | bool | `1` | Streams are distinct by default. Set this flag to `0` to alias all streams to the default stream. With HostCC disabled, compiled collectives use the default stream. Event waits preserve the caller's operation order. Caller stream synchronization reports errors from flattened collectives. A warning reports flattening once per process. Profiler mappings retain the caller's logical stream ID. |
| `TORCH_NEURONX_ENABLE_HOST_CC` | bool | `0` | Enables NRT HostCC collectives on non-default streams. Requires `TORCH_NEURONX_ENABLE_STREAMS=1`. |
| `NEURON_USE_SPLIT_ALLGATHER` | bool | `True` | Enables split-based allgather for better memory efficiency. |
| `NEURON_USE_SPLIT_REDUCE_SCATTER` | bool | `True` | Enables split-based reduce_scatter implementation. |
| `NEURON_USE_NKI_ALLTOALLV` | bool | `True` | Enables native NKI `all_to_all_v`. Set to `0` to use the compatibility padding fallback. Native mode requires `aws-neuronx-runtime-lib >= 2.x.62579` and `aws-neuronx-collectives >= 2.x.63596`. |
| `COLLECTIVE_BUCKETSIZE_IN_MB` | int | `512` | Maximum bucket size (MB) for collective operations. |
| `COLLECTIVE_MIN_BUCKETS` | int | `0` | Minimum buckets for collectives. When > 1, forces splitting small tensors. |
| `NEURON_DYN_NKI_COLLECTIVES` | bool | `False` | When `1`, routes eligible collective calls through the dynamic NKI kernel implementation. |
| `NEURON_DYN_NKI_PRECOMPILE` | bool | `False` | When `1` together with `NEURON_DYN_NKI_COLLECTIVES=1`, the first dynamic collective of each world size and collective type precompiles the other NEFF size buckets for that collective, so later message sizes do not compile during training. Has no effect without `NEURON_DYN_NKI_COLLECTIVES=1`. |
| `TORCH_NEURONX_COALESCED_CORE_RESET` | bool | `1` | When two or more local ranks share a device, the first of them to import `torch_neuronx` resets the cores of all of them with one request, from a short helper process. The helper runs in the background, and every runtime init waits for it. The ranks in `init_process_group` then call `nrt_init` with `NEURON_RT_RESET_CORES=0`. A `torchrun` job on a Neuron host that imports `torch` but never uses Neuron still resets its devices' cores at import. This removes the serial second core reset per device (about 6 s or more on trn2 with 4 LNC2 ranks per device). Set to `0` to make each rank reset its own cores. An explicit `NEURON_RT_RESET_CORES` value always applies. Needs `LOCAL_RANK` and `LOCAL_WORLD_SIZE` (set by `torchrun`). |
| `TORCH_NEURONX_SPMD_DISABLE` | bool | `False` | When `1`, a compiled collective uses the ranks of its local process group as the replica group, and does not read the mesh registry. Use it when only the ranks of a group create that group and the world size is not a multiple of the group size. Without it, the compile then fails with `Cannot build replica groups for PG ...`. |

## Neuron Memory Allocator Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `TORCH_NEURONX_ENABLE_SCALAR_CACHE` | bool | `True` | Caches the device copy of a scalar operator argument, keyed by the scalar's bytes. A repeated value reuses one 16-byte slot, which removes the allocation and the host-to-device write. Set to `0` to allocate and copy each scalar. The first scalar operation reads the variable and the value is fixed for the process. |

The scalar cache holds an argument that the operator only reads. A cached
slot is shared by every tensor with that value, so a write to one would
change all of them. `torch.scalar_tensor` therefore does not use the cache:
it returns memory to the caller, who can write it.

The Neuron caching allocator's segment-pool tuning knobs are exposed
through a single environment variable:

```
TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG=key1=value1,key2=value2,...
```

The value is a comma-separated list of `key=value` pairs. The first call
to the allocator parses the variable, validates the result, and snapshots
it into the per-device `NeuronSegmentPool` at construction. The snapshot
is fixed for the pool's lifetime. To change tuning, set the variable and
restart the process.

**Format**

- **Sizes**: raw bytes as a non-negative decimal integer. No size
  suffixes; `1048576` is valid, `1MB` is rejected with a warning.
- **Plain integers** (only `kRoundupPower2Divisions` today): same syntax,
  bare digits.
- Unknown keys are ignored with a warning.
- Invalid values are ignored with a warning; the field keeps its default.

**Default values** are tuned from training-workload experiments. Override
if running into OOM resulting from fragmentation.

**WARNING**: changing values can have drastic effects on
memory allocation training workloads and can potentially induce OOMs.
| Key                              | Type  | Default (bytes)  | Definition |
|----------------------------------|-------|------------------|------------|
| `kPoolBoundary`                  | bytes | `1048576` (1 MB) | Allocations below this go to the small pool, at or above to the large pool. The two pools have separate free sets so small allocations cannot fragment large-pool segments and vice versa. |
| `kSmallSegmentSize`              | bytes | `2097152` (2 MB) | Segment size NRT-allocates for small-pool requests. |
| `kMediumSegmentSize`             | bytes | `67108864` (64 MB) | Segment size NRT-allocates for large-pool requests in `[kPoolBoundary, kMediumThreshold)`. |
| `kMediumThreshold`               | bytes | `16777216` (16 MB) | Above this, each request gets its own per-request segment sized to the request rounded up to `kSegmentAlignment`. |
| `kSegmentAlignment`              | bytes | `2097152` (2 MB) | Alignment for per-request segments above `kMediumThreshold`. Must be a power of 2. |
| `kMinRoundedSize`                | bytes | `256`            | Floor for `RoundSize`. Requests smaller than this round up to it. |
| `kRoundupPower2Divisions`        | int   | `4`              | `N` in the power-of-two-with-N-divisions block rounding scheme - i.e. number of equal-sized divisions between the lower and higher power of 2 value of the requested size. `N=1` is pure pow2; `N=4` gives 25% max waste; higher `N` reduces waste at the cost of more distinct buckets, lower cache hit rate, and greater overhead of splitting/merging free blocks. Valid range: `[1, 64]`. |
| `kSmallSplitThreshold`           | bytes | `kMinRoundedSize` | Small-pool minimum split remainder. If carving a chosen free block would leave a remainder smaller than this, the block is handed out whole instead. |
| `kLargeSplitThreshold`           | bytes | `kPoolBoundary`  | Large-pool minimum split remainder. Same idea as above for the large pool. |
| `kMaxSplitSizeBytes`             | bytes | `SIZE_MAX`       | Cap above which a free block cannot be split. Default unlimited (all blocks splittable). Setting a finite cap keeps large blocks intact for future large requests, at the risk of cache misses for small requests when only above-cap blocks are free. Pairs with `kMaxNonSplitRoundingBytes`. |
| `kMaxNonSplitRoundingBytes`      | bytes | `20971520` (20 MB) | When a free block is non-splittable (`block.size > kMaxSplitSizeBytes`), allow it to serve a request whose size is within this tolerance of the block's size. Increase to widen reuse at the cost of more internal fragmentation. |

**Examples**

Cap large-block splitting at 512 MB; allow up to 64 MB rounding waste on
non-split reuse:

```bash
TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
```

Cap large-block splitting at 512 MB for a workload that frees and allocates
large buffers of the same sizes in each step. nanochat d24 at micro-batch size 1
on trn2 needs this cap. Without it, small blocks split the large cached buffers,
and a large request fails with enough free memory in total:

```bash
TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912"
```

Reduce internal fragmentation in the medium-size range by widening
rounding divisions to 8:

```bash
TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kRoundupPower2Divisions=8"
```
