# Dynamo Backend (`torch_neuronx/neuron_dynamo_backend/`)

Runs when you write `torch.compile(model, backend="neuron")`. Registered
via the `torch_dynamo_backends` -> `neuron` entry point in `pyproject.toml`.

> **Source navigation.** Run this command from the repository root:
>
> `rg -n 'neuron_backend_fx_compiler|CompileGraph|Executor|post_aot_processing|convert_fx_to_stablehlo' torch_neuronx/neuron_dynamo_backend`
>
> If `rg` is unavailable, use `git grep -n -E` with the same pattern and paths.

## Pipeline (orientation)

`Dynamo -> AOTAutograd -> preprocess_graph -> neuron_backend_fx_compiler`
(runs FX passes via `post_aot_processing`) `-> convert_fx_to_stablehlo`
(via vendored `torch_mlir`'s `FxImporter`) `-> CompileGraph.compile`
(`-> _C.compile_graph`) `-> Executor` (NEFF exec + dtype casts). Supported
`torch.compile` params are constrained (`fullgraph=True` recommended,
`dynamic=False`, `mode="default"`); full table in `README.md` (authoritative).

## Contracts & gated behaviors

**`CompileGraph` cache key** = `SHA256(mlir_bytes)`. It first strips non-deterministic
MLIR attrs (e.g. `torch.debug_dump_path`) so keys are consistent across ranks. With
`TORCH_NEURONX_NEFF_KEY_FROM_HLO=0` the key gains a `':' + global_version_hash()`
salt; see `docs/AI-compilation-kernels.md`. `NeuronContextCache.get_node_location` writes each
source path relative to its longest `sys.path` entry, so the install path does not change the key.
A line number change still changes the key.

**Eager fallback defaults OFF.** `TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION`
is `setdefault`-ed to `"1"` at import, so the backend **re-raises by default**
instead of silently running the eager `GraphModule` (silent fallback was
masking real failures as false test passes). Set `=0` to re-enable the two
degradation paths (StableHLO-conversion failure, NEFF-execution failure).
The shared fallback fn replays the graph with the device-mesh placeholders +
shard-index input the compiler removed and re-inserts `None` outputs, so its
I/O matches the compiled path.

**`Executor` I/O dtype handling.** `_prepare_inputs` optionally auto-copies
CPU tensors to Neuron (off via `TORCH_NEURONX_DYNAMO_DISABLE_CPU_AUTOCOPY=1`),
forces contiguity, downcasts `int64`/`uint64`->`int32`/`uint32` via `view()`
and `float64`->`float32` via `.to()`. `_process_outputs` restores 64-bit
dtypes. `apply_output_mutations` later reinserts `None` outputs and restores
the original output signature. Aliased/pass-through outputs reuse the input
buffer.

**SDPA decomposition.** `scaled_dot_product_fused_attention_overrideable`
has an NKI fast path gated by `TORCH_NEURONX_ENABLE_NKI_SDPA`. Eligibility is
defined by `_can_use_nki_flash_attention` in
`torch_neuronx/neuron_dynamo_backend/decompositions.py`; use that function as
the authority for the complete forward gate. `native_batch_norm` family is
**unconditionally** decomposed through the standard FX->StableHLO path.

**Grouped matrix multiply.** With the dynamic NKI kernels on (the default), the
`aten._grouped_mm` decomposition runs the ragged NKI kernels in the graph. The
predicate in `graph_break_ops.py` (`grouped_mm_in_graph`) keeps a call in the
graph only if the call and its backward calls pass the ragged gate and need no
in-graph transpose of an expert weight. Other calls break on
`torch.nn.functional.grouped_mm` and `torch._grouped_mm`; with `fullgraph=True`
they raise `Unsupported`. The kernels read each expert weight from its traced
source, so the AOT partition never saves a transposed copy of it. A backend pass
(`grouped_mm_weight_inputs.py`) passes a transposed weight or token-row graph
input in its stored layout, so the executor does not copy it. With
`TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0`,
`TORCH_NEURONX_USE_TILED_GROUPED_MM_KERNELS=1` lowers grouped_mm through the
tiled kernels with no break. With neither, grouped_mm always breaks.

**Per-op eager contract.** `op_contract.py` states how compile gives the eager
result where an eager `@register_aten` compute function applies handling that
the raw ATen graph lacks: a `NATIVE` reference in
`get_compile_decomposition_table()`, a `FALLBACK` route in `graph_break_ops.py`
(checked after the block lists), or, for a rule over a whole graph, a
`GRAPH_RULES` entry checked in `neuron_backend_fx_compiler`. Its module
docstring is the authority for the rules, the order of the compile decisions,
the conditions for a shared-table entry, and the tests; samples are in
`tests/neuron_dynamo_backend/op_contract_samples.py`. A route keys on Python
callables and tensor methods, so library code that calls them (for example
`torch.distributions` `log_prob`) also takes it, and a call that reaches the
ATen op only through a decomposition stays in the graph.

**MegaCache / precompile.** `NeuronOutputCode` **embeds StableHLO bytes
directly** (`hlo_bytes`) so a warm `caching_precompile` load is
self-contained. A warm load re-invokes `compile_graph` with the embedded bytes
without depending on the ephemeral `/tmp/hlo_cache/`. A persistent NEFF hit
loads the cached artifact. A persistent miss compiles from the embedded bytes
and repopulates the cache. The old `hlo_cache_key` field is a deprecated HLO
lookup fallback. Warm loading does not retrace the FX graph. `NeuronNeffCacheArtifact` teaches
`save/load_cache_artifacts()` cross-machine NEFF sharing.

**FX passes that encode contracts** (not just transforms): `aliasing_analysis`
sets `input_output_alias` (KV-cache correctness); `dynamic_shape_analysis`
**bails out** if symbolic ints remain (dynamic shapes unsupported);
`vocab_sharding_spmd` SPMD-izes vocab-sharded embeddings;
`functionalize_copy_inplace_result` hoists `copy_` mutations so the compiler
can alias I/O. Use `torch_neuronx/neuron_dynamo_backend/settings.py` typed getters, not raw `os.environ`.

## Authoritative human docs (cite, don't restate)

- Decomposition authoring guide -> `docs/decompositions.md`.
- Full env-var table + artifact layout -> `docs/environment_variables.md`.
- Supported `torch.compile` params -> `README.md`.

## See also

- `docs/AI-python-ops.md` - shared MLIR lowering + NKI impls.
- `docs/AI-compilation-kernels.md` - the NEFF cache, the content-addressed persistent key,
  and the `NEFF_KEY_FROM_HLO` gate.
- `docs/AI-csrc.md` - `compile_graph` / `execute_compiled_graph` bindings.
- `docs/AI-distributed.md` - how collectives survive the pipeline.
