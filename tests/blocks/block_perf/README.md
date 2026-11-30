# Block Performance Benchmarks

Performance benchmarks for transformer blocks (currently supporting Llama).

## Quick Start - Block Comparison Tool

Use the `run-block-test` script to easily compare ops-concat performance across all block types:

```bash
# Run all blocks with and without ops-concat
../../tools/run-block-test

# Run specific blocks only
../../tools/run-block-test llama qwen3

# Enable profiler trace export
../../tools/run-block-test --profile

# Run specific blocks with profiling
../../tools/run-block-test --profile llama qwen3

# Get help
../../tools/run-block-test --help
```

The script automatically runs each block twice - once with `TORCH_NEURONX_ENABLE_CONCATENATION=0` and once with `TORCH_NEURONX_ENABLE_CONCATENATION=1`, saving logs for comparison.

**Available blocks:** llama, qwen3_torchtitan, gpt_oss, qwen3, rms_norm, rope

**Output:** Logs are saved as `{block}_{preset}_no_concat.log` and `{block}_{preset}_with_concat.log`. When `--profile` is used, Chrome trace files are also generated for viewing at https://ui.perfetto.dev/

## Advanced Usage

```bash
# Default configuration (llama-7b preset)
python run_benchmarks.py

# Use specific model preset
python run_benchmarks.py --preset llama-13b

# Custom batch size and sequence length with preset
python run_benchmarks.py --preset llama-70b --batch_size 4 --seq_len 1024

# Run on different devices
python run_benchmarks.py --device neuron  # default
python run_benchmarks.py --device cpu
python run_benchmarks.py --device cuda

# Save results to JSON
python run_benchmarks.py --save_results --output_file results.json
```

### Profiling Options

```bash
# Profile only the forward pass (profiles just the block forward)
python run_benchmarks.py --forward-only

# Default (no flag): profiles forward + loss + backward as one profile
python run_benchmarks.py
```

### Compile mode

Run any block under `torch.compile` with the neuron backend by passing `--exec_mode compile`:

```bash
python run_benchmarks.py --block llama --preset llama-7b --exec_mode compile
```

To run the Qwen3 group without enforcing a hardware golden:

```bash
python run_group.py --config group_configs/qwen3.json --platform trn2 --skip-mfu-threshold
```

Every group run loads validated persistent goldens when storage is available. Streams MFU uses the third-fastest measured iteration. HostCC MFU uses the median of all measured iterations. Per-test, per-platform tolerances apply with a `1.0` workflow multiplier. A failed MFU gate runs once more. The canonical nightly records first-attempt outcomes in `block-perf-goldens/v2`. Five consecutive recorded first passes must meet the baseline before promotion to their median. A retry cannot promote a golden. Failed first attempts clear history while preserving the baseline. See [group_configs/README.md](group_configs/README.md) for seed updates, cache migration, and refresh rules.

Each cached object retains at most 256 workflow run IDs to prevent reruns from counting twice. IDs are ordered numerically. The highest discarded ID becomes a persistent cutoff: runs at or below it cannot refresh goldens, even if unseen. Out-of-order completions above the cutoff can still count once. This bounds storage separately from the five-result promotion history. The cutoff lasts with the cached object; cache expiry also removes its deduplication state.

### Run with TP

```bash
# Currently supported only for llama
torchrun --nproc-per-node=8 run_benchmarks.py --tp_size=8

## Parameters

- `--block`: Block type to benchmark [llama] (default: llama)
- `--preset`: Preset configuration [llama-7b, llama-13b, llama-30b, llama-70b] (default: llama-7b)
- `--batch_size`: Batch size (default: 1)
- `--seq_len`: Sequence length (default: 2048)
- `--warmup_runs`: Number of warmup runs (default: 1)
- `--benchmark_runs`: Number of benchmark runs (default: 5)
- `--device`: Device to run on [neuron, cpu, cuda] (default: neuron)
- `--forward-only`: Profile only the forward pass (default profiles forward + loss + backward)
- `--save_results`: Save results to JSON file (flag)
- `--output_file`: Output file for results (default: benchmark_results.json)
- `--tp_size`: Tensor parallel degree to use for the block test
- `--exec_mode`: Execution mode `eager` (default) or `compile` (uses `torch.compile(backend="neuron")`)

## Preset Configurations

| Preset     | d_model | n_heads | d_head | d_ff   |
|------------|---------|---------|--------|--------|
| llama-7b   | 4096    | 32      | 128    | 16384  |
| llama-13b  | 5120    | 40      | 128    | 20480  |
| llama-30b  | 6656    | 52      | 128    | 26624  |
| llama-70b  | 8192    | 64      | 128    | 32768  |

## Metrics

Metrics options preserve environment defaults when omitted. Explicit options override those defaults.

| Option | Collection |
|--------|------------|
| `--metrics` | Framework counters and samples, plus concat collection |
| `--concat-metrics` | Concat counters, a completed-group size histogram, bounded records, and cached group definitions |
| `--concat-profile` | Bounded concat timing samples and per-type histories |

Use `--no-metrics --no-concat-metrics --no-concat-profile` to disable collection for performance comparisons.
Collect diagnostics in a separate run.
The benchmark exports diagnostic data after the timed steps.
`--metrics` preserves the existing concat-counter behavior. Profiling stays separate.
Use `--no-metrics`, `--no-concat-metrics`, or `--no-concat-profile` for explicit disable options.
`TORCH_NEURONX_CONCATENATION_METRICS_ENABLED` overrides the framework environment default for concat collection.
`TORCH_NEURONX_CONCATENATION_PROFILING=1` enables profiling unless `--no-concat-profile` overrides it.

For correctness tests, use `torch_neuronx.metrics.set_concatenation_metrics_enabled(True)`.
Synchronize before each configuration change and snapshot.
Require a group with `state == "completed"`, `device_submitted == True`, and `original_op_count > 1`.
Group formation alone does not prove device execution.

The histogram has exact bins for sizes 1 through 64 and one larger-size bin.
Collection retains at most 1,024 groups, fallback visits, and group definitions by default.
Cached definitions reuse names on cache hits. Group records contain scalar fields.
Check the dropped counts when a test needs all records.
Per-type profiles retain at most 1,024 samples for each of 128 types by default.
Profile averages describe the retained samples.

The benchmark provides comprehensive performance metrics:

- **Execution Time Statistics**
  - Average, standard deviation, min, and max latency (ms)

- **FLOPs Analysis**
  - Total FLOPs per forward pass
  - Throughput in TFLOPS

- **Block FLOPs Utilization (BFU)** - For Neuron devices only
  - Theoretical peak performance based on TRN2 specifications
  - Achieved TFLOPS
  - MFU percentage (Model FLOPs Utilization)
