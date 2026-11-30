"""Run nanochat pretrain steps on synthetic tokens and gate on the median step time.

The model, compile, optimizer and gradient accumulation are the same as nanochat
scripts/base_train.py on Trainium. One step is one optimizer step. Each rank trains on a fixed,
seeded set of token batches, one for each micro-batch. Thus the test needs no dataset or
tokenizer, and the loss must decrease. Launch one process for each rank with torchrun.

The test does not run scripts/base_train.py. That file is a script: it runs when it is imported.
It needs wandb, rustbpe and tiktoken, a trained tokenizer and the dataset shards that the speedrun
downloads first, and it always saves a checkpoint at the end. The CI image has none of these
packages and files. Thus this file imports the nanochat model, compile, optimizer and backend
code, and copies only the hyperparameter scaling and the schedules that base_train.py defines
inline.
"""

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

# nanochat base_train.py sets this value before it imports torch.
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# The vocabulary size of the nanochat speedrun tokenizer.
VOCAB_SIZE = 32768
# The base_train.py defaults for the speedrun d24 recipe.
ASPECT_RATIO = 64
HEAD_DIM = 128
WINDOW_PATTERN = "SSSL"
TARGET_PARAM_DATA_RATIO = 8
B_REF = 2**19
LR = {"unembedding_lr": 0.008, "embedding_lr": 0.3, "scalar_lr": 0.5, "matrix_lr": 0.02}
WEIGHT_DECAY = 0.28
WARMUP_STEPS = 40
WARMDOWN_RATIO = 0.65
FINAL_LR_FRAC = 0.05
RECORDED_ENV = (
    "TORCH_NEURONX_ENABLE_STREAMS",
    "TORCH_NEURONX_ENABLE_HOST_CC",
    "TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG",
    "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS",
    "NEURON_LOGICAL_NC_CONFIG",
    "NEURON_CC_FLAGS",
    "NEURON_USE_SPLIT_REDUCE_SCATTER",
    "NEURON_USE_SPLIT_ALLGATHER",
    "COLLECTIVE_BUCKETSIZE_IN_MB",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nanochat-dir", type=Path, required=True)
    parser.add_argument("--nanochat-sha", default="unknown")
    parser.add_argument("--depth", type=int, default=24)
    parser.add_argument("--device-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--measure-from", type=int, default=10)
    parser.add_argument("--max-step-ms", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output_file", type=Path, default=None)
    args = parser.parse_args()
    # Step 0 compiles the graphs, so it is never measured.
    if not 1 <= args.measure_from < args.steps:
        parser.error("--measure-from must be in [1, --steps)")
    return args


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def main():
    args = parse_args()
    wall_start = time.time()
    sys.path.insert(0, str(args.nanochat_dir.resolve()))

    import torch
    import torch.distributed as dist
    from nanochat.backend import backend
    from nanochat.common import (
        compute_cleanup,
        compute_init,
        get_max_memory_fn,
        get_synchronize,
        print0,
    )
    from nanochat.gpt import GPT, GPTConfig
    from torch._dynamo.utils import counters

    _, rank, _, world_size, device = compute_init("neuron")
    synchronize = get_synchronize("neuron")
    peak_flops = backend.peak_flops("neuron")

    def build_meta(depth):
        model_dim = -(-depth * ASPECT_RATIO // HEAD_DIM) * HEAD_DIM
        config = GPTConfig(
            sequence_len=args.seq_len,
            vocab_size=VOCAB_SIZE,
            n_layer=depth,
            n_head=model_dim // HEAD_DIM,
            n_kv_head=model_dim // HEAD_DIM,
            n_embd=model_dim,
            window_pattern=WINDOW_PATTERN,
        )
        with torch.device("meta"):
            return GPT(config)

    def scaling_params(m):
        counts = m.num_scaling_params()
        return counts["transformer_matrices"] + counts["lm_head"]

    model = build_meta(args.depth)
    backend.materialize(model, device)
    model = backend.compile_model(model, batch_size=args.device_batch_size, seq_len=args.seq_len)

    # Use the base_train.py hyperparameter scaling for the same batch and horizon.
    batch_tokens = args.device_batch_size * args.seq_len * world_size * args.grad_accum_steps
    target_tokens = int(TARGET_PARAM_DATA_RATIO * scaling_params(model))
    d_ref = TARGET_PARAM_DATA_RATIO * scaling_params(build_meta(12))
    lr_scale = (batch_tokens / B_REF) ** 0.5
    weight_decay = WEIGHT_DECAY * lr_scale * (d_ref / target_tokens)
    num_iterations = target_tokens // batch_tokens
    warmdown = round(WARMDOWN_RATIO * num_iterations)
    optimizer = model.setup_optimizer(
        **{name: value * lr_scale for name, value in LR.items()}, weight_decay=weight_decay
    )
    flops_per_token = model.estimate_flops()

    def lr_multiplier(it):
        if it < WARMUP_STEPS:
            return (it + 1) / WARMUP_STEPS
        if it <= num_iterations - warmdown:
            return 1.0
        progress = (num_iterations - it) / warmdown
        return progress + (1 - progress) * FINAL_LR_FRAC

    def muon_momentum(it):
        if it < 400:
            return (1 - it / 400) * 0.85 + it / 400 * 0.97
        if it >= num_iterations - warmdown:
            progress = (it - (num_iterations - warmdown)) / warmdown
            return 0.97 * (1 - progress) + 0.90 * progress
        return 0.97

    # One fixed batch for each micro-batch of a rank. Copy the next one to the device at the same
    # points as the base_train.py data loader on Trainium.
    generator = torch.Generator().manual_seed(args.seed + rank)
    cpu_buffers = []
    for _ in range(args.grad_accum_steps):
        tokens = torch.randint(
            0, VOCAB_SIZE, (args.device_batch_size, args.seq_len + 1), generator=generator
        )
        cpu_buffers.append(torch.cat([tokens[:, :-1].reshape(-1), tokens[:, 1:].reshape(-1)]))
    device_buffer = torch.empty_like(cpu_buffers[0], device=device)
    device_buffer.copy_(cpu_buffers[0])
    rows = args.device_batch_size * args.seq_len
    x = device_buffer[:rows].view(args.device_batch_size, args.seq_len)
    y = device_buffer[rows:].view(args.device_batch_size, args.seq_len)
    prefetch_after_step = backend.prefetch_after_optimizer_step("neuron")

    step_ms, losses, compiled_graphs = [], [], []
    for step in range(args.steps):
        synchronize()
        t0 = time.time()
        for micro_step in range(args.grad_accum_steps):
            loss = model(x, y)
            train_loss = loss.detach()
            (loss / args.grad_accum_steps).backward()
            if micro_step < args.grad_accum_steps - 1:
                device_buffer.copy_(cpu_buffers[micro_step + 1])
            elif not prefetch_after_step:
                device_buffer.copy_(cpu_buffers[0])
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_multiplier(step)
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum(step)
                group["weight_decay"] = (
                    weight_decay * 0.5 * (1 + math.cos(math.pi * step / num_iterations))
                )
        optimizer.step()
        if prefetch_after_step:
            device_buffer.copy_(cpu_buffers[0])
        model.zero_grad(set_to_none=True)
        losses.append(train_loss.item())
        synchronize()
        step_ms.append((time.time() - t0) * 1000)
        # Graphs that the Neuron torch.compile backend compiled so far, including backward graphs.
        compiled_graphs.append(counters["neuron"]["compiled_graphs"])
        mfu = (
            100 * flops_per_token * batch_tokens / (step_ms[-1] / 1000) / (peak_flops * world_size)
        )
        print0(
            f"step {step:05d}/{args.steps:05d} | loss: {losses[-1]:.6f} | "
            f"dt: {step_ms[-1]:.2f}ms | bf16_mfu: {mfu:.2f}"
        )
        if step == 0:
            # base_train.py freezes the setup objects and turns off the garbage collector.
            gc.collect()
            gc.freeze()
            gc.disable()

    measured = step_ms[args.measure_from :]
    median_ms = statistics.median(measured)
    peak_mib = get_max_memory_fn("neuron")() / 2**20
    finite = all(math.isfinite(value) for value in losses)
    learned = finite and losses[-1] < losses[0]
    # A compile after warmup is a recompile in the measured steps.
    recompiled = compiled_graphs[-1] > compiled_graphs[args.measure_from - 1]
    within_gate = args.max_step_ms is None or median_ms <= args.max_step_ms

    # Every rank must agree on the verdict. The step time comes from rank 0.
    verdict = torch.tensor(
        [float(not learned), float(recompiled), float(rank == 0 and not within_gate)],
        device=device,
    )
    dist.all_reduce(verdict, op=dist.ReduceOp.MAX)
    numerics_failed, recompile_failed, gate_failed = (
        bool(value) for value in verdict.cpu().tolist()
    )
    passed = not numerics_failed and not recompile_failed and not gate_failed

    if rank == 0:
        results = {
            "test": "nanochat-pretrain",
            "nanochat_sha": args.nanochat_sha,
            "config": {
                "depth": args.depth,
                "device_batch_size": args.device_batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "seq_len": args.seq_len,
                "steps": args.steps,
                "measure_from": args.measure_from,
                "world_size": world_size,
                "seed": args.seed,
            },
            "env": {name: os.environ.get(name) for name in RECORDED_ENV},
            "results": {
                "step_time_ms": {
                    "median": median_ms,
                    "p10": percentile(measured, 0.1),
                    "p90": percentile(measured, 0.9),
                    "min": min(measured),
                    "max": max(measured),
                },
                "step0_s": step_ms[0] / 1000,
                "compiled_graphs": {
                    "step0": compiled_graphs[0],
                    "total": compiled_graphs[-1],
                },
                "loss_first": losses[0],
                "loss_last": losses[-1],
                "peak_memory_mib": peak_mib,
                "mfu_percent_info": 100
                * flops_per_token
                * batch_tokens
                / (median_ms / 1000)
                / (peak_flops * world_size),
                "wall_s": time.time() - wall_start,
            },
            "gate": {"max_step_ms": args.max_step_ms, "passed": passed},
            "step_ms": step_ms,
            "losses": losses,
        }
        if args.output_file is not None:
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(json.dumps(results, indent=2) + "\n")
        print(
            f"nanochat {args.nanochat_sha}: median {median_ms:.1f} ms/step "
            f"(p10 {results['results']['step_time_ms']['p10']:.1f}, "
            f"p90 {results['results']['step_time_ms']['p90']:.1f}) over steps "
            f"[{args.measure_from}, {args.steps}), step 0 {step_ms[0] / 1000:.1f} s, "
            f"loss {losses[0]:.4f} -> {losses[-1]:.4f}, peak {peak_mib:.0f} MiB, "
            f"MFU {results['results']['mfu_percent_info']:.2f}% (information only)",
            flush=True,
        )
        if recompile_failed:
            print(
                "FAILED: graphs compiled after the warmup steps on a rank "
                f"(rank 0: {compiled_graphs[-1]} graphs, step 0: {compiled_graphs[0]}).",
                flush=True,
            )
        if numerics_failed:
            print(
                "FAILED: loss is not finite or did not decrease on a rank. "
                "Examine the per-step losses.",
                flush=True,
            )
        if args.max_step_ms is not None:
            if gate_failed:
                print(
                    f"FAILED: step time regression: {median_ms:.1f} ms > "
                    f"{args.max_step_ms:.1f} ms maximum",
                    flush=True,
                )
            else:
                print(
                    f"Perf gate: step time {median_ms:.1f} ms <= {args.max_step_ms:.1f} ms",
                    flush=True,
                )

    compute_cleanup()
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
