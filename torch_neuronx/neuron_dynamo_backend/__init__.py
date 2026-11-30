"""
Neuron Backend Utilities for torch.compile

This package provides a modular implementation of the Neuron backend for torch.compile,
organized into logical components for better maintainability and scalability.

Usage:

    # Set artifacts directory via environment variable (optional)
    # export TORCH_NEURONX_DEBUG_DIR=./my_artifacts

    # Set model name (optional)
    # from torch_neuronx.neuron_dynamo_backend import set_model_name
    # set_model_name("my_model")

    compiled_model = torch.compile(model, backend="neuron")

neuron_dynamo_backend environment variables:
    TORCH_NEURONX_NEURONX_CC_TIMEOUT: int (default=None)
        timeout in seconds when invoking neuronx-cc
    TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS: bool (default=False)
        whether to write the debug dumps of each compilation (fx_graphs/, stablehlo/,
        transformed_fx/, etc.) and keep them after execution is complete. When unset,
        no debug dumps are written
    TORCH_NEURONX_DEBUG_DIR: str (default="/tmp/neuron_backend")
        base directory for compilation artifacts. Artifacts are saved under:
            {TORCH_NEURONX_DEBUG_DIR}/torch_neuronx/rank{rank}/{job_id}/
        with subdirectories for fx_graphs/, stablehlo/, transformed_fx/, etc.
    TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION: bool (default=True)
        disables fallback execution on failure for neuron backend.
    TORCH_NEURONX_ENABLE_NKI_SDPA: bool (default=True)
        enables decomposing scaled_dot_product_attention to the NKI kernel if possible.
        currently, the decomposition happens only when seqlen % 2048 == 0 for queries.
    TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH: bool (default=False)
        imports the body of each torch.compiler.nested_compile_region at each call site, and
        its ops get the module hierarchy of that call site. this gives the same graph as
        without the region. by default, the body is one private function and each call site
        is a func.call. then only the FX passes that change single nodes run on the body:
        flex attention, bool scalars, row scatter_add, index indices, DTensor redistribute
        and collectives. the others, including the vocab sharding SPMD passes, do not apply
        to the body. a region that mutates an input (in inference) is always inlined.
        neuronx-cc inlines the calls before it partitions the graph, and every inlined copy
        of a body keeps the module hierarchy of the first call site. so the default loses
        the per-layer hierarchy partitions: more live memory across partitions (Llama3-8B
        with 32 layers fails to compile) and about 7-10% slower steps. for large models,
        set this variable to 1.
    NEURON_CC_FLAGS: str (default="")
        flags passed to neuronx-cc call
    TORCH_NEURONX_DYNAMO_TENSOR_DUMPS: str (default="")
        configures input/output tensor dumping during execution.
        format: semicolon-delimited key=value pairs.
        keys: "inputs", "outputs"
        values: "all" (dump for all ranks) or comma-separated rank ints (e.g. "0,1,2")
        examples:
            "inputs=all"              - dump inputs for all ranks
            "outputs=0,1"             - dump outputs for ranks 0 and 1 only
            "inputs=all;outputs=all"  - dump both inputs and outputs for all ranks
        dump files are written as pickled dicts of numpy arrays under:
            {TORCH_NEURONX_DEBUG_DIR}/torch_neuronx/rank{rank}/{job_id}/inputs/
            {TORCH_NEURONX_DEBUG_DIR}/torch_neuronx/rank{rank}/{job_id}/outputs/
        filenames: inp-{rank_3digit}-{count}.p, out-{rank_3digit}-{count}.p
"""

import contextlib

# Register MegaCache artifact type for torch.compiler.save/load_cache_artifacts()
import torch

# Eagerly import torch_mlir.extras.fx_importer so its module-level
# LITERAL_CONVERTER_MAP registrations (notably torch.device) run exactly
# once. With dual-namespace torch_mlir installs, deferring this until
# the lazy backend import below can leave a second LITERAL_CONVERTER_MAP
# without those registrations, causing _import_argument to raise
# "Unsupported argument type <class 'torch.device'>".
with contextlib.suppress(ImportError):
    import torch_mlir.extras.fx_importer

from torch_neuronx.neuron_dynamo_backend import cache_artifact as _cache_artifact
from torch_neuronx.neuron_dynamo_backend.config import (
    get_model_name,
    set_model_name,
)
from torch_neuronx.neuron_dynamo_backend.exceptions import (
    NEFFCompilationError,
    NEFFExecutionError,
)
from torch_neuronx.neuron_dynamo_backend.metrics import (
    get_dynamo_metrics,
    reset_dynamo_metrics,
)

__all__ = [
    "NEFFExecutionError",
    "create_neuron_backend",
    "fx_to_mlir_string",
    "get_dynamo_metrics",
    "get_model_name",
    "load_mlir",
    "neuron_backend",
    "reset_dynamo_metrics",
    "save_fx_as_mlir",
    "save_fx_graph_all_formats",
    "save_fx_graph_txt",
    "save_mlir",
    "set_model_name",
]

# Lazy imports for symbols that depend on torch_mlir.
# These are deferred to break a circular import: torch_mlir.compiler_utils imports
# torch, which autoloads torch_neuronx, which would import torch_mlir back before
# it has finished initializing.
_LAZY_BACKEND_IMPORTS = {
    "create_neuron_backend",
    "neuron_backend",
}
_LAZY_IO_IMPORTS = {
    "fx_to_mlir_string",
    "load_mlir",
    "save_fx_as_mlir",
    "save_fx_graph_all_formats",
    "save_fx_graph_txt",
    "save_mlir",
}


def __getattr__(name):
    if name in _LAZY_BACKEND_IMPORTS:
        from torch_neuronx.neuron_dynamo_backend.backend import (
            create_neuron_backend,
            neuron_backend,
        )

        globals().update(
            create_neuron_backend=create_neuron_backend,
            neuron_backend=neuron_backend,
        )
        return globals()[name]

    if name in _LAZY_IO_IMPORTS:
        from torch_neuronx.neuron_dynamo_backend.utils.io_utils import (
            fx_to_mlir_string,
            load_mlir,
            save_fx_as_mlir,
            save_fx_graph_all_formats,
            save_fx_graph_txt,
            save_mlir,
        )

        globals().update(
            fx_to_mlir_string=fx_to_mlir_string,
            load_mlir=load_mlir,
            save_fx_as_mlir=save_fx_as_mlir,
            save_fx_graph_all_formats=save_fx_graph_all_formats,
            save_fx_graph_txt=save_fx_graph_txt,
            save_mlir=save_mlir,
        )
        return globals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Flex attention compatibility patches for Neuron backend
import torch.nn.attention.flex_attention as _flex_attn

# Bypass device validation for Neuron (upstream only allows CUDA/CPU)
_original_validate_device = _flex_attn._validate_device


def _patched_validate_device(query, key, value):
    if query.device.type == "neuron":
        return
    return _original_validate_device(query, key, value)


_flex_attn._validate_device = _patched_validate_device

# Register autocast fallthrough for flex_attention HOPs
torch.ops.higher_order.flex_attention.fallthrough(torch._C.DispatchKey.AutocastPrivateUse1)
torch.ops.higher_order.flex_attention_backward.fallthrough(torch._C.DispatchKey.AutocastPrivateUse1)

if torch._dynamo.config.caching_precompile:
    _cache_artifact._apply_precompile_patches()
