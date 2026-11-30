"""
Post-AOTAutograd graph processing pipeline.

This module applies FX graph transformations after AOTAutograd has processed
the graph. Includes invoke_subgraph inlining, flex attention legalization,
in-place mutation handling,
and None output removal.
"""

import inspect
import logging
from typing import NamedTuple

import torch
from torch.fx.passes.infra.pass_base import PassResult
from torch.fx.passes.infra.pass_manager import PassManager

from torch_neuronx.kernels.cache_utils import CompilationJob, is_pass_fx_dump_enabled
from torch_neuronx.neuron_dynamo_backend.fx.fx_importer import inline_invoke_subgraph
from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import PassMutations
from torch_neuronx.neuron_dynamo_backend.fx.passes.collective_legalization import (
    CollectiveLegalization,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.dtensor_redistribute_optimization import (
    DTensorRedistributeOptimization,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.flex_attention_document_route import (
    FlexAttentionDocumentRoute,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.flex_attention_legalization import (
    FlexAttentionLegalization,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.flex_attention_nki_lowering import (
    FlexAttentionNKILowering,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.fold_zero_size_tensors import (
    FoldZeroSizeTensors,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.functionalize_copy_inplace_result import (
    FunctionalizeCopyInplacePass,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.index_put_one_hot import (
    IndexPutOneHotMatmul,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.inline_invoke_subgraph import (
    InlineInvokeSubgraph,
    run_on_invoke_subgraph_bodies,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.legalize_bool_scalars import (
    LegalizeBoolScalars,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.legalize_index_indices import (
    LegalizeIndexIndices,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.neuron_fx_pass import NeuronFXPassState
from torch_neuronx.neuron_dynamo_backend.fx.passes.remove_none_outputs import RemoveNoneOutputs
from torch_neuronx.neuron_dynamo_backend.fx.passes.remove_unused_opaque_inputs import (
    RemoveUnusedOpaqueInputs,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.replace_device_mesh_placeholders import (
    ReplaceDeviceMeshPlaceholders,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.rewrite_row_scatter_add import (
    RewriteRowScatterAdd,
)
from torch_neuronx.neuron_dynamo_backend.fx.passes.vocab_sharding_spmd import (
    ShardIndexInjection,
    VocabShardingSPMD,
)

logger = logging.getLogger(__name__)


class RecompileOncePassManager(PassManager):
    """PassManager that recompiles a graph module once, after the last pass.

    torch's PassManager recompiles after every pass, changed or not. Each post-AOT pass
    recompiles the graph when it changes it (see ``NeuronFXPass``), so a pass sees current code.
    """

    def __call__(self, module: torch.nn.Module) -> PassResult:
        """Run the passes like ``PassManager.__call__`` without the per-pass recompile.

        Args:
            module (torch.nn.Module): Graph module to transform.

        Returns:
            PassResult: The transformed module and whether any pass changed it.
        """
        if not self._validated:
            self.solve_constraints()
        self.check(module)
        overall_modified = False
        for _ in range(self.steps):
            modified = False
            for i, fn in enumerate(self.passes):
                fn_name = fn.__name__ if inspect.isfunction(fn) else type(fn).__name__
                try:
                    res = fn(module)
                    if not isinstance(res, PassResult) and not hasattr(res, "graph_module"):
                        raise TypeError(
                            f"The result of the pass {fn_name} should be type PassResult."
                            + "Please wrap it with pass_result_wrapper()"
                        )
                    module = res.graph_module
                    modified = modified or res.modified
                    if isinstance(module, torch.fx.GraphModule):
                        logger.debug("Graph after pass '%s': %s", fn_name, module.graph)
                    if self.run_checks_after_each_pass:
                        self.check(module)
                except Exception as e:
                    prev_pass_names = [
                        p.__name__ if inspect.isfunction(p) else type(p).__name__
                        for p in self.passes[:i]
                    ]
                    msg = (
                        f"An error occurred when running the '{fn_name}' pass after the "
                        f"following passes: {prev_pass_names}"
                    )
                    raise Exception(msg) from e
            overall_modified = overall_modified or modified
            if not modified:
                break
        if isinstance(module, torch.fx.GraphModule):
            module.recompile()
        return PassResult(module, overall_modified)


class PostAOTProcessingResults(NamedTuple):
    """Store post-AOTAutograd graph processing results.

    Args:
        graph_module (torch.fx.GraphModule): Graph after all configured passes.
        analysis (dict): Mapping whose ``"pass_mutations"`` entry contains the
            per-pass mutation records.
    """

    graph_module: torch.fx.GraphModule
    analysis: dict


def post_aot_processing(
    gm: torch.fx.GraphModule,
    job: CompilationJob,
    model_name: str,
    pre_aot_pass_mutations: PassMutations | None = None,
) -> PostAOTProcessingResults:
    """Apply FX passes after AOTAutograd processing.

    Args:
        gm (torch.fx.GraphModule): Graph module to transform.
        job (CompilationJob): Compilation job that controls artifact preservation.
        model_name (str): Model name to use in artifact filenames.
        pre_aot_pass_mutations (PassMutations | None, optional): Mutations recorded
            before AOTAutograd. Defaults to ``None``.

    Returns:
        PostAOTProcessingResults: Transformed graph and an analysis mapping whose
            ``"pass_mutations"`` entry contains the per-pass mutation records.
    """
    config = NeuronFXPassState(
        job=job,
        model_name=model_name,
        dumping_enabled=job.preserve and is_pass_fx_dump_enabled(),
        pre_aot_pass_mutations=pre_aot_pass_mutations,
    )

    inline_invoke_subgraph_pass = InlineInvokeSubgraph(config)
    flex_document_route_pass = FlexAttentionDocumentRoute(config)
    flex_lowering_pass = FlexAttentionNKILowering(config)
    flex_attention_pass = FlexAttentionLegalization(config)
    functionalize_pass = FunctionalizeCopyInplacePass(config)
    fold_zero_size_pass = FoldZeroSizeTensors(config)
    legalize_bool_scalars_pass = LegalizeBoolScalars(config)
    # Runs before LegalizeIndexIndices so the negative-index normalization
    # in that pass covers the rewritten aten.index_put nodes.
    rewrite_row_scatter_add_pass = RewriteRowScatterAdd(config)
    legalize_index_indices_pass = LegalizeIndexIndices(config)
    remove_none_outputs = RemoveNoneOutputs(config)
    replace_device_mesh = ReplaceDeviceMeshPlaceholders(config)
    remove_unused_opaque_inputs = RemoveUnusedOpaqueInputs(config)
    collective_legalization = CollectiveLegalization(config)
    dtensor_redistribute = DTensorRedistributeOptimization(config)

    # Vocab sharding SPMD passes
    shard_injection = ShardIndexInjection(config)
    vocab_sharding = VocabShardingSPMD(config)
    spmd_vocab_passes = [shard_injection, vocab_sharding]
    index_put_one_hot = IndexPutOneHotMatmul(config)

    passes = [
        # First, so that the other passes see the ops of the inlined region bodies.
        inline_invoke_subgraph_pass,
        flex_document_route_pass,
        flex_lowering_pass,
        flex_attention_pass,
        functionalize_pass,
        # After functionalization, so that every candidate node is a functional op.
        fold_zero_size_pass,
        legalize_bool_scalars_pass,
        rewrite_row_scatter_add_pass,
        # Before LegalizeIndexIndices, so that the one-hot sum sees the original indices.
        index_put_one_hot,
        legalize_index_indices_pass,
        remove_none_outputs,
        replace_device_mesh,
        remove_unused_opaque_inputs,
        dtensor_redistribute,  # Before collective legalization
        *spmd_vocab_passes,
        collective_legalization,
    ]
    undeclared = [type(p).__name__ for p in passes if p.runs_on_region_bodies is None]
    if undeclared:
        raise RuntimeError(
            f"Post-AOT passes {undeclared} do not set runs_on_region_bodies. Set it to True "
            "if the pass changes only single nodes, else to False."
        )
    pm = RecompileOncePassManager(
        passes=passes,
        run_checks_after_each_pass=True,
        suppress_check_failures=False,
    )
    pass_result = pm(gm)
    if not inline_invoke_subgraph():
        # The passes that change only single nodes also run on the outlined bodies.
        run_on_invoke_subgraph_bodies(
            pass_result.graph_module, [p for p in passes if p.runs_on_region_bodies]
        )

    analysis_results = {
        "pass_mutations": config.pass_mutations,
    }

    return PostAOTProcessingResults(pass_result.graph_module, analysis_results)
