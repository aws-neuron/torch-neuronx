from tests.pytorch_tests_native.neuron_test_registry import SkipGroup
from tests.pytorch_tests_native.skip_registry import xfail_tests as x

XFAIL_GROUPS: list[SkipGroup] = [
    SkipGroup(
        reason=(
            "[test inputs] Optimized NKL RNG exposes input-sensitive numerical"
            " comparisons. TODO: stabilize test inputs and review reference precision, then"
            " remove these xfails."
        ),
        tests=[
            "test_dynamo_ops.py::TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_div_no_rounding_mode_neuron_float32",
            "test_dynamo_ops.py::TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_true_divide_neuron_float32",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.11] test_inplace_ops: Numerical tolerance mismatch on Neuron"
            " hardware. Gradient metadata propagation differs from CPU reference"
            " on bfloat16/float16 for various inplace ops (fmod, lerp, etc.)."
        ),
        tests=x.DYNAMO_INPLACE_METADATA_PROPAGATION,
    ),
    SkipGroup(
        reason=(
            "[PT2.11] Test expects RuntimeError under FakeTensorMode that the"
            " Neuron backend does not raise (compilation succeeds instead)."
        ),
        tests=[
            "test_fake_tensor_mode_raises_error",
        ],
    ),
    # TODO: Upstream fix needed - tests assert on log messages, which are different
    #   for neuron backend because of differences in the callstack or backend function
    #   itself
    SkipGroup(
        reason=(
            "Error/log message format mismatch: Neuron backend produces "
            "extra stack frames in graph-break and error messages"
        ),
        tests=x.DYNAMO_ERROR_LOG_FORMAT_MISMATCH,
    ),
    SkipGroup(
        reason=("Test output includes device='neuron:0' in string " "representation"),
        tests=[
            "ReorderLogsTests::test_constant_mutation",
        ],
    ),
    # TODO: Upstream fix needed - test input/output devices will mismatch
    #   with the devices of results from the neuron backend
    SkipGroup(
        reason="index_put: Non-scalar tensor on cpu device, expected neuron",
        tests=[
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_put_neuron_bfloat16",
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_put_neuron_float16",
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_put_neuron_float32",
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_put_neuron_float64",
        ],
    ),
    SkipGroup(
        reason=(
            "Device mismatch: test expects cpu output but gets neuron:0 "
            "(autocast cpu graph break)"
        ),
        tests=[
            "DynamicShapesCtxManagerTests::test_autocast_cpu_graph_break_inner_fn_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Gradient device mismatch: neuron gradient assigned " "to cpu tensor"),
        tests=x.DYNAMO_GRADIENT_NEURON_TO_CPU,
    ),
    SkipGroup(
        reason="Device mismatch: mixed neuron:0 and cpu tensors",
        tests=[
            "DynamicShapesFunctionTests::test_itertools_compress_tensors_dynamic_shapes",
        ],
    ),
    # TODO: Upstream fix needed - test hardcodes cuda-specific behavior
    #   that must be modified to be device-agnostic
    SkipGroup(
        reason=("Neuron stream/event type mismatch in CUDA " "stream/event tests"),
        tests=x.DYNAMO_STREAM_EVENT_TYPE_MISMATCH,
    ),
    SkipGroup(
        reason="Test requires CUDA driver (record_stream / stream backward)",
        tests=[
            "TestStreams::test_record_stream_problem_basic",
            "TestStreams::test_record_stream_problem_interleaved",
        ],
    ),
    SkipGroup(
        reason="Hardcoded CUDA device reference: test uses .to('cuda') directly",
        tests=[
            "DynamicShapesFunctionTests::test_get_device_properties_tensor_device_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=(
            "Torch-MLIR scalar-tensor type mismatch: aten.add.Tensor/aten.mul.Tensor "
            "operand must be a Torch tensor type but got a scalar"
        ),
        tests=x.DYNAMO_SCALAR_TENSOR_TYPE_MISMATCH,
    ),
    SkipGroup(
        reason=("Torch-MLIR unresolved materialization between i64 and tensor<i64> types"),
        tests=x.DYNAMO_UNRESOLVED_MATERIALIZATION_I64,
    ),
    SkipGroup(
        reason=("Torch-MLIR return type mismatch: tensor<i64> vs i64"),
        tests=[
            "DynamicShapesAotAutogradFallbackTests::test_aot_autograd_expand_mutation_backwards_dynamic_shapes",
            "DynamicShapesAotAutogradFallbackTests::test_aot_autograd_expand_mutation_functionalizes_dynamic_shapes",
            "DynamicShapesReproTests::test_intermediate_leaf_requires_grad_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR reduction region element-type mismatch in select_scatter"),
        tests=[
            "DynamicShapesReproTests::test_select_scatter_mixed_dtype_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR stablehlo.scatter dimension bounds mismatch"),
        tests=[
            "DynamicShapesReproTests::test_setitem_tensor_prop_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=(
            "Gradient device mismatch: CompiledFunctionBackward returns "
            "gradients on neuron:0 but framework expects cpu"
        ),
        tests=x.DYNAMO_GRADIENT_DEVICE_MISMATCH,
    ),
    SkipGroup(
        reason=("Device mismatch: mixed neuron:0 and cpu tensors"),
        tests=x.DYNAMO_DEVICE_MISMATCH_MIXED,
    ),
    SkipGroup(
        reason=("Torch-MLIR failed to legalize 'operator'" "operator missing from Torch dialect"),
        tests=x.DYNAMO_FAILED_TO_LEGALIZE_OPERATOR,
    ),
    SkipGroup(
        reason=(
            "Torch-MLIR failed to legalize runtime.assert"
            "Runtime asserts embedded in the graph are not supported"
        ),
        tests=x.DYNAMO_FAILED_TO_LEGALIZE_RUNTIME_ASSERT,
    ),
    SkipGroup(
        reason=("Torch-MLIR failed to legalize tensor.dim"),
        tests=x.DYNAMO_FAILED_TO_LEGALIZE_TENSOR_DIM,
    ),
    SkipGroup(
        reason=("Torch-MLIR failed to legalize constant.int"),
        tests=x.DYNAMO_FAILED_TO_LEGALIZE_CONSTANT_INT,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.Int"),
        tests=x.DYNAMO_LOWERING_FAILURE_ATEN_INT,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.gather"),
        tests=x.DYNAMO_LOWERING_FAILURE_ATEN_GATHER,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.add"),
        tests=x.DYNAMO_LOWERING_FAILURE_ATEN_ADD,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.zeros"),
        tests=x.DYNAMO_LOWERING_FAILURE_ATEN_ZEROS,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.scatter_add"),
        tests=x.DYNAMO_LOWERING_FAILURE_ATEN_SCATTER_ADD,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.cumsum"),
        tests=x.DYNAMO_LOWERING_FAILURE_ATEN_CUMSUM,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.uniform"),
        tests=[
            "DynamicShapesReproTests::test_tensor_uniform_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.ones"),
        tests=[
            "DynamicShapesReproTests::test_list_reverse_dynamic_shapes",
            "DynamicShapesReproTests::test_ones_out_dynamic_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.xlogy"),
        tests=x.DYNAMO_LOWERING_FAILURE_ATEN_XLOGY,
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.Float"),
        tests=[
            "*DefaultsTests::test_cast_tensor_single_elem*",
            "*UnspecTests::test_symfloat_to_tensor*",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.squeeze"),
        tests=[
            "DynamicShapesFunctionTests::test_unary_fold_op_dynamic_shapes",
            "DynamicShapesFunctionTests::test_tensor_type5_dynamic_shapes",
            "DynamicShapesMiscTests::test_scalar_tensor_is_equivalent_to_symint_argument_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR failed to legalize constant.bool"),
        tests=[
            "DynamicShapesMiscTests::test_unique_consecutive_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.view"),
        tests=[
            "DynamicShapesReproTests::test_view_dtype_overload_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR lowering failure at aten.mul"),
        tests=[
            "SubclassTests::test_tensor_subclass_TwoTensor_return_shape",
            "DynamicShapesReproTests::test_user_defined_iter_dynamic_shapes",
            "DynamicShapesReproTests::test_as_strided_on_base_with_mutation_works_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Torch-MLIR failed to legalize: aten.eq"),
        tests=[
            "DynamicShapesMiscTests::test_ne_operator_with_custom_graphbreak_eq_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("HOP 'auto_functionalized_v2' not implemented in the FxImporter"),
        tests=[
            "DynamicShapesMiscTests::test_out_variant_custom_op_dynamic_shapes",
            "*MiscTests::test_generate_trivial_abstract_impl*",
            "*MiscTests::test_out_variant_custom_op*",
            "NestedGraphBreakLoggingTests::test_nested_generic_ctx_mgr",
        ],
    ),
    SkipGroup(
        reason=(
            "The Neuron backend returns a neuron:0 gradient for a CPU input:"
            " CompiledFunctionBackward expected device cpu but got neuron:0"
        ),
        tests=[
            "*ActivationCheckpointingViaTagsTestsNEURON::test_region_activation_memory_budget_distinct_per_invoke_subgraph_raises_neuron*",
        ],
    ),
    SkipGroup(
        reason=("HOP 'control_deps' not implemented in the FxImporter"),
        tests=[
            "TestStreams*::test_event_synchronize_control_deps_e2e*",
            "TestStreams*::test_event_synchronize_e2e*",
            "TestStreams*::test_event_synchronize_inductor_lowering*",
            "TestStreams*::test_inductor_lowering*",
        ],
    ),
    SkipGroup(
        reason=("HOP 'run_and_save_rng_state' not implemented in the FxImporter"),
        tests=[
            "HOPCacheTests::test_checkpoint_with_dropout_caches_correctly",
        ],
    ),
    SkipGroup(
        reason=("HOP 'map_impl' not implemented in the FxImporter"),
        tests=[
            "DynamicShapesMiscTests::test_map_with_quantization_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Missing fx_graph_runnable payload"),
        tests=[
            "FxGraphRunnableTest::test_all_gather_collective",
            "FxGraphRunnableTest::test_basic_tensor_add",
            "FxGraphRunnableTest::test_broadcast_collective",
            "FxGraphRunnableTest::test_toy_model_basic",
        ],
    ),
    SkipGroup(
        reason=("AoTAutogradCache not supported: cache hit/miss count mismatch"),
        tests=x.DYNAMO_AOT_AUTOGRAD_CACHE_HIT_MISS,
    ),
    SkipGroup(
        reason=("Numerical precision mismatch on Neuron for inplace ops"),
        tests=x.DYNAMO_NUMERICAL_PRECISION_INPLACE_OPS,
    ),
    SkipGroup(
        reason=(
            "No recompile after a change to an overridden subclass method on Neuron. "
            "The expected TypeError does not occur."
        ),
        tests=x.DYNAMO_TO_COPY_DISPATCH_FAILURE,
    ),
    SkipGroup(
        reason=("Numerical precision or value mismatch on Neuron " "(non-inplace-op tests)"),
        tests=x.DYNAMO_NUMERICAL_PRECISION_NON_INPLACE,
    ),
    SkipGroup(
        reason="vmap recompile guard tests: RecompileError not raised on Neuron",
        tests=x.DYNAMO_VMAP_RECOMPILE_GUARD,
    ),
    SkipGroup(
        reason=("Test expects BackendCompilerFailed but Neuron backend " "does not raise it"),
        tests=[
            "AOTAutogradCacheBundledTests::test_compiled_autograd_bypass",
            "AOTAutogradCacheBundledTests::test_unsafe_mark_cacheable",
            "AOTAutogradCacheTests::test_compiled_autograd_bypass",
        ],
    ),
    SkipGroup(
        reason="Neuron backend wrapper is not picklable",
        tests=[
            "OptimizedModuleTest::test_save_and_load_all_backends",
            "OptimizedModuleTest::test_save_and_load_inductor",
        ],
    ),
    SkipGroup(
        reason="Neuron backend error: name 'sparsity' is not defined",
        tests=[
            "*HooksTests::test_functools_arg_vary*",
            "*HooksTests::test_intermediary_hooks_same_on_aot_eager*",
            "*HooksTests::test_intermediary_hooks_same_on_inductor*",
        ],
    ),
    SkipGroup(
        reason="Neuron NEFF param_num / output_idx out of bounds",
        tests=[
            "AOTAutogradCacheBundledTests::test_dtensor_cache_hit",
            "*MiscTests::test_builtin_abs*",
            "TestNestedTensor::test_basic_autograd",
        ],
    ),
    SkipGroup(
        reason="_copy_from_and_resize size mismatch on Neuron",
        tests=[
            "DynamicShapesReproTests::test_sort_out_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason="RecursionError: maximum recursion depth exceeded on Neuron",
        tests=[
            "DynamicShapesReproTests::test_tokenization_dynamic_shapes",
            "*MiscTests::test_sourceless_namedtuple*",
        ],
    ),
    SkipGroup(
        reason=("conv_transpose / functorch correctness failure on Neuron"),
        tests=[
            "ContextlibContextManagerTests::test_functorch_low_level_gb_False",
            "DynamicShapesNNModuleTests::test_conv_transpose_call_forward_directly_dynamic_shapes",
            "DynamicShapesNNModuleTests::test_conv_transpose_call_super_forward_directly_dynamic_shapes",
            "*NNModuleTests::test_conv_transpose_call_forward_directly*",
        ],
    ),
    SkipGroup(
        reason=("Neuron backend returns unexpected number of outputs " "or wrong error type"),
        tests=[
            "AotAutogradFallbackTests::test_mutation",
            "DynamicShapesAotAutogradFallbackTests::test_call_fn_with_non_const_inputs_aot_unsafe_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("Neuron ShardIndexInjection pass error for " "arange with float32 dtype"),
        tests=[
            "DynamicShapesMiscTests::test_arange_length_with_float32_dtype_dynamic_shapes",
            "*MiscTests::test_arange_length_with_float32_dtype*",
            "*UnspecTests::test_mark_unbacked_hint_consistency*",
        ],
    ),
    SkipGroup(
        reason=("Autograd engine stream assertion failure on Neuron"),
        tests=[
            "AOTAutogradCacheTests::test_aot_runtime_trace_joint",
        ],
    ),
    SkipGroup(
        reason=("Double backward error message mismatch on Neuron"),
        tests=[
            "DynamicShapesAotAutogradFallbackTests::test_double_backward_with_compile_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=(
            "execnet DumpError: can't serialize tensor or " "builtin_function_or_method with xdist"
        ),
        tests=[
            "DynamicShapesFunctionTests::test_compare_constant_and_tensor_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("FakeTensor / meta tensor device propagation failure " "on Neuron"),
        tests=[
            "DynamicShapesReproTests::test_inplace_add_from_meta_tensor_factory_dynamic_shapes",
            "*ReproTests::test_inplace_add_from_meta_tensor_factory*",
        ],
    ),
    SkipGroup(
        reason="HOP 'auto_functionalized_v2' not implemented in the FxImporter",
        tests=[
            "DynamicShapesMiscTests::test_generate_trivial_abstract_impl_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason=("CompiledFunctionBackward returns incorrect number " "of gradients on Neuron"),
        tests=[
            "DynamicShapesMiscTests::test_compile_with_userland_fake_tensor_mode_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason="Unsupported: Failed to convert args/kwargs to proxy",
        tests=[
            "DynamicShapesReproTests::test_issue164247_backend_eager_dynamic_shapes",
        ],
    ),
    SkipGroup(
        reason="Unsupported: Attempt to trace generator",
        tests=[
            "*HooksTests::test_post_acc_grad_hook*",
            "*ActivationCheckpointingViaTagsTestsNEURON::test_tags_must_save_tensor_that_has_backward_hook_neuron*",
        ],
    ),
    SkipGroup(
        reason="AoTAutogradCache not supported: cache hit/miss count mismatch",
        tests=[
            "AOTAutogradCacheBundledTests::test_fx_graph_cache_off",
            "AOTAutogradCacheTests::test_fx_graph_cache_off",
        ],
    ),
    SkipGroup(
        reason="Distributed rank not set",
        tests=[
            "FxGraphRunnableTest::test_all_reduce_collective",
            "TestFakeDistributed::test_all_gather_tensor_gather_dim_0",
            "TestFakeDistributed::test_all_gather_tensor_gather_dim_1_view_path",
            "TestFakeDistributed::test_all_gather_tensor_gather_dim_2_chunk_cat_path",
        ],
    ),
    SkipGroup(
        reason="Assertion failure on Neuron: multithread compile dynamic",
        tests=[
            "*MiscTests::test_multithread_compile_dynamic*",
        ],
    ),
    SkipGroup(
        reason="Expected RuntimeError not raised on Neuron",
        tests=[
            "*ReproTests::test_one_hot_bounds_check_compiled*",
            "*ActivationCheckpointingViaTagsTestsNEURON::test_region_activation_memory_budget_conflict_raises_neuron*",
            "*ActivationCheckpointingViaTagsTestsNEURON::test_region_activation_memory_budget_partial_annotation_raises_neuron*",
        ],
    ),
    SkipGroup(
        reason="Neuron backend compilation failure for NestedTensor unbind",
        tests=[
            "TestNestedTensor::test_unbind",
        ],
    ),
    SkipGroup(
        reason="Numerical or count mismatch on Neuron",
        tests=[
            "TestPackage::test_automatic_dynamo_graph_breaks_from_print_model_as_fn_device_cpu",
            "TestPackage::test_code_with_generator_device_cpu",
        ],
    ),
    SkipGroup(
        reason="Neuron compilation failure",
        tests=[
            "DynamicShapesAotAutogradFallbackTests::test_aot_autograd_expand_mutation_error_dynamic_shapes",
            "*FunctionTests::test_quantize_per_tensor*",
            "NbIntTests::test_tensor_float_dtype",
            "*ReproTests::test_fp8_qdq_repeated_modules_no_recompile*",
            "NestedGraphBreaksReproTests::test_fp8_qdq_repeated_modules_no_recompile_nested_graph_breaks",
        ],
    ),
    SkipGroup(
        reason="Unsupported: Failed to convert args/kwargs to proxy",
        tests=[
            "*ReproTests::test_issue164247_backend_eager*",
        ],
    ),
    SkipGroup(
        reason="Numerical precision mismatch on Neuron for float rounding",
        tests=[
            "UnspecTests::test_unspec_roundtrip_float_input",
        ],
    ),
    SkipGroup(
        reason=(
            "Neuron computes float64 in float32, so 1e20 * 1e20 overflows to inf. The"
            " compiled float64 output is a CPU tensor, so the comparison shows the overflow."
        ),
        tests=[
            "*UnspecTests::test_tensorfiy_python_scalars_2*",
        ],
    ),
    SkipGroup(
        reason=(
            "torch.compile graph capture fails on Neuron for dynamic ops"
            " (randint, isin, interpolate, module.to)."
        ),
        tests=[
            "MiscTestsDeviceNEURON::test_module_to_with_shared_weights_compile_neuron",
            "MiscTestsDeviceNEURON::test_randint_no_graphbreak_neuron",
            "MiscTestsDeviceNEURON::test_module_to_move_compile_neuron",
        ],
    ),
    SkipGroup(
        reason=(
            "CPU input tensor passed to a Neuron-compiled function. The"
            " executor's _prepare_inputs no longer accepts cpu tensors with"
            " fallback disabled (executor.py:121: tensor = inp.to(device_str))."
        ),
        tests=[
            "TestWrapInductorCompiledRegions::test_fake_tensor_mode_works",
            "*ActivationCheckpointingViaTagsTestsNEURON::test_frozen_dataclass_pytree_output_neuron*",
        ],
    ),
    SkipGroup(
        reason=(
            "TwoTensor subclass with nested differing sizes produces a"
            " graph whose instruction count exceeds neuronx-cc's"
            " 10,000,000 limit (NCC_EVRF007)."
        ),
        tests=[
            "SubclassTests::test_subclass_TwoTensor_nested_diff_sizes",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.13] Complex dtype (complex64) unsupported on the Neuron StableHLO"
            " backend. torch-mlir marks the complex-producing/consuming op illegal"
            " ('failed to legalize operation torch.operator'); conj/neg alias hit"
            " aten.ones_like dispatch failure. No complex support in the backend."
        ),
        tests=[
            "test_complex.py::ComplexTests::test_conj_alias",
            "test_complex.py::ComplexTests::test_neg_alias",
            "test_repros.py::*ReproTests::test_issue183886_istft_length_pads_in_fake_tensor*",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_issue183886_istft_length_pads_in_fake_tensor_nested_graph_breaks",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.13] pad_sequence with a mixed-dtype padding value produces a"
            " constant whose dtype the importer cannot handle: 'LLVM ERROR:"
            " unhandled type for getConstantWithGivenDtypeAndValue'."
        ),
        tests=[
            "test_repros.py::*ReproTests::test_pad_sequence_mixed_dtype_padding_value*",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_pad_sequence_mixed_dtype_padding_value_nested_graph_breaks",
        ],
    ),
    SkipGroup(
        reason=("[PT2.13] HOP 'with_effects' not implemented in the FxImporter"),
        tests=[
            "test_repros.py::*ReproTests::test_linalg_inv_singular_aot_eager_raises*",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_linalg_inv_singular_aot_eager_raises_nested_graph_breaks",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.13] aten::_thnn_fused_gru_cell not implemented for the Neuron"
            " backend (pad_packed_sequence graph break after packed GRU)."
        ),
        tests=[
            "test_repros.py::*ReproTests::test_pad_packed_sequence_graph_break_after_packed_gru*",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_pad_packed_sequence_graph_break_after_packed_gru_nested_graph_breaks",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.13] functorch low-level / autocast decorator: expected behavior"
            " not observed on Neuron ('False is not true')."
        ),
        tests=[
            "test_ctx_manager.py::CtxManagerTestsDeviceNEURON::test_autocast_decorator_neuron",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.13] Functionalization error 'x must not already be a functional"
            " tensor' when compiling under a functorch higher-order op."
        ),
        tests=[
            "test_higher_order_ops.py::FuncTorchHigherOrderOpTests::test_functionalize_compiled_fn_does_not_copy_dynamo_attrs",
        ],
    ),
    SkipGroup(
        reason=(
            "Subtest test: some subTest(case=...) cases are unsupported on Neuron"
            " and report SUBXFAIL. The xfail marker applies to the whole method."
        ),
        tests=[
            "MiscTests::test_new_tensor_break",
            "NestedGraphBreaksMiscTests::test_new_tensor_break_nested_graph_breaks",
        ],
    ),
    # ════════════════════════════════════════════════════════════════════
    #  PT 2.14: new tests from @onlyCUDA → @onlyAccelerator or new OpInfo
    # ════════════════════════════════════════════════════════════════════
    SkipGroup(
        reason=(
            "[PT 2.14] neuronx-cc compilation failure (NCC_EMOD023):"
            " StableHLO module contains ops not supported in HLO."
        ),
        tests=x.DYNAMO_NCC_EMOD023_COMPILATION_FAILURE,
    ),
    SkipGroup(
        reason=(
            "[PT 2.14] Dynamo graph structure assertion mismatch:"
            " Neuron backend generates different FX graph structure"
            " than what the test asserts."
        ),
        tests=x.DYNAMO_GRAPH_STRUCTURE_ASSERTION_MISMATCH,
    ),
    SkipGroup(
        reason=("[PT 2.14] Neuron backend compiler failure or device" " mismatch in Dynamo tests."),
        tests=[
            "dynamo/test_aot_autograd.py::AotAutogradFallbackTestsDeviceNEURON::test_partitioner_filters_symbool_saved_for_bw_neuron",
            "dynamo/test_nb_power.py::TestNbPower::test_pow_symnode_negative_exponent",
            "dynamo/test_subclasses.py::TestIssubclass::test_wrapper_subclass_vmap_compile",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT 2.14] Miscellaneous Dynamo test failures on Neuron:"
            " CUDA-specific tests, device guard, logging, numerical."
        ),
        tests=x.DYNAMO_MISC_FAILURES,
    ),
    SkipGroup(
        reason=(
            "[PT 2.14] Torch-MLIR lowering failure: 'torch.operator'"
            " marked illegal — grid_sampler_2d not supported on Neuron."
        ),
        tests=[
            "dynamo/test_repros.py::ReproTests::test_grid_sampler_2d_cpu_fallback_inductor",
            "dynamo/test_repros.py::ReproTests::test_grid_sampler_2d_cpu_fallback_backward",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT 2.14] neuronx-cc compilation failure or numerical"
            " mismatch on device-generalized ReproTests methods."
        ),
        tests=[
            "dynamo/test_repros.py::ReproTests::test_out_overload_channels_last",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT 2.14] Nested graph breaks wrapped variants of tests"
            " already xfailed in other dynamo groups. These are auto-"
            "generated by test_nested_graph_breaks_wrapped.py via"
            " make_test_cls_with_patches. Same root causes as originals."
        ),
        tests=x.DYNAMO_NESTED_GRAPH_BREAKS_WRAPPED,
    ),
    SkipGroup(
        reason=(
            "[PT 2.14] AOTAutograd does not support tracing graphs that"
            " mutate autocast state. Test uses torch.autocast with graph"
            " breaks; Neuron backend fails to compile the resulting graph."
        ),
        tests=[
            "dynamo/test_ctx_manager.py::CtxManagerTests::test__enter__exit_autocast_graph_break_explicit_dtype",
        ],
    ),
    SkipGroup(
        reason=(
            "Graph-break message only. Each test asserts Dynamo's own break"
            " reason inline. neuron_overrides redirects backend='eager' to"
            " 'neuron', so the Neuron block list breaks on torch.equal and"
            " torch.linalg.lstsq first and reports its own reason. The break"
            " still happens and fullgraph=True still raises Unsupported."
        ),
        tests=[
            "dynamo/test_error_messages.py::ErrorMessagesTest::test_data_dependent_operator2",
            "dynamo/test_error_messages.py::ErrorMessagesTest::test_dynamic_shape_operator_no_meta_kernel",
        ],
    ),
    SkipGroup(
        reason=(
            "NCC_EMOD023 after an automatic-dynamic recompile. Passes with"
            " automatic_dynamic_shapes=False."
        ),
        tests=[
            "dynamo/test_functions.py::FunctionTests::test_elipsis",
            "dynamo/test_nested_graph_breaks_wrapped.py::NestedGraphBreaksFunctionTests::test_elipsis_nested_graph_breaks",
            "dynamo/test_nested_graph_breaks_wrapped.py::NestedGraphBreaksFunctionTests::test_callable_class_nested_graph_breaks",
            "dynamo/test_nested_graph_breaks.py::NestedGraphBreakTests::test_tree_map_functools_partial_graph_break_preserves_structure",
            "dynamo/test_nested_graph_breaks.py::NestedGraphBreakTests::test_tree_map_no_grad_nested_fn_graph_break_preserves_structure",
            "dynamo/test_nested_graph_breaks.py::NestedGraphBreakTests::test_tree_map_no_grad_wrapped_graph_break_preserves_structure",
            "dynamo/test_nested_graph_breaks.py::NestedGraphBreakTests::test_tree_map_only_graph_break_preserves_structure",
        ],
    ),
    SkipGroup(
        reason=(
            "Fork test defect: NameError from a mis-merged test body in the" " fork (83f0242ff9)."
        ),
        tests=[
            "dynamo/test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_preserve_stride_with_clone_nested_graph_breaks",
        ],
    ),
    SkipGroup(
        reason=("pytest assertion rewriting adds graph breaks. Passes with" " --assert=plain."),
        tests=[
            "dynamo/test_error_messages.py::ErrorMessagesTest::test_assert_failure_in_generic_ctx_mgr",
        ],
    ),
]
