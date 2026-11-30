"""Dynamo skip registry — tests that cannot run on Neuron."""

from tests.pytorch_tests_native.neuron_test_registry import SkipGroup
from tests.pytorch_tests_native.skip_registry import skipped_tests as s

SKIP_GROUPS: list[SkipGroup] = [
    SkipGroup(
        reason=(
            "[PT2.13] Hangs indefinitely under torch.compile(neuron): one xdist worker"
            " stalls on this test forever, holding the dynamo suite at 99% until the"
            " ~70-min job timeout (KeyboardInterrupt). Deterministic — the sole"
            " started-but-never-finished test across full runs."
        ),
        tests=[
            "test_exception_contract.py::*::test_compile_preserves_index_error",
        ],
    ),
    SkipGroup(
        reason="Test subprocess timeout on Neuron (exceeds 600s limit)",
        tests=[
            "TestFxGraphRunnableMultiProcessGroup::test_multiple_process_groups",
        ],
    ),
    SkipGroup(
        reason=("[PT2.11] Worker crash on Neuron during logging source-tracing test."),
        tests=[
            "test_trace_source_if_stmt",
        ],
    ),
    SkipGroup(
        reason=(
            "StableHLO broadcast_in_dim requires static shapes,"
            " Neuron does not support unbounded dynamism"
        ),
        tests=s.DYNAMO_DYNAMIC_SHAPES_UNSUPPORTED,
    ),
    SkipGroup(
        reason=(
            "[PT2.11] Torch-MLIR lowering gap: failed to legalize unresolved"
            " materialization from 'index' to 'tensor<i64>' for dynamic shape"
            " broadcasting in Inductor repros."
        ),
        tests=[
            "test_inductor_dynamic_shapes_broadcasting",
        ],
    ),
    SkipGroup(
        reason=("Symbolic handling unsupported"),
        tests=s.DYNAMO_SYMBOLIC_HANDLING_UNSUPPORTED,
    ),
    SkipGroup(
        reason=("Higher-order operation 'cond' not implemented in the FxImporter"),
        tests=s.DYNAMO_CONDITIONAL_BRANCHING_UNSUPPORTED,
    ),
    SkipGroup(
        reason=(
            "[PT2.11] Higher-order operation 'with_effects' not implemented in the"
            " FxImporter. Inserted by Dynamo's leaf-function decorator for tracking"
            " effect tokens; needs a passthrough/strip pass or FxImporter handler."
        ),
        patterns=[
            "test_leaf_function_*",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.11] CUDA-specific tests that assume CUDA device_type or rely on"
            " CUDA-only APIs/semantics with no Neuron equivalent (torch.cuda"
            " stream/event APIs, torch.autocast(\"cuda\"), hardcoded 'cuda'"
            " assertions). Not applicable to Neuron."
        ),
        tests=s.DYNAMO_CUDA_SPECIFIC_UNSUPPORTED,
    ),
    SkipGroup(
        reason=(
            "Tests run under dynamic=True, which makes scalar operands SymInts and"
            " tensor shapes symbolic. "
        ),
        tests=[
            "*DecoratorTests::test_nonstrict_trace_tuple_and_sym_int_output*",
            "ExportTests::test_dupes_and_bypass_reorder_with_non_tensor_arg",
            "ExportTests::test_dupes_and_bypass_reorder_with_non_tensor_arg_with_aten_graph",
            "ExportTests::test_dupes_and_bypass_with_non_tensor_arg",
            "ExportTests::test_dupes_and_bypass_with_non_tensor_arg_with_aten_graph",
            "ExportTests::test_dupes_and_bypass_with_non_tensor_output",
            "ExportTests::test_dupes_and_bypass_with_non_tensor_output_with_aten_graph",
            "*FunctionTests::test_pos*",
            "InlineAndInstallExportTests::test_dupes_and_bypass_reorder_with_non_tensor_arg_inline_and_install",
            "InlineAndInstallExportTests::test_dupes_and_bypass_reorder_with_non_tensor_arg_with_aten_graph_inline_and_install",
            "InlineAndInstallExportTests::test_dupes_and_bypass_with_non_tensor_arg_inline_and_install",
            "InlineAndInstallExportTests::test_dupes_and_bypass_with_non_tensor_arg_with_aten_graph_inline_and_install",
            "InlineAndInstallExportTests::test_dupes_and_bypass_with_non_tensor_output_inline_and_install",
            "InlineAndInstallExportTests::test_dupes_and_bypass_with_non_tensor_output_with_aten_graph_inline_and_install",
            "*MiscTests::test_dynamic_shapes_as_strided*",
            "*MiscTests::test_make_contiguous_strides_for_under_compile*",
            "*ReproTests::test_add_sub_alpha_out*",
            "*ReproTests::test_addr_alpha_beta_out*",
            "*ReproTests::test_dynamic_shape_disable_duck_size*",
            "*UnspecTests::test_unspec_float_precision*",
            "SubclassTests::test_tensor_subclass_TwoTensor_nested",
            "TestTwoTensorSubclass::test_tensor_subclass_TwoTensor_nested",
        ],
    ),
    SkipGroup(
        reason=(
            "Scalar operands become SymInts via automatic dynamic (a scalar value"
            " changes across calls, triggering recompilation with a symbolic int)."
        ),
        tests=[
            "*DictTests::test_dict_tag_guard*",
            "*DictTests::test_mapping_proxy_existing*",
            "*FunctionTests::test_dict_tuple_lazy_guard*",
            "*MiscTests::test_itertools_infinite_count*",
            "*ReproTests::test_guard_with_tuple_mutation*",
        ],
    ),
    SkipGroup(
        reason=(
            "[PT2.11] Segmentation fault on Neuron. These tests crash the worker"
            " process during execution."
        ),
        tests=s.DYNAMO_SEGMENTATION_FAULT,
    ),
    SkipGroup(
        reason=(
            "Dynamo regression test for tensor metadata segfault"
            " (pytorch/pytorch#180741). Test repros the segfault scenario on"
            " Neuron and crashes the worker."
        ),
        tests=[
            "test_repros.py::*ReproTests::test_guard_tag_safe_tensor_metadata_segfault*",
        ],
    ),
    SkipGroup(
        reason=(
            "Triton not available on Neuron backend. These decomposition-numerics"
            " tests call pytest.xfail('Triton not available') at runtime; Neuron"
            " has no Triton backend, so skip them rather than record a runtime"
            " xfail that can never flip to pass."
        ),
        tests=[
            "TestDynamoDecompositionsNumericsNEURON::test_add_scalar_alpha_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_add_tensor_alpha_fma_matches_aten_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_add_tensor_alpha_numerics_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcdiv__backward_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcdiv__tensor_value_backward_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcdiv_tensor_value_numerics_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcmul__backward_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcmul__tensor_value_backward_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcmul_scalar_value_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcmul_tensor_value_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcmul_tensor_value_numerics_neuron",
            "TestDynamoDecompositionsNumericsNEURON::test_addcmul_value_1_fma_matches_aten_neuron",
        ],
    ),
    SkipGroup(
        reason=(
            "neuronx-cc rejects a dynamic shape (error NCC_EMOD025). Each test"
            " compiles a graph that has an unbounded parameter dimension, for"
            " example f32[?] or s64[?,?]. The Neuron compiler needs static shapes."
            " These tests cannot pass, so skip them."
        ),
        tests=[
            "FunctionTests::test_foreach_norm_inf_dynamic",
            "NestedGraphBreaksFunctionTests::test_foreach_norm_inf_dynamic_nested_graph_breaks",
            "MiscTests::test_dim_order",
            "MiscTests::test_item_changes_new_shape",
            "NestedGraphBreaksMiscTests::test_item_changes_new_shape_nested_graph_breaks",
            "NestedGraphBreaksDefaultsTests::test_is_tensor_tensor_nested_graph_breaks",
            "ReproTests::test_randint_out_dynamic",
            "NestedGraphBreaksReproTests::test_randint_out_dynamic_nested_graph_breaks",
        ],
    ),
    SkipGroup(
        reason=(
            "neuronx-cc cannot convert the StableHLO module to HLO (error"
            " NCC_EMOD023). Each test asks for symbolic sizes: maybe_mark_dynamic,"
            " mark_dynamic, dynamic=True, or assume_static_by_default=False. The"
            " Neuron compiler needs static shapes, so these tests cannot pass."
        ),
        tests=[
            "test_dicts.py::DictTests::test_canonical_graph_overlapping_unsqueeze_with_mutation",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksDictTests::test_canonical_graph_overlapping_unsqueeze_with_mutation_nested_graph_breaks",
            "test_misc.py::MiscTests::test_check_compiles_when_predicate_true_and_message_module_level_fn",
            "test_misc.py::MiscTests::test_check_compiles_when_predicate_true_and_message_non_str_constant",
            "test_misc.py::MiscTests::test_check_compiles_when_predicate_true_and_message_string",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksMiscTests::test_check_compiles_when_predicate_true_and_message_module_level_fn_nested_graph_breaks",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksMiscTests::test_check_compiles_when_predicate_true_and_message_non_str_constant_nested_graph_breaks",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksMiscTests::test_check_compiles_when_predicate_true_and_message_string_nested_graph_breaks",
            "test_modules.py::NNModuleTests::test_lazy_module_symbolic_shapes",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksNNModuleTests::test_lazy_module_symbolic_shapes_nested_graph_breaks",
            "test_nb_power.py::TestNbPower::test_pow_symnode_and_int",
            "test_repros.py::ReproTests::test_metaclass_descriptor",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_metaclass_descriptor_nested_graph_breaks",
            "test_unspec.py::UnspecTests::test_module_random_random_fullgraph",
            "test_unspec.py::UnspecTests::test_random_module_seed_shuffle",
            "test_unspec.py::UnspecTests::test_random_module_shuffle_sample",
            "test_unspec.py::UnspecTests::test_random_object_sample",
            "test_unspec.py::UnspecTests::test_random_object_shuffle",
        ],
    ),
    SkipGroup(
        reason=(
            "Inductor-, CUDA- or triton-specific. Each test asserts something that"
            " only Inductor or a CUDA device produces, or calls Inductor or a CUDA"
            " API directly. The Neuron backend does not run Inductor, and Inductor"
            " has no 'neuron' device. These tests cannot pass on Neuron. Skip them."
        ),
        tests=[
            # Assert Inductor log records (debug, info, WON'T CONVERT, kernel
            # code, output code, partitioned scatter).
            "test_logging.py::LoggingTests::test_inductor_debug",
            "test_logging.py::LoggingTests::test_inductor_error",
            "test_logging.py::LoggingTests::test_inductor_info",
            "test_logging.py::LoggingTests::test_kernel_code",
            "test_logging.py::LoggingTests::test_output_code",
            "test_logging.py::PartitionedScatterLoggingTests::test_partitioned_scatter",
            # Expects the Inductor and AOT autograd cache artifacts in the
            # structured trace.
            "test_structured_trace.py::StructuredTraceTest::test_dump_file",
            # Inductor post-grad pass config inside an invoke_subgraph HOP.
            "test_regional_inductor.py::RegionalInductorInvokeSubgraphTests::test_normal_inductor_hop_subgraph_uses_nested_post_grad_config",
            # Asserts the Inductor generated_kernel_count after save and load.
            "test_modules.py::OptimizedModuleTest::test_save_and_load_inductor",
            # Compiled autograd and backend override rules call Inductor
            # directly, and Inductor has no 'neuron' device (KeyError).
            "test_backward_higher_order_ops.py::BackwardHigherOrderOpTests::test_invoke_in_pt2_compiled_autograd_side_effect",
            "test_debug_utils.py::TestBackendOverrideIntegrationNEURON::test_multiple_rules_neuron",
            # CUDA-only APIs: torch._C._cuda_resetPeakMemoryStats and
            # torch.cuda.get_device_properties.
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_mem_leak_guards_nested_graph_breaks",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksFunctionTests::test_get_device_properties_tensor_device_nested_graph_breaks",
            # The AOT stream pass estimates transfer time with the triton GPU
            # driver (get_dram_gbps), which has no active driver here.
            "test_streams.py::TestStreams::test_stream_backward_simple",
            # Dynamo emits streams.sync_dealloc only for cuda and xpu tensors
            # (InstructionTranslator._maybe_emit_sync_dealloc).
            "test_streams.py::TestStreams::test_del_attr_multi_stream_sync_dealloc",
            "test_streams.py::TestStreams::test_del_multi_stream_sync_dealloc",
            "test_streams.py::TestStreams::test_del_subscr_multi_stream_sync_dealloc",
        ],
    ),
    SkipGroup(
        reason=(
            "Each test calls torch.compile(backend='eager') and asserts behavior"
            " that only a non-AOT backend has: functorch transform tracing, vmap"
            " recompile errors and guards, custom backend errors, the exact"
            " exception or error message, or the eager GraphModule.forward frame"
            " in the bytecode debugger. The harness redirects 'eager' to the"
            " AOT-autograd-based neuron backend. Each test fails the same way with"
            " the redirect pointed at aot_eager on CPU tensors, and passes with no"
            " redirect. The failure comes from AOT autograd, not from Neuron. Skip"
            " them."
        ),
        tests=[
            "test_autograd_function.py::AutogradFunctionFunctorchTests::test_old_style_autograd_function_with_grad_compiled",
            "test_backends.py::TestCustomBackendAPI::test_backend_recompilation",
            "test_backends.py::TestDefaultBackend::test_set_default_backend",
            "test_bytecode_debugger.py::TestBytecodeDebugger::test_stack_command",
            "test_bytecode_debugger.py::TestBytecodeDebugger::test_stack_variable_access",
            "test_ctx_manager.py::CtxManagerTests::test_functorch_get_dynamic_layer_stack_depth",
            "test_ctx_manager.py::CtxManagerTests::test_functorch_low_level_gb_False",
            "test_ctx_manager.py::CtxManagerTests::test_functorch_low_level_gb_True",
            "test_ctx_manager.py::CtxManagerTests::test_functorch_low_level_jvp_gb_True",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksCtxManagerTests::test_functorch_get_dynamic_layer_stack_depth_nested_graph_breaks",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksCtxManagerTests::test_functorch_low_level_gb_False_nested_graph_breaks",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksCtxManagerTests::test_functorch_low_level_gb_True_nested_graph_breaks",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksCtxManagerTests::test_functorch_low_level_jvp_gb_True_nested_graph_breaks",
            "test_higher_order_ops.py::FuncTorchHigherOrderOpTests::test_compile_vmap_compiled_fn_jacrev_has_aux",
            "test_higher_order_ops.py::FuncTorchHigherOrderOpTests::test_vmap_recompile_different_config",
            "test_higher_order_ops.py::FuncTorchHigherOrderOpTests::test_vmap_recompile_same_config",
            "test_higher_order_ops.py::FuncTorchHigherOrderOpTests::test_vmap_recompile_with_randomness",
            "test_higher_order_ops.py::HigherOrderOpVmapGuardTests::test_emit_functorch_guard_if_active",
            "test_higher_order_ops.py::HigherOrderOpVmapGuardTests::test_vmap_grad_vmap_guard_fail",
            "test_higher_order_ops.py::HigherOrderOpVmapGuardTests::test_vmap_guard_fail",
            "test_higher_order_ops.py::HigherOrderOpVmapGuardTests::test_vmap_guard_fail_different_state",
            "test_higher_order_ops.py::HigherOrderOpVmapGuardTests::test_vmap_recompile_different_states",
            "test_nested_graph_breaks_wrapped.py::NestedGraphBreaksReproTests::test_trace_functional_tensor_with_nested_graph_breaks",
            "test_subclasses.py::SubclassTests::test_tensor_subclass_tensor_metadata_requires_custom_guard",
        ],
    ),
    SkipGroup(
        reason=(
            "neuronx-cc cannot convert the StableHLO module to HLO (error"
            " NCC_EMOD023). Each test builds a dynamic or data-dependent shape"
            " graph (automatic dynamic, unbacked SymInts, or a shape taken from"
            " tensor values). The StableHLO then has dynamic-shape operations that"
            " HLO does not support. The Neuron compiler needs static shapes, so"
            " these tests cannot pass. Skip them."
        ),
        tests=[
            "DefaultsTests::test_is_vmapped_mutated_tensor_tensor",
            "NestedGraphBreaksDefaultsTests::test_is_vmapped_mutated_tensor_tensor_nested_graph_breaks",
            "MiscTests::test_bound_shape_checks",
            "ReproTests::test_ones_out_dynamic",
            "NestedGraphBreaksReproTests::test_ones_out_dynamic_nested_graph_breaks",
            "ReproTests::test_zeros_out_dynamic",
            "NestedGraphBreaksReproTests::test_zeros_out_dynamic_nested_graph_breaks",
            "ReproTests::test_unsqueeze_mul_strides",
            "UnspecTests::test_exponential",
            "NestedGraphBreaksUnspecTests::test_exponential",
            "NestedGraphBreaksUnspecTests::test_exponential_nested_graph_breaks",
            "UnspecTests::test_argmin_coerces_symint_to_intlist_spec",
            "UnspecTests::test_mark_unbacked",
            "UnspecTests::test_mark_unbacked_channels_last",
            "ViewTests::test_tensor_view_with_tensor_args",
            "ViewTests::test_tensor_view_with_tensor_shape_params",
            "ViewTests::test_torch_reshape_with_tensor_shape_params",
            "ViewTests::test_view_with_tensor_shape_params",
        ],
    ),
    SkipGroup(
        reason=(
            "These tests are xfailed upstream with @unittest.expectedFailure"
            " (including xfailIfPy314Plus and the expected-failure lists of"
            " test_nested_graph_breaks_wrapped.py). The failure is a known"
            " upstream PyTorch/Dynamo limitation and is device-independent."
        ),
        tests=[
            "ComplexTests::test_incorrect_aliasing_semantics",
            "DictTests::test_dict_construct_from_mapping_like",
            "EnumTests::test_metaclass_custom_call",
            "FunctionTests::test_itertools_islice_intlike",
            "FunctionTests::test_partials_hasattr_set_attr",
            "GeneratorTests::test_cleanup_throw",
            "GeneratorTests::test_reconstruct_generator_tensor_mutation",
            "GeneratorTests::test_zip_generator_2",
            "GetItemTests::test_dict_unhashable_key",
            "FuncTorchHigherOrderOpTests::test_vmap_side_effects_append_input",
            "IdTests::test_id_dict_key_only_no_guard",
            "InstallParamsWhenExport::test_user_defined_object",
            "MiscTests::test_numpy_ufunc_out_graph_break",
            "MiscTests::test_raise_guard_partial_constraint_across_break",
            "MiscTests::test_return_obj___build_class__",
            "MiscTests::test_typing_union_new_syntax_reconstruct",
            "NestedGraphBreakTests::test_nested_decorated_function",
            "NestedGraphBreakTests::test_nested_graph_break_in_custom_ctx_manager_init",
            "ReproTests::test_lru_cache_tracing",
            "ReproTests::test_maml_item_capture",
            "ReproTests::test_method_dunder_dict_setitem",
            "ReproTests::test_primtorch_no_graph_break",
            "TestSqConcat::test_user_defined_deque_concat",
            "TestSqConcat::test_user_defined_deque_inplace_concat",
            "SubclassTests::test_recompile_with_symbool_inputs",
            "TestTwoTensorSubclass::test_tensor_subclass_TwoTensor_return_multiple",
            "UnspecTests::test_builtin_max_min",
            "UnspecTests::test_specializing_numpy_float_in_control_flow",
            "TestSlotsFromCPython::test_slots_special2_classcell",
            "TestSpecialMethodContainsRegressions::test_contains_property_attribute_error_propagates",
            "CtxManagerTestsDeviceNEURON::test_stream_across_graph_break_neuron",
            "CtxManagerTestsDeviceNEURON::test_stream_context_manager2_neuron",
            "ExportTests::test_export_with_args_with_default_tensor",
            "ExportTests::test_export_with_args_with_default_tuple",
            "ExportTests::test_export_with_kwargs_with_default_tensor",
            "ExportTests::test_export_with_kwargs_with_default_tuple",
            "TestGeneratorCoroutine::test_throw_non_exception_is_type_error",
            "TestGeneratorPEP::test_recursive_inorder_tree",
            "TestSubgeneratorDelegation::test_throw_into_iterator_without_throw",
            "InlineAndInstallExportTests::test_export_with_args_with_default_tensor_inline_and_install",
            "InlineAndInstallExportTests::test_export_with_args_with_default_tuple_inline_and_install",
            "InlineAndInstallExportTests::test_export_with_kwargs_with_default_tensor_inline_and_install",
            "InlineAndInstallExportTests::test_export_with_kwargs_with_default_tuple_inline_and_install",
            "TestSpecialMethodIterLookup::test_iter_property_attribute_error_no_getitem",
            "TestSpecialMethodIterLookup::test_iter_property_attribute_error_with_getitem",
            "NestedGraphBreaksDecoratorTests::test_compile_staticmethod_caching_precompile_nested_graph_breaks",
            "NestedGraphBreaksDecoratorTests::test_fullgraph_eval_frame_override_nested_graph_breaks",
            "NestedGraphBreaksDecoratorTests::test_torch_guards_stack_frame_register_inlining_disable_nested_graph_breaks",
            "NestedGraphBreaksDefaultsTests::test_frozenset_reconstruction2_nested_graph_breaks",
            "NestedGraphBreaksDictTests::test_dict_construct_from_mapping_like_nested_graph_breaks",
            "NestedGraphBreaksFunctionTests::test_itertools_islice_basic_ops_nested_graph_breaks",
            "NestedGraphBreaksFunctionTests::test_itertools_islice_intlike_nested_graph_breaks",
            "NestedGraphBreaksFunctionTests::test_partials_hasattr_set_attr_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_compare_shapes_with_constant_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_dynamo_cache_move_to_front_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_dynamo_reset_clears_cache_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_fail_on_recompile_error_message_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_flat_name_to_original_fqn_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_get_cache_entry_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_guard_failure_fn2_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_guard_failure_fn_shape_control_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_guard_filter_fn_by_name_and_value_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_guard_sym_node_fstring_when_used_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_nested_closure_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_numpy_ufunc_out_graph_break_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_precompile_entries_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_precompile_entry_hit_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_precompile_fail_on_recompile_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_raise_guard_partial_constraint_across_break_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_replay_side_effects_config_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_replay_side_effects_model_attr_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_return_obj___build_class___nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_torch_guards_stack_frame_register_inlining_deep_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_torch_guards_stack_frame_register_inlining_nested_graph_breaks",
            "NestedGraphBreaksMiscTests::test_typing_union_new_syntax_reconstruct_nested_graph_breaks",
            "NestedGraphBreaksReproTests::test_lru_cache_tracing_nested_graph_breaks",
            "NestedGraphBreaksReproTests::test_maml_item_capture_nested_graph_breaks",
            "NestedGraphBreaksReproTests::test_method_dunder_dict_setitem_nested_graph_breaks",
            "NestedGraphBreaksReproTests::test_primtorch_no_graph_break_nested_graph_breaks",
            "NestedGraphBreaksReproTests::test_udf_classes_reconstruction_nested_graph_breaks",
            "NestedGraphBreaksSubGraphTests::test_resume_paths_join_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test___contains___nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test___getitem___nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test___iter___nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_binop_add_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_binop_imul_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_cmp_eq_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_cmp_greater_than_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_cmp_greater_than_or_equal_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_cmp_less_than_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_cmp_less_than_or_equal_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_cmp_ne_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_count_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_index_nested_graph_breaks",
            "NestedGraphBreaksTupleTests::test_list_mul_constant_tuple_nested_graph_breaks",
            "NestedGraphBreaksUnspecTests::test_builtin_max_min",
            "NestedGraphBreaksUnspecTests::test_builtin_max_min_nested_graph_breaks",
            "NestedGraphBreaksUnspecTests::test_specializing_numpy_float_in_control_flow",
            "NestedGraphBreaksUnspecTests::test_specializing_numpy_float_in_control_flow_nested_graph_breaks",
            "NestedGraphBreaksUnspecTests::test_unspecialized_float_multiply_precision",
            "TpReprTests::test_user_defined_opaque_repr_descriptor_raises_type_error",
            "TestSqConcat::test_user_defined_list_inplace_concat",
            "TpStrUserDefinedTests::test_user_defined_opaque_str_descriptor_raises_type_error",
        ],
    ),
    SkipGroup(
        reason=(
            "index_fill backward requires aten._unique, which has a dynamic output"
            " shape (the count of unique indices is data-dependent)."
        ),
        tests=[
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_fill_neuron_bfloat16",
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_fill_neuron_float16",
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_fill_neuron_float32",
            "TestTensorMetaPropNEURON::test_inplace_ops_propagate_requires_grad_metadata_index_fill_neuron_float64",
        ],
    ),
    SkipGroup(
        reason=(
            "Data-dependent or dynamic tensor shape. Each test builds an unbacked"
            " SymInt or a data-dependent shape (.item(), nonzero, argwhere,"
            " unique_consecutive, mark_unbacked, mark_dynamic). neuronx-cc needs"
            " static shapes, so the graph cannot compile. Skip them."
        ),
        tests=s.DYNAMO_DATA_DEPENDENT_DYNAMIC_SHAPE,
    ),
]
