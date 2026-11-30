"""Device-free checks of the per-op lowering contract (op_contract.py).

The checks follow PyTorch patterns: an op is not both ``NATIVE`` and ``FALLBACK``, as
``make_fallback`` rejects an op that also has a decomposition, and ``test_decomp.py``
compares each decomposition with the ATen kernel on the same samples.
"""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from tests.neuron_dynamo_backend.op_contract_samples import (
    DECOMPOSITION_SAMPLES,
    ERROR_SAMPLES,
    NATIVE_KEPT,
    SAMPLES,
    compile_error_types,
)
from torch_neuronx.neuron_dynamo_backend import graph_break_ops, op_contract
from torch_neuronx.neuron_dynamo_backend.decompositions import (
    get_compile_decomposition_table,
    get_decomposition_table,
)

NATIVE = op_contract.native_contracts()
FALLBACK = op_contract.fallback_contracts()


def _flat(out):
    return list(out) if isinstance(out, tuple | list) else [out]


def _assert_same(got, ref):
    for g, r in zip(_flat(got), _flat(ref), strict=True):
        assert g.shape == r.shape and g.dtype == r.dtype
        if r.is_floating_point() or r.is_complex():
            torch.testing.assert_close(g, r, rtol=2e-6, atol=1e-6, equal_nan=True)
            if r.is_floating_point():  # the sign of a zero, which assert_close ignores
                zero = r == 0
                assert torch.equal(g[zero].signbit(), r[zero].signbit())
        else:
            assert torch.equal(g, r)


def test_every_contract_has_a_unique_name_and_a_sample_entry():
    names = [c.name for c in op_contract.CONTRACTS]
    assert len(names) == len(set(names))
    assert set(names) == set(SAMPLES)


@pytest.mark.parametrize("contract", NATIVE, ids=lambda c: c.name)
def test_native_contract_is_a_compile_decomposition(contract):
    assert contract.ref is not None and contract.overloads and not contract.callables
    compile_table = get_compile_decomposition_table()
    eager_table = get_decomposition_table()
    for op in contract.overloads:
        assert compile_table[op].__wrapped__ is contract.ref
        # The eager path applies the same handling in its own compute function.
        assert getattr(eager_table.get(op), "__wrapped__", None) is not contract.ref


@pytest.mark.parametrize("contract", FALLBACK, ids=lambda c: c.name)
def test_fallback_contract_breaks_the_graph(contract):
    assert contract.ref is None and not contract.overloads
    assert contract.callables or contract.methods
    for fn in contract.callables:
        assert contract in graph_break_ops._CONTRACT_BY_FN[fn]
    for name in contract.methods:
        assert contract in graph_break_ops._CONTRACT_BY_METHOD[name]


def test_no_op_is_both_native_and_fallback():
    native = {op.overloadpacket.__name__ for c in NATIVE for op in c.overloads}
    fallback = {getattr(fn, "__name__", "") for c in FALLBACK for fn in c.callables}
    fallback |= {m.rstrip("_") for c in FALLBACK for m in c.methods}
    assert not (native & fallback), native & fallback


@pytest.mark.parametrize("contract", NATIVE, ids=lambda c: c.name)
def test_native_reference_matches_aten_on_cpu(contract):
    table = get_compile_decomposition_table()
    for fn, args in SAMPLES[contract.name]:
        ref = fn(*args)
        traced = make_fx(fn, decomposition_table=table)(*args)
        _assert_same(traced(*args), ref)


def test_scatter_multiply_with_duplicate_indices_matches_aten():
    def fn(x, i, s):
        return torch.scatter(x, 0, i, s, reduce="multiply")

    args = (torch.full((4,), 2.0), torch.tensor([1, 1, 3]), torch.tensor([3.0, 5.0, 7.0]))
    traced = make_fx(fn, decomposition_table=get_compile_decomposition_table())(*args)
    _assert_same(traced(*args), fn(*args))


@pytest.mark.parametrize("name", sorted(DECOMPOSITION_SAMPLES))
def test_compile_decomposition_sample_matches_aten_on_cpu(name):
    table = get_compile_decomposition_table()
    for fn, args in DECOMPOSITION_SAMPLES[name]:
        traced = make_fx(fn, decomposition_table=table)(*args)
        assert name not in {
            str(n.target).split(".")[1] for n in traced.graph.nodes if n.op == "call_function"
        }
        _assert_same(traced(*args), fn(*args))


@pytest.mark.parametrize(
    "contract", [c for c in FALLBACK if c.break_when is not None], ids=lambda c: c.name
)
def test_fallback_predicate_selects_the_samples(contract):
    for _fn, args in SAMPLES[contract.name]:
        assert any(isinstance(a, torch.Tensor) for a in args)
    assert not op_contract._avg_pool3d_break(None, 2, divisor_override=2)
    assert op_contract._avg_pool3d_break(None, 2, ceil_mode=True)
    assert not op_contract._avg_pool3d_break(None, 2, ceil_mode=True, divisor_override=2)
    assert not op_contract._avg_pool3d_break(None, 2)
    assert not op_contract._avg_pool3d_break(None, 2, 1, 0, False)
    assert op_contract._bool_sort_break(torch.zeros(2, dtype=torch.bool))
    assert not op_contract._bool_sort_break(torch.zeros(2))
    assert op_contract._embedding_max_norm_break(None, None, max_norm=1.0)
    assert not op_contract._embedding_max_norm_break(None, None)


_FALLBACK_BY_NAME = {c.name: c for c in FALLBACK}


def _var(value):
    """A stand-in for a Dynamo VariableTracker that resolves to ``value``."""
    from types import SimpleNamespace

    return SimpleNamespace(
        proxy=SimpleNamespace(node=SimpleNamespace(meta={"example_value": value}))
    )


def _sort_text(args, one_graph):
    """The ``Unsupported`` text of the sort hook path (block list first, then the routes)."""
    from types import SimpleNamespace

    tx = SimpleNamespace(one_graph=one_graph)
    op = graph_break_ops._BY_FN[torch.sort]
    with pytest.raises(torch._dynamo.exc.Unsupported) as info:
        if graph_break_ops._should_break(op, args, {}):
            graph_break_ops._graph_break("torch.sort", op.reason)
        graph_break_ops._check_routes(
            tx, "torch.sort", graph_break_ops._CONTRACT_BY_FN[torch.sort], args, {}
        )
    return str(info.value)


# Float rows longer than SORT_SIZE_LIMIT, more than one: the device sort takes one
# float row only, so the block list breaks the call.
_LONG_ROWS = torch.empty(2, graph_break_ops.SORT_SIZE_LIMIT + 1, device="meta")


def test_sort_break_reason_names_the_rule_that_breaks_the_call():
    contract_reason = "The op contract routes sort_bool to eager. See op_contract.py."
    bool_sort = [_var(torch.zeros(8, dtype=torch.bool)), _var(-1)]
    assert contract_reason in _sort_text(bool_sort, False)
    # A contract route breaks because compile must give the eager result, not for a lack
    # of lowering.
    assert "Neuron compile differs from eager" in _sort_text(bool_sort, False)
    assert "cannot lower" not in _sort_text(bool_sort, False)
    long_sort = [_var(_LONG_ROWS), _var(-1)]
    assert graph_break_ops._SORT_REASON in _sort_text(long_sort, False)
    short = [_var(torch.zeros(8)), _var(-1)]
    assert not graph_break_ops._should_break(graph_break_ops._BY_FN[torch.sort], short, {})
    routes = graph_break_ops._CONTRACT_BY_FN[torch.sort]
    assert not any(graph_break_ops._route_applies(r, short, {}) for r in routes)


def test_fullgraph_text_of_a_configured_entry_is_the_graph_break_text():
    text = _sort_text([_var(_LONG_ROWS), _var(-1)], True)
    assert "Op not supported by the Neuron backend" in text
    assert graph_break_ops._SORT_REASON in text
    assert "Neuron compile differs from eager" not in text


def test_fullgraph_text_of_a_contract_route_is_the_contract_text():
    text = _sort_text([_var(torch.zeros(8, dtype=torch.bool)), _var(-1)], True)
    assert "Neuron compile differs from eager" in text
    assert "fullgraph=True allows no graph break" in text


def test_the_block_lists_are_unchanged_by_the_contract():
    # The configured entries keep their identity (test_graph_break_ops.py checks it).
    for fn, op in graph_break_ops.CONDITIONAL_TARGET_OPS.items():
        assert graph_break_ops._BY_FN[fn] is op
    contract_fns = {fn for c in FALLBACK for fn in c.callables}
    collected = set(graph_break_ops.DEFAULT_TARGET_OPS)
    for fn in contract_fns - collected - set(graph_break_ops.CONDITIONAL_TARGET_OPS):
        assert fn not in graph_break_ops._BY_FN


def test_fullgraph_error_states_that_no_graph_break_is_legal():
    with pytest.raises(torch._dynamo.exc.Unsupported) as info:
        graph_break_ops._fullgraph_error("torch.avg_pool3d", "reason.")
    text = str(info.value)
    assert "fullgraph=True allows no graph break" in text
    assert "Use fullgraph=False" in text
    assert "The rest of the function still compiles" not in text


def test_references_call_no_eager_compute_function():
    """A reference may import pure helpers of the eager op modules, not ``@register_aten``
    functions, whose validators and dispatch steps compile does not run."""
    import ast
    import importlib
    import inspect

    imported = []
    for node in ast.walk(ast.parse(inspect.getsource(op_contract))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "torch_neuronx.python_ops"
        ):
            module = importlib.import_module(node.module)
            imported += [(node.module, a.name, getattr(module, a.name)) for a in node.names]
    assert imported
    for module, name, obj in imported:
        assert not hasattr(obj, "preprocessing"), (module, name)


_ERROR_CASES = [
    pytest.param(fn, args, id=f"{name}-{i}")
    for name, samples in ERROR_SAMPLES.items()
    for i, (fn, args) in enumerate(samples)
]


@pytest.mark.parametrize("fn,args", _ERROR_CASES)
def test_compile_trace_raises_the_aten_error(fn, args):
    """On fake tensors, as in the AOT trace, compile raises the error that ATen raises."""
    with pytest.raises(Exception) as aten_error:
        fn(*args)
    table = get_compile_decomposition_table()
    with pytest.raises(compile_error_types(fn, args, aten_error.value)):
        make_fx(fn, decomposition_table=table, tracing_mode="fake")(*args)


def test_every_fallback_entry_names_its_eager_cpu_ops():
    for c in FALLBACK:
        assert c.eager_cpu_ops, c.name
        assert all(op.startswith("aten::") and "." not in op for op in c.eager_cpu_ops), c.name
    assert all(not c.eager_cpu_ops for c in NATIVE)


def test_digamma_routes_every_call():
    # Every dtype routes, float32 included (see the near-pole sample).
    assert _FALLBACK_BY_NAME["digamma"].break_when is None
    assert [r.break_when for r in graph_break_ops._CONTRACT_BY_FN[torch.digamma]] == [None]


def _route_calls(contract, fn, args):
    """The ``(args, kwargs)`` of each call from ``fn(*args)`` to a callable of ``contract``."""
    from torch.overrides import TorchFunctionMode

    calls = []

    class Record(TorchFunctionMode):
        def __torch_function__(self, func, types, a=(), kw=None):
            kw = kw or {}
            if func in contract.callables or (
                getattr(func, "__objclass__", None) is torch._C.TensorBase
                and func.__name__ in contract.methods
            ):
                calls.append((a, kw))
            return func(*a, **kw)

    with Record():
        fn(*args)
    return calls


@pytest.mark.parametrize("name", sorted(NATIVE_KEPT))
def test_fallback_predicate_keeps_native_correct_calls(name):
    """A conditional route selects its samples and keeps the native-correct calls in the graph."""
    contract = _FALLBACK_BY_NAME[name]
    for fn, args in SAMPLES[name]:
        calls = _route_calls(contract, fn, args)
        assert calls and all(contract.break_when(*a, **k) for a, k in calls), args
    for args in NATIVE_KEPT[name]:
        assert not contract.break_when(*args), args


def _symbolic(args):
    """Fake tensors with dynamic (duck-sized) sizes, as Dynamo passes them to a predicate."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        ShapeEnv,
        StatelessSymbolicContext,
    )

    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)

    def fake(a):
        if not isinstance(a, torch.Tensor):
            return a
        sizes = [DimDynamic.DUCK] * a.dim()
        return mode.from_tensor(a, symbolic_context=StatelessSymbolicContext(dynamic_sizes=sizes))

    return env, [fake(a) for a in args]


# (predicate, args, expected) whose answer does not depend on the sizes.
_SIZE_FREE = [
    (op_contract._roll_flat, (torch.zeros(2, 4), [3], []), True),
    (op_contract._roll_flat, (torch.zeros(2, 4), [0], [1]), False),
    (op_contract._roll_flat, (torch.zeros(4, 5), [2], [1]), False),
    (op_contract._avg_pool3d_break, (torch.zeros(1, 1, 6, 5, 6), (4, 5, 6), 2, 2, True), True),
    (op_contract._avg_pool3d_break, (torch.zeros(1, 1, 6, 5, 6), (4, 5, 6), 2, 2, False), False),
    (op_contract._nan_to_num_64bit_break, (torch.zeros(5, dtype=torch.float64),), True),
    (op_contract._nan_to_num_64bit_break, (torch.zeros(5, dtype=torch.int64),), True),
    (op_contract._nan_to_num_64bit_break, (torch.zeros(5),), False),
    (op_contract._nan_to_num_64bit_break, (torch.zeros(5, dtype=torch.int32),), False),
    (op_contract._nan_to_num_64bit_break, (torch.zeros(5, dtype=torch.bool),), False),
    (
        op_contract._complex_shapes_differ_break,
        (torch.zeros(5, dtype=torch.float16), torch.zeros(5, dtype=torch.float16)),
        True,
    ),
    (op_contract._complex_shapes_differ_break, (torch.zeros(5), torch.zeros(5)), False),
    (op_contract._ranked_int_cumsum, (torch.zeros(3, dtype=torch.int32), 0), True),
    (op_contract._ranked_int_cumsum, (torch.zeros(3), 0), False),
]


@pytest.mark.parametrize(
    "pred,args,expected",
    _SIZE_FREE,
    ids=[f"{p.__name__}-{i}" for i, (p, _a, _e) in enumerate(_SIZE_FREE)],
)
def test_domain_predicate_on_symbolic_fake_tensors(pred, args, expected):
    env, fake = _symbolic(args)
    assert pred(*args) is expected
    assert pred(*fake) is expected
    assert not env.guards  # the predicate adds no shape guard


def _aot_graph(fn, *args):
    return make_fx(fn, decomposition_table=get_compile_decomposition_table())(*args)


_FP8 = torch.float8_e4m3fn
# (name, fn, fires on a platform that rejects fp8)
_FP8_GRAPHS = [
    ("views", lambda t: t.view(_FP8).t(), True),
    ("views_reshape", lambda t: t.view(_FP8).reshape(2, 8).permute(1, 0)[1:], True),
    ("views_plus_f32_compute", lambda t: (t.view(_FP8).t(), t.float() * 2), True),
    ("cast_from_fp8", lambda t: t.view(_FP8).to(torch.float32) * 2, False),
    ("cast_to_fp8", lambda t: t.float().to(_FP8), False),
    ("views_then_cast", lambda t: t.view(_FP8).t().float(), False),
]


@pytest.mark.parametrize("supported", [True, False], ids=["platform_fp8", "platform_no_fp8"])
@pytest.mark.parametrize("name,fn,fires", _FP8_GRAPHS, ids=[g[0] for g in _FP8_GRAPHS])
def test_graph_rule_unsupported_fp8_is_layout_only(monkeypatch, supported, name, fn, fires):
    from torch_neuronx import utils

    monkeypatch.setattr(utils, "is_float8_e4m3fn_supported", lambda: supported)
    gm = _aot_graph(fn, torch.randint(0, 120, (4, 4), dtype=torch.uint8))
    expected = "fp8_layout_only" if fires and not supported else None
    assert op_contract.graph_runs_in_eager(gm) == expected, gm.code


_FNUZ = [d for d in ("float8_e4m3fnuz", "float8_e5m2fnuz") if hasattr(torch, d)]


@pytest.mark.parametrize("supported", [True, False], ids=["platform_fp8", "platform_no_fp8"])
@pytest.mark.parametrize("dtype", _FNUZ)
def test_graph_rule_fnuz_layout_only_always_fires(monkeypatch, supported, dtype):
    # fnuz dtypes have no platform check: the rule applies whatever e4m3fn support is.
    from torch_neuronx import utils

    monkeypatch.setattr(utils, "is_float8_e4m3fn_supported", lambda: supported)
    dt = getattr(torch, dtype)
    a = torch.randint(0, 120, (4, 4), dtype=torch.uint8)
    views = _aot_graph(lambda t: t.view(dt).t().contiguous().view(torch.uint8), a)
    assert op_contract.graph_runs_in_eager(views) == "fp8_layout_only", views.code
    cast = _aot_graph(lambda t: t.view(dt).to(torch.float32) * 2, a)
    assert op_contract.graph_runs_in_eager(cast) is None


def test_graph_rule_fp8_leaves_e5m2_to_the_compiler(monkeypatch):
    # float8_e5m2 is not in _FP8_PLATFORM_CHECKS, so no rule applies.
    from torch_neuronx import utils

    monkeypatch.setattr(utils, "is_float8_e4m3fn_supported", lambda: False)
    a = torch.randint(0, 120, (4, 4), dtype=torch.uint8)
    gm = _aot_graph(lambda t: t.view(torch.float8_e5m2).t(), a)
    assert op_contract.graph_runs_in_eager(gm) is None


def test_graph_rule_fp8_needs_no_platform_query_without_fp8(monkeypatch):
    from torch_neuronx import utils

    # A graph without fp8 values never asks the platform.
    monkeypatch.setattr(utils, "is_float8_e4m3fn_supported", lambda: 1 / 0)
    a = torch.randint(0, 120, (4, 4), dtype=torch.uint8)
    assert op_contract.graph_runs_in_eager(_aot_graph(lambda t: t + 1, a)) is None


def test_graph_rule_log_levels():
    import logging

    levels = {r.name: r.log_level for r in op_contract.GRAPH_RULES}
    assert levels == {"fp8_layout_only": logging.WARNING}


def test_eager_table_has_no_compile_only_entries():
    """The references and the compile-only decompositions are not entries of the shared
    table, which eager also traces."""
    eager_table = get_decomposition_table()
    compile_table = get_compile_decomposition_table()
    for c in NATIVE:
        for op in c.overloads:
            assert getattr(eager_table.get(op), "__wrapped__", None) is not c.ref
            assert eager_table.get(op) is not compile_table[op]
    aten = torch.ops.aten
    compile_only = (
        aten.nan_to_num.default,
        aten.channel_shuffle.default,
        aten.cross_entropy_loss.default,
        aten.nll_loss_forward.default,
    )
    for op in compile_only:
        assert op in compile_table and eager_table.get(op) is not compile_table[op], op


# --- fullgraph=True policy (FullGraph.RAISE / FullGraph.WARN) ---

# Value-dependent routes only: on the rest of the domain the in-graph lowering stays,
# so existing fullgraph programs keep working.
WARN_ROUTES = {"lgamma", "erfc", "digamma"}


def test_fullgraph_warn_routes_are_exactly_the_value_dependent_ones():
    warn = {c.name for c in FALLBACK if c.fullgraph is op_contract.FullGraph.WARN}
    assert warn == WARN_ROUTES


@pytest.mark.parametrize("contract", NATIVE, ids=lambda c: c.name)
def test_native_contract_sets_no_fallback_field(contract):
    # The route tables ignore these fields on a NATIVE entry.
    fields = (contract.callables, contract.methods, contract.break_when, contract.eager_cpu_ops)
    assert fields == ((), (), None, ())
    assert contract.fullgraph is op_contract.FullGraph.RAISE


# --- Domain-gated references: outside their input domain, keep the base lowering ---

_t = torch.tensor
# (contract, fn, args): calls outside the input domain of the contract entry.
OUT_OF_DOMAIN = [
    (
        "gather",
        lambda x, i: torch.gather(x, 1, i),
        (torch.randn(3, 4), _t([[0, 3], [1, 1], [2, 0]])),
    ),
    ("gather", lambda x, i: torch.gather(x, 0, i), (_t(2.5), _t(0))),
    ("cumsum", lambda x: torch.cumsum(x, 0), (torch.randn(129),)),
    ("cumsum", lambda x: torch.cumsum(x, 0, dtype=torch.float32), (torch.arange(129),)),
    ("cumsum", lambda x: torch.cumsum(x, 0), (_t(7),)),
    ("abs", torch.abs, (_t([-3, 0, 5], dtype=torch.int32),)),
    ("abs", torch.abs, (_t([-3, 0, 5], dtype=torch.int8),)),
    ("abs", torch.abs, (_t([3, 0, 5], dtype=torch.uint8),)),
    ("abs", torch.abs, (_t(-0.0),)),
    # A 0-d float constant made in the graph, as in the lerp decomposition.
    ("abs", lambda x: x * x.new_full((), 0.4).abs(), (torch.randn(5, 5, dtype=torch.float64),)),
    ("cosh", torch.cosh, (torch.linspace(-5, 5, 11, dtype=torch.float16),)),
    ("cosh", torch.cosh, (torch.linspace(-5, 5, 11, dtype=torch.bfloat16),)),
    ("sinh", torch.sinh, (torch.linspace(-5, 5, 11, dtype=torch.float16),)),
    ("sinh", torch.sinh, (torch.linspace(-5, 5, 11, dtype=torch.bfloat16),)),
    ("roll", lambda x: torch.roll(x, shifts=2, dims=1), (torch.randn(4, 5),)),
    ("roll", lambda x: torch.roll(x, shifts=(1, 3), dims=(0, 1)), (torch.randn(2, 4),)),
    ("roll", lambda x: torch.roll(x, 5, 1), (torch.randn(5, 5, 5),)),
    (
        "scatter",
        lambda x, i: torch.scatter(x, 0, i, 2.5, reduce="add"),
        (torch.randn(10, 5), _t([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])),
    ),
]

# (predicate, aten-level args, expected): inputs on which the direct lowering differs from
# ATen are inside the domain.
IN_DOMAIN = [
    (op_contract._ranked_float, (torch.zeros(3, dtype=torch.uint8),), False),
    (op_contract._ranked_float, (torch.zeros(3, dtype=torch.bfloat16),), True),
    (op_contract._ranked_float, (torch.zeros(3, dtype=torch.float64),), True),
    (op_contract._ranked_float, (torch.zeros(3, dtype=torch.int8),), False),
    (op_contract._ranked_float, (torch.zeros(3, dtype=torch.complex64),), False),
    (op_contract._ranked_float, (_t(-0.0),), False),
    (op_contract._ranked_float, (_t(0.4, dtype=torch.float64),), False),
    (op_contract._float32_64_or_not_float, (torch.zeros(20),), True),
    (op_contract._float32_64_or_not_float, (torch.zeros(20, dtype=torch.float64),), True),
    (op_contract._float32_64_or_not_float, (torch.zeros(20, dtype=torch.int32),), True),
    (op_contract._float32_64_or_not_float, (torch.zeros(20, dtype=torch.uint8),), True),
    (op_contract._float32_64_or_not_float, (torch.zeros(20, dtype=torch.bool),), True),
    (op_contract._float32_64_or_not_float, (torch.zeros(20, dtype=torch.float16),), False),
    (op_contract._float32_64_or_not_float, (torch.zeros(20, dtype=torch.bfloat16),), False),
    (op_contract._float32_64_or_not_float, (torch.zeros(20, dtype=torch.complex64),), False),
    (op_contract._gather_rank_mismatch, (_t(2.5), 0, _t([0])), True),
    (op_contract._gather_rank_mismatch, (torch.zeros(5), 0, _t(1)), True),
    (
        op_contract._gather_rank_mismatch,
        (torch.zeros(5), 0, torch.zeros(0, dtype=torch.uint8)),
        False,
    ),
    (op_contract._gather_rank_mismatch, (torch.zeros(3, 4), 1, torch.zeros(3, 2)), False),
    (op_contract._gather_rank_mismatch, (_t(2.5), 0, torch.zeros(1, 1)), False),
    (op_contract._roll_flat, (torch.zeros(5, 5, 5), [0], [0]), False),
    (op_contract._roll_flat, (torch.zeros(5, 5, 5), [5, 1], [1, 2]), False),
    (op_contract._roll_flat, (torch.zeros(4, 5), [2], [1]), False),
    (op_contract._roll_flat, (torch.zeros(0, 5), [1], [0]), False),
    (op_contract._roll_flat, (torch.zeros(2, 4), [3], []), True),
    (op_contract._roll_flat, (torch.zeros(5, 5, 5), 2, ()), True),
    (op_contract._ranked_int_cumsum, (torch.zeros(3, dtype=torch.int32), 0), True),
    (op_contract._ranked_int_cumsum, (torch.zeros(3, dtype=torch.bool), 0), True),
    (op_contract._ranked_int_cumsum, (torch.zeros(3), 0), False),
    (op_contract._ranked_int_cumsum, (_t(3), 0), False),
]
_IN_DOMAIN_KW = [
    ((torch.zeros(3), 0), {"dtype": torch.int32}, True),
    ((torch.zeros(3, dtype=torch.int64), 0), {"dtype": torch.int16}, True),
    ((torch.zeros(3, dtype=torch.int64), 0), {"dtype": torch.float32}, False),
    ((torch.zeros(3, dtype=torch.int64), 0), {"dtype": torch.bool}, False),
]


@pytest.mark.parametrize(
    "pred,args,expected", IN_DOMAIN, ids=lambda v: getattr(v, "__name__", None)
)
def test_reference_domain(pred, args, expected):
    assert pred(*args) is expected


@pytest.mark.parametrize("args,kwargs,expected", _IN_DOMAIN_KW)
def test_cumsum_domain_follows_the_result_dtype(args, kwargs, expected):
    assert op_contract._ranked_int_cumsum(*args, **kwargs) is expected


def _base_table(monkeypatch):
    """The compile table without the contract references."""
    monkeypatch.setattr(op_contract, "compile_contract_decompositions", lambda base: {})
    table = get_compile_decomposition_table()
    monkeypatch.undo()
    return table


@pytest.mark.parametrize(
    "name,fn,args", OUT_OF_DOMAIN, ids=[f"{n}-{i}" for i, (n, _f, _a) in enumerate(OUT_OF_DOMAIN)]
)
def test_out_of_domain_call_traces_like_the_base_table(monkeypatch, name, fn, args):
    base = _base_table(monkeypatch)
    table = get_compile_decomposition_table()
    contract = next(c for c in NATIVE if c.name == name)
    assert all(table[op] is not base.get(op) for op in contract.overloads)
    got = make_fx(fn, decomposition_table=table)(*args)
    want = make_fx(fn, decomposition_table=base)(*args)
    assert got.code == want.code
    _assert_same(got(*args), fn(*args))


def _targets(gm):
    return {n.target for n in gm.graph.nodes if n.op == "call_function"}


@pytest.mark.parametrize(
    "fn,args",
    [
        (lambda r: torch.repeat_interleave(r, output_size=258), (torch.full((129,), 2),)),
        (
            lambda b, r: b.repeat_interleave(r, dim=0, output_size=64),
            (torch.randn(32, 4), torch.full((32,), 2)),
        ),
        (lambda c: torch.cumsum(c, 0, dtype=torch.int32), (torch.arange(32),)),
    ],
    ids=["repeat_interleave", "bias_rows", "offs_int32"],
)
def test_integer_cumsum_leaves_no_cumsum_in_the_compile_trace(fn, args):
    traced = make_fx(fn, decomposition_table=get_compile_decomposition_table())(*args)
    assert torch.ops.aten.cumsum.default not in _targets(traced)
    _assert_same(traced(*args), fn(*args))


def test_float_cumsum_stays_in_the_compile_trace():
    traced = make_fx(
        lambda x: torch.cumsum(x, 0), decomposition_table=get_compile_decomposition_table()
    )(torch.randn(129))
    assert torch.ops.aten.cumsum.default in _targets(traced)
