"""Sample inputs for the per-op lowering contract (see op_contract.py).

Each entry maps a contract name to a list of ``(fn, args)``. ``fn`` takes the
tensors in ``args``. The tensors are on CPU; a test moves them to the device. Most
samples are calls that the contract entry changes; some are nearby calls that it keeps.
"""

import torch

torch.manual_seed(0)
F = torch.nn.functional
u8 = torch.uint8


def _t(data, dtype):
    return torch.tensor(data, dtype=dtype)


_x55 = [[5, 1, 6, 5, 6], [4, 2, 5, 5, 9], [3, 1, 4, 2, 3], [2, 6, 8, 2, 2], [8, 2, 0, 4, 9]]
_s55 = [[2, 9, 4, 4, 7], [2, 5, 8, 6, 6], [7, 1, 5, 2, 1], [7, 4, 3, 0, 7], [6, 9, 3, 3, 9]]
_mask = torch.arange(25).reshape(5, 5) % 3 == 0
_grid = torch.linspace(-80.0, 80.0, 641)
_small64 = torch.linspace(-1e-3, 1e-3, 64, dtype=torch.float64)
_signed_zero = [-0.0, 0.0, -3.0, float("nan"), float("-inf")]

# Integer and bool input to cosh and sinh. The parity test also checks these against
# a float64 reference with ACCURACY_RTOL.
_INT_HYPERBOLIC = [
    (_t(list(range(-20, 21)), torch.int32),),
    (_t(list(range(0, 40)), u8),),
    (_t(list(range(-12, 13)), torch.int16),),
    (_t([True, False], torch.bool),),
]
ACCURACY_SAMPLES = {
    "cosh": [(torch.cosh, a) for a in _INT_HYPERBOLIC],
    "sinh": [(torch.sinh, a) for a in _INT_HYPERBOLIC],
}
ACCURACY_RTOL = 3e-7

SAMPLES = {
    "prod": [(lambda x: torch.prod(x, 0, keepdim=True), (_t(-2.5, torch.float32),))],
    "mean": [(lambda x: torch.mean(x, dim=0, keepdim=True), (_t(-8.5, torch.float32),))],
    "cumsum": [
        (lambda x: torch.cumsum(x, 0), (torch.full((129,), 1000, dtype=torch.int32),)),
        (lambda x: torch.cumsum(x, -1), (torch.randint(-70000, 70000, (3, 257)),)),
        (lambda x: torch.cumsum(x, 0, dtype=torch.int32), (torch.randint(0, 4096, (32,)),)),
        (lambda x: torch.cumsum(x, 1), (torch.rand(2, 300) > 0.5,)),
        (lambda x: torch.cumsum(x, 0, dtype=torch.int16), (torch.full((129,), 300),)),
        # Outside the domain: a float result keeps the matmul lowering.
        (lambda x: torch.cumsum(x, 0), (torch.randn(129),)),
    ],
    "gather": [
        (lambda x, i: torch.gather(x, 0, i), (_t(3.0, torch.float32), _t([0], torch.int64))),
        (lambda x, i: torch.gather(x, 0, i), (torch.randn(5), _t(3, torch.int64))),
        (lambda x, i: (torch.gather(x, 0, i), x + 1), (torch.randn(5), _t(3, torch.int64))),
        # Outside the domain: an empty-index gather in a mixed graph keeps its lowering.
        (lambda x, i: (x.gather(0, i), x + 1), (torch.randn(5), torch.zeros(0, dtype=torch.int64))),
    ],
    "abs": [
        *(
            (torch.abs, (_t(_signed_zero, dt),))
            for dt in (torch.float32, torch.float16, torch.bfloat16, torch.float64)
        ),
    ],
    "erf": [
        (torch.erf, (_t([[-8, 0, 1], [2, -1, 9]], torch.int32),)),
        (torch.erf, (_t([True, False], torch.bool),)),
    ],
    "cosh": [(torch.cosh, (_grid,)), (torch.cosh, (_small64,)), *ACCURACY_SAMPLES["cosh"]],
    "sinh": [(torch.sinh, (_grid,)), (torch.sinh, (_small64,)), *ACCURACY_SAMPLES["sinh"]],
    "roll": [
        (lambda x: torch.roll(x, 0, 0), (torch.randn(5, 5, 5),)),
        (lambda x: torch.roll(x, shifts=2, dims=1), (torch.randn(4, 6),)),
        # Empty dims: a flattened roll.
        (lambda x: torch.roll(x, 2), (torch.randn(5, 5, 5),)),
    ],
    "scatter": [
        (
            lambda x, i, s: torch.scatter(x, 0, i, s, reduce="multiply"),
            (
                torch.randn(10, 5),
                torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                torch.randn(2, 5),
            ),
        ),
        # scatter.value_reduce: a scalar src.
        (
            lambda x, i: torch.scatter(x, 0, i, 2.5, reduce="multiply"),
            (torch.randn(10, 5), torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])),
        ),
        (
            lambda x, i: torch.scatter(x, 0, i, 2.5, reduce="multiply"),
            (_t(2.0, torch.float32), _t(0, torch.int64)),
        ),
    ],
    "masked_fill": [
        (lambda x, m: torch.masked_fill(x, m, 10), (_t(_x55, u8) > 4, _mask)),
        (lambda x, m: x.clone().masked_fill_(m, 10), (_t(_x55, u8) > 4, _mask)),
    ],
    "index_add": [
        (
            lambda x, i, s: torch.index_add(x, 0, i, s, alpha=-1),
            (_t([5], u8), _t([0], torch.int64), _t([1], u8)),
        ),
        (
            lambda x, i, s: torch.index_add(x, -1, i, s, alpha=-1),
            (_t(_x55, u8), _t([2, 0, 1, 3, 4], torch.int64), _t(_s55, u8)),
        ),
    ],
    "nan_to_num": [
        (torch.nan_to_num, (_t([2**40 + 3, -(2**35), 7], torch.int64),)),
        (
            torch.nan_to_num,
            (_t([float("inf"), -float("inf"), float("nan"), 1.5], torch.float64),),
        ),
    ],
    "full_like": [
        (lambda x: torch.full_like(x, -9), (_t([5, 1, 6], torch.uint16),)),
        (lambda x: torch.full_like(x, 5), (_t(3, torch.uint16),)),
    ],
    "avg_pool3d": [
        (
            lambda x: F.avg_pool3d(x, 2, stride=1, padding=1, ceil_mode=True),
            (torch.randn(1, 2, 4, 4, 4),),
        ),
        (
            lambda x: F.avg_pool3d(x, (4, 5, 6), stride=(2, 3, 2), padding=2, ceil_mode=True),
            (torch.randint(-9, 9, (1, 1, 6, 5, 6)),),
        ),
    ],
    "polygamma": [(lambda x: torch.polygamma(2, x), (torch.rand(5, 5) * 5 + 0.1,))],
    "lgamma": [(torch.lgamma, (torch.linspace(0.9, 2.1, 257),))],
    "erfc": [(torch.erfc, (torch.linspace(0.84, 9.0, 257),))],
    "digamma": [
        (torch.digamma, (_t([True, False], torch.bool),)),
        (torch.digamma, (_t([0, 1, 3], torch.int32),)),
        # float32 near the poles: the value-dependent case.
        (torch.digamma, (torch.linspace(-2.97, -0.03, 50),)),
    ],
    "adaptive_avg_pool3d": [
        (lambda x: F.adaptive_avg_pool3d(x, (5, 7, 4)), (torch.randn(2, 8, 8, 8),)),
        (lambda x: F.adaptive_avg_pool3d(x, (5, 7, None)), (torch.randn(1, 3, 8, 8, 6),)),
    ],
    "complex": [
        (torch.complex, (torch.randn(5, 1), torch.randn(5))),
        (torch.complex, (torch.randn(5), torch.tensor(0.5))),
        (torch.complex, (torch.randn(9).half(), torch.randn(9).half())),
    ],
    "sort_bool": [(lambda x: torch.sort(x, -3, True), (torch.rand(5, 5, 5) > 0.5,))],
    # The embedding_max_norm sample runs aten::embedding_renorm_.
    "embedding_renorm_": [],
    "embedding_max_norm": [
        (
            lambda w, i: F.embedding(i, w, max_norm=1.0),
            (torch.randn(5, 5), _t([[0, 2], [4, 3]], torch.int64)),
        )
    ],
}

# Calls for which ATen raises. Eager and compile must raise the same error.
ERROR_SAMPLES = {
    "prod": [(lambda x: torch.prod(x, 2), (_t(2.5, torch.float32),))],
    "mean": [
        (lambda x: torch.mean(x, 1), (_t(2.5, torch.float32),)),
        (lambda x: torch.mean(x, 0), (_t(3, torch.int64),)),
    ],
    "gather": [
        (lambda x, i: torch.gather(x, 1, i), (_t(2.0, torch.float32), _t([0], torch.int64)))
    ],
    "roll": [(lambda x: torch.roll(x, (1, 2)), (torch.randn(3, 3),))],
    "cumsum": [(lambda x: torch.cumsum(x, 1), (torch.arange(5),))],
}


def compile_error_types(fn, args, aten_error):
    """The error types that compile can raise for an ``ERROR_SAMPLES`` call.

    Return the pair (ATen error type, fake-kernel error type). Compile must raise the
    ATen error. Dynamo, and the AOT trace when no reference accepts the call, run the
    upstream fake-tensor kernel of the op. If that kernel raises a base class of the
    ATen error, compile raises the base class, and the backend cannot change it. Since
    PyTorch 2.15, ATen ``mean`` raises ``NotImplementedError`` for integer input
    (pytorch#192351), but its fake kernel ``torch._refs.mean`` raises ``RuntimeError``.
    In all other cases, the second item is the ATen error type.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    kind = type(aten_error)
    try:
        with FakeTensorMode() as mode:
            fn(*[mode.from_tensor(a) for a in args])
    except Exception as fake_error:
        if issubclass(kind, type(fake_error)):
            return (kind, type(fake_error))
    return (kind, kind)


# Arguments of calls that each conditional route must keep in the graph (native-correct
# calls), in the order of the route's ``break_when`` predicate.
NATIVE_KEPT = {
    "adaptive_avg_pool3d": [(torch.randn(2, 8, 8, 8), (4, 2, 8))],
    "avg_pool3d": [
        (torch.randn(1, 2, 5, 5, 5), (2, 3, 4), (1, 2, 2), (0, 1, 2), False),
        (torch.randn(1, 2, 5, 5, 5), 2, 1, 0, False, True, 3),
        (torch.randn(1, 2, 4, 4, 4), 2, 1, 1, True, False, 2),
    ],
    "complex": [
        (torch.randn(5), torch.randn(5)),
        (torch.randn(5, dtype=torch.float64), torch.randn(5, dtype=torch.float64)),
    ],
    # Bool rows that the device sort takes.
    "sort_bool": [
        (torch.zeros(20000, dtype=torch.bool), -1),
        (torch.zeros(1, 4096, dtype=torch.bool), 1),
    ],
    "nan_to_num": [
        (torch.randn(5),),
        (torch.randn(5).bfloat16(),),
        (torch.randn(5).half(),),
        (_t([-8, 6, 0], torch.int32),),
        (_t([True, False], torch.bool),),
        (_t([-128, 127], torch.int8),),
        (_t([0, 255], torch.uint8),),
    ],
}

# Samples for the compile-only decompositions in decompositions.py that are not
# contract references. The parity test runs them like the others.
DECOMPOSITION_SAMPLES = {
    # The integer and bool input that the route keeps in the graph: a copy.
    "nan_to_num": [
        (torch.nan_to_num, (_t([-(2**31), 2**31 - 1, 0], torch.int32),)),
        (torch.nan_to_num, (_t([-32768, 32767, 0], torch.int16),)),
        (torch.nan_to_num, (_t([-128, 127, 0], torch.int8),)),
        (torch.nan_to_num, (_t([0, 255, 7], torch.uint8),)),
        (torch.nan_to_num, (_t([True, False, True], torch.bool),)),
        (lambda x: x.clone().nan_to_num_(), (_t([-8, 6, 0], torch.int32),)),
    ],
    "channel_shuffle": [(lambda x: torch.channel_shuffle(x, 3), (torch.randn(2, 6, 4, 4),))],
}

# Samples for the graph rules (op_contract.GRAPH_RULES), run on a device.
GRAPH_RULE_SAMPLES = {
    # The fnuz fp8 dtypes have no platform check, so the rule applies on every platform.
    "fp8_layout_only": [
        (
            lambda x, dt=dt: x.view(dt).t().contiguous().view(u8),
            (torch.randint(0, 120, (4, 4), dtype=u8),),
        )
        for dt in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)
    ],
}
