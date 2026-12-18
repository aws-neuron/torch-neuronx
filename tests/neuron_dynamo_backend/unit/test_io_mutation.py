"""
Tests for io_mutation.py.

Organised into:
  1. Parametrized unit tests for every helper (pure function, all edge-cases).
  2. Parametrized integration tests that verify the full pipeline behaviour using
     custom-constructed PassMutations (no production FX passes):
       - apply_input_mutations ↔ apply_output_mutations roundtrip
       - get_alias_output_buffer_map and get_mutation_copy_back_inputs
"""

import os
import threading

import pytest
import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode
from torch.utils import _python_dispatch

from torch_neuronx.neuron_dynamo_backend import backend
from torch_neuronx.neuron_dynamo_backend.fx import io_mutation
from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import (
    IOMutation,
    MutationKind,
    PassMutations,
    _shift_index_through_mutation,
    _translate_indices,
    apply_input_mutations,
    apply_output_mutations,
    get_alias_output_buffer_map,
    get_mutation_copy_back_inputs,
    rebase_pre_aot_pass_mutations,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def inp_remove(indices, name="P"):
    return IOMutation(kind=MutationKind.REMOVE, indices=indices, pass_name=name)


def inp_add(indices, key="none", params=None, name="P"):
    return IOMutation(
        kind=MutationKind.ADD,
        indices=indices,
        transform_key=key,
        transform_params=params or {},
        pass_name=name,
    )


def out_remove(indices, key="none", params=None, name="P"):
    return IOMutation(
        kind=MutationKind.REMOVE,
        indices=indices,
        transform_key=key,
        transform_params=params or {},
        pass_name=name,
    )


def out_add(indices, key="none", params=None, name="P"):
    return IOMutation(
        kind=MutationKind.ADD,
        indices=indices,
        transform_key=key,
        transform_params=params or {},
        pass_name=name,
    )


def alias(out_indices, in_indices, is_mutation=False, name="P"):
    return IOMutation(
        kind=MutationKind.ALIAS,
        indices=out_indices,
        alias_input_indices=in_indices,
        is_mutation=is_mutation,
        pass_name=name,
    )


def pm(name, in_muts=None, out_muts=None):
    return PassMutations(
        pass_name=name, input_mutations=in_muts or [], output_mutations=out_muts or []
    )


# A transform that injects a sentinel string value, used to test ADD output transforms
SENTINEL = "injected"


def _make_sentinel_pass(indices):
    """Custom PassMutations: input ADD that injects SENTINEL strings."""
    from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import TRANSFORM_REGISTRY

    TRANSFORM_REGISTRY["sentinel"] = lambda idx, dev, params, orig: SENTINEL
    return pm("SentinelAdd", in_muts=[inp_add(indices, key="sentinel")])


# ===========================================================================
# 1. _shift_index_through_mutation
# ===========================================================================


@pytest.mark.parametrize(
    "idx,mutation,forward,expected",
    [
        # ALIAS is always no-op
        (3, alias([0], [0]), True, 3),
        (3, alias([0], [0]), False, 3),
        # None propagates
        (None, inp_remove([1]), True, None),
        (None, inp_remove([1]), False, None),
        # ADD forward: shift up when add_pos <= idx
        (3, inp_add([1]), True, 4),  # 1 <= 3: +1
        (3, inp_add([3]), True, 4),  # 3 <= 3: +1
        (3, inp_add([4]), True, 3),  # 4 > 3: no shift
        (3, inp_add([1, 2]), True, 5),  # two adds <= 3
        (0, inp_add([0]), True, 1),  # add at 0
        # REMOVE forward: None if removed; else shift down
        (2, inp_remove([2]), True, None),
        (3, inp_remove([1]), True, 2),
        (3, inp_remove([4]), True, 3),
        (3, inp_remove([0, 2]), True, 1),
        (0, inp_remove([1]), True, 0),
        # ADD backward: undo (shift down; None if idx was the added slot)
        (2, inp_add([2]), False, None),
        (3, inp_add([1]), False, 2),
        (3, inp_add([4]), False, 3),
        (0, inp_add([1]), False, 0),
        # REMOVE backward: undo (shift up)
        (2, inp_remove([2]), False, 3),
        (2, inp_remove([3]), False, 2),
        (1, inp_remove([0, 1]), False, 3),
    ],
)
def test_shift_index(idx, mutation, forward, expected):
    assert _shift_index_through_mutation(idx, mutation, forward=forward) == expected


# ===========================================================================
# 2. _translate_indices
# ===========================================================================


@pytest.mark.parametrize(
    "in_idx,out_idx,passes,forward,exp_in,exp_out",
    [
        ([1, 3], [0, 2], [], True, [1, 3], [0, 2]),
        ([1, 3], [0, 2], [], False, [1, 3], [0, 2]),
        ([0, 2], [0], [pm("P", in_muts=[inp_add([1])])], True, [0, 3], [0]),
        ([0, 2, 1], [], [pm("P", in_muts=[inp_remove([1])])], True, [0, 1, None], []),
        ([], [1, 3], [pm("P", out_muts=[out_add([2])])], True, [], [1, 4]),
        ([], [0, 2, 1], [pm("P", out_muts=[out_remove([1])])], True, [], [0, 1, None]),
        (
            [3],
            [3],
            [pm("P", in_muts=[alias([0], [0])], out_muts=[alias([1], [1])])],
            True,
            [3],
            [3],
        ),
        (
            [2],
            [],
            [pm("P1", in_muts=[inp_remove([2])]), pm("P2", in_muts=[inp_add([0])])],
            True,
            [None],
            [],
        ),
        ([0, 1], [], [pm("P", in_muts=[inp_remove([1])])], False, [0, 2], []),
    ],
)
def test_translate_indices(in_idx, out_idx, passes, forward, exp_in, exp_out):
    got_in, got_out = _translate_indices(in_idx, out_idx, passes, forward=forward)
    assert got_in == exp_in
    assert got_out == exp_out


# ===========================================================================
# 3. apply_input_mutations
# ===========================================================================


@pytest.mark.parametrize(
    "inputs,passes,expected",
    [
        ([1, 2, 3], [], [1, 2, 3]),
        (["a", "b", "c"], [pm("P", in_muts=[inp_remove([1])])], ["a", "c"]),
        (["a", "b", "c", "d"], [pm("P", in_muts=[inp_remove([0, 2])])], ["b", "d"]),
        ([1, 2, 3], [pm("P", in_muts=[alias([0], [0])])], [1, 2, 3]),
    ],
)
def test_apply_input_mutations_simple(inputs, passes, expected):
    assert apply_input_mutations(list(inputs), passes, "cpu") == expected


def test_apply_input_mutations_add_shard():
    from torch_neuronx.neuron_dynamo_backend.fx.io_mutation import TRANSFORM_REGISTRY

    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": 5})])]
    result = apply_input_mutations(["a", "b"], passes, "cpu")
    assert result[0] == "a" and result[1] == "b" and result[2].item() == 5
    assert apply_input_mutations(["a", "b"], passes, "cpu")[2] is not result[2]


def inject(inputs, passes, device):
    # The shard index as the executor injects it: with the cached transform.
    return apply_input_mutations(inputs, passes, device, io_mutation._EXECUTOR_INPUT_TRANSFORMS)


def _forbid_binding(*args):
    raise AssertionError("the scalar cache binding was called")


@pytest.mark.parametrize(
    "make",
    [
        lambda: io_mutation.TRANSFORM_REGISTRY["shard_index"](0, "cpu", {"shard_index": 5}, None),
        lambda: apply_input_mutations(
            ["a"], [pm("P", in_muts=[inp_add([1], "shard_index", {"shard_index": 5})])], "cpu"
        )[1],
        lambda: inject(
            ["a"], [pm("P", in_muts=[inp_add([1], "shard_index", {"shard_index": 5})])], "cpu"
        )[1],
    ],
    ids=["registry", "apply_input_mutations", "executor_transform_on_cpu"],
)
def test_shard_index_transform_new_tensor_each_call(monkeypatch, make):
    # Only the executor on a Neuron device reuses a tensor. Here a caller that changes the tensor
    # it gets must not change the next call's: 5, changed to 17, then 5 again.
    monkeypatch.setattr(io_mutation.torch_neuronx._C, "_cached_scalar_tensor", _forbid_binding)
    first = make()
    first.fill_(17)
    again = make()
    assert again is not first and again.item() == 5 and again.dtype == torch.int64


def test_cpu_fallback_does_not_use_scalar_cache(monkeypatch):
    monkeypatch.setattr(io_mutation.torch_neuronx._C, "_cached_scalar_tensor", _forbid_binding)

    def vocab_mask(tokens, shard_index):
        return (tokens >= shard_index * 4) & (tokens < shard_index * 4 + 4)

    passes = [pm("P", in_muts=[inp_add([1], "shard_index", {"shard_index": 1})])]
    fallback = backend._make_fallback_fn(torch.fx.symbolic_trace(vocab_mask), passes)
    for _ in range(2):
        assert fallback([torch.tensor([1, 5, 9])])[0].tolist() == [False, True, False]


@pytest.mark.parametrize("device, index", [("neuron:3", 3), ("neuron", None)])
def test_executor_transform_asks_scalar_cache(monkeypatch, device, index):
    # On a Neuron device, the executor gets the int64 tensor from the scalar cache.
    calls = []
    cached = torch.tensor(7)

    def binding(value, dtype, device_index):
        calls.append((value, dtype, device_index))
        return cached

    monkeypatch.setattr(io_mutation.torch_neuronx._C, "_cached_scalar_tensor", binding)
    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": 7})])]
    assert inject(["a", "b"], passes, device)[2] is cached
    assert calls == [(7, torch.int64, index)]


class _FalsyTransform:
    # A transform whose truth value is false. The transforms argument selects it by key.
    def __init__(self, value):
        self.value = value

    def __call__(self, index, device, params, original_inputs):
        return torch.tensor(self.value, dtype=torch.int64, device=device)

    def __bool__(self):
        return False


@pytest.mark.parametrize("key", ["shard_index", "custom"], ids=["registry_key", "new_key"])
def test_apply_input_mutations_transforms_selected_by_key(key):
    passes = [pm("P", in_muts=[inp_add([1], key, {"shard_index": 5})])]
    assert apply_input_mutations(["a"], passes, "cpu", {key: _FalsyTransform(42)})[1].item() == 42


requires_neuron = pytest.mark.skipif(not torch.neuron.is_available(), reason="Neuron not available")


def _neuron_device():
    return f"neuron:{torch.neuron.current_device()}"


def _slot(value, device):
    # The data pointer of the scalar cache's slot for an int64 ``value`` on ``device``.
    import torch_neuronx

    return torch_neuronx._C._cached_scalar_tensor(value, torch.int64, device.index).data_ptr()


@pytest.fixture
def binding_results(monkeypatch):
    # Record what the scalar cache binding returns. A trace must get None from each call.
    import torch_neuronx

    results = []
    real = torch_neuronx._C._cached_scalar_tensor

    def spy(*args):
        results.append(real(*args))
        return results[-1]

    monkeypatch.setattr(torch_neuronx._C, "_cached_scalar_tensor", spy)
    return results


def _pre_dispatch_functional_trace(fn, x):
    # Pre-dispatch functionalization on real tensors. FunctionalTensorMode(pre_dispatch=True)
    # and make_fx's pre-dispatch tracing sit on the pre-dispatch stack, so the ordinary dispatch
    # stack stays empty.
    with enable_python_dispatcher(), FunctionalTensorMode(pre_dispatch=True):
        return make_fx(fn, pre_dispatch=True)(x)


def _fake_mode(fn, x):
    # FakeTensorMode alone: on the dispatch mode stack, with no torch function mode.
    with FakeTensorMode() as mode:
        return fn(mode.from_tensor(x))


def _pre_dispatch_mode(fn, x):
    # FunctionalTensorMode(pre_dispatch=True) alone: the PreDispatch key, with no torch function
    # mode (make_fx's pre-dispatch tracing adds one).
    with enable_python_dispatcher(), FunctionalTensorMode(pre_dispatch=True):
        return fn(x)


def _native_functionalization(fn, x):
    # Functionalization without a mode: the Functionalize key in this thread's include set.
    torch._enable_functionalization(reapply_views=True)
    try:
        return fn(torch._to_functional_tensor(x))
    finally:
        torch._disable_functionalization()


class _WrapNewTensors(TorchFunctionMode):
    # Wraps each tensor that torch.tensor makes. The dispatch mode stack and keys stay empty.
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        return torch._to_functional_tensor(out) if func is torch.tensor else out


def _torch_function_mode(fn, x):
    with _WrapNewTensors():
        return fn(x)


class _DeviceToMeta(TorchFunctionMode):
    # Turns torch.device() into the meta device. torch.tensor's own device argument is not
    # intercepted, so a call that keeps the original argument still makes its tensor on x's device.
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.device:
            return torch.device("meta")
        return func(*args, **(kwargs or {}))


def _device_constructor_mode(fn, x):
    # A mode that intercepts torch.device(): the mask under the mode must still be right.
    with _DeviceToMeta():
        out = fn(x)
    assert out[0].device == x.device and out[0].tolist() == [False, True, False]
    return out


def _dynamo_full_graph(fn, x):
    # Dynamo full-graph capture with a backend that runs the captured graph as it is.
    torch._dynamo.reset()
    try:
        out = torch.compile(fn, fullgraph=True, backend=lambda gm, example_inputs: gm.forward)(x)
    finally:
        torch._dynamo.reset()
    assert out[0].tolist() == [False, True, False]
    return out


def _vmap(fn, x):
    # A functorch transform: the shard index is made under the transform's dynamic layer.
    return torch.func.vmap(fn)(x.unsqueeze(0))


_TRACES = [
    ("fake", lambda fn, x: make_fx(fn, tracing_mode="fake")(x)),
    ("functionalize", lambda fn, x: torch.func.functionalize(fn)(x)),
    ("pre_dispatch", _pre_dispatch_functional_trace),
    ("fake_mode", _fake_mode),
    ("pre_dispatch_mode", _pre_dispatch_mode),
    ("native_functionalization", _native_functionalization),
    ("torch_function_mode", _torch_function_mode),
    ("device_constructor_mode", _device_constructor_mode),
    ("dynamo_full_graph", _dynamo_full_graph),
    ("vmap", _vmap),
]
# The traces that return the graph they capture.
_GRAPH_TRACES = {"fake", "pre_dispatch"}


@requires_neuron
@pytest.mark.parametrize("warm", [False, True], ids=["empty", "warm"])
@pytest.mark.parametrize(
    "case, name, trace",
    [(case, name, trace) for case, (name, trace) in enumerate(_TRACES)],
    ids=[name for name, _ in _TRACES],
)
def test_apply_input_mutations_shard_index_trace_then_run(binding_results, case, name, trace, warm):
    # Trace the graph with the shard index injected as the executor injects it, then run it with
    # real tokens. The trace must get a new tensor, not the scalar cache's: each call of the
    # binding under the trace returns None. A captured graph is replayed on the real tokens, so
    # it must hold this call's shard index. "warm" uses the slot with an eager call first. Each
    # case has its own shard index, so an "empty" case finds no slot from an earlier case.
    device = torch.device(_neuron_device())
    shard = 5000 + 2 * case + warm

    def vocab_mask(tokens, shard_index):
        return (tokens >= shard_index * 4) & (tokens < shard_index * 4 + 4)

    passes = [pm("P", in_muts=[inp_add([1], "shard_index", {"shard_index": shard})])]
    gm = torch.fx.symbolic_trace(vocab_mask)
    # One token below the shard's range, one in it and one above it.
    tokens = torch.tensor([4 * shard - 3, 4 * shard + 1, 4 * shard + 5], device=device)

    def run(inputs):
        return (gm(*inject(list(inputs), passes, str(device))),)

    if warm:
        assert run([tokens])[0].tolist() == [False, True, False]
    before = len(binding_results)
    captured = trace(lambda t: run([t]), tokens)
    assert all(result is None for result in binding_results[before:])
    if name in _GRAPH_TRACES:
        assert isinstance(captured, torch.fx.GraphModule)
        mask = captured(tokens)[0].tolist()
        assert mask == [False, True, False], f"the captured graph's mask is {mask}"
    injected = inject([tokens], passes, str(device))[1]
    assert injected.data_ptr() == _slot(shard, device)
    assert run([tokens])[0].tolist() == [False, True, False]


@requires_neuron
def test_apply_input_mutations_shard_index_fake_mode_in_other_thread(monkeypatch):
    # Two threads enter FakeTensorMode and the first exits. The first then calls outside any mode
    # while the second is still in its mode. Neither call may get the other's kind of tensor.
    # The exits leave torch's process-wide mode flags set; the test puts them back.
    for name in ("_is_in_torch_dispatch_mode", "_is_in_non_infra_torch_dispatch_mode"):
        monkeypatch.setattr(_python_dispatch, name, getattr(_python_dispatch, name))
    device = _neuron_device()
    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": 2})])]
    steps = {name: threading.Event() for name in ("a_in", "b_in", "a_out", "b_got", "a_got")}
    results, errors = {}, []

    def wait(name):
        assert steps[name].wait(30), f"timed out waiting for {name}"

    def first():
        with FakeTensorMode():
            steps["a_in"].set()
            wait("b_in")
        steps["a_out"].set()
        wait("b_got")
        results["first"] = inject(["a", "b"], passes, device)[2]
        steps["a_got"].set()

    def second():
        wait("a_in")
        with FakeTensorMode():
            steps["b_in"].set()
            wait("a_out")
            results["second"] = inject(["a", "b"], passes, device)[2]
            steps["b_got"].set()
            wait("a_got")

    def run(fn):
        try:
            fn()
        except BaseException as e:
            errors.append(e)
            for step in steps.values():
                step.set()

    threads = [threading.Thread(target=run, args=(fn,)) for fn in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not errors, errors
    assert not any(thread.is_alive() for thread in threads)
    assert isinstance(results["second"], FakeTensor)
    real = results["first"]
    assert not isinstance(real, FakeTensor)
    assert real.device == torch.device(device) and real.item() == 2
    assert real.data_ptr() == _slot(2, real.device)


@requires_neuron
def test_registry_shard_index_is_new_on_neuron():
    # Only the executor uses the shared slot. The registry's transform makes a new tensor at each
    # call on a Neuron device too, because its caller can write the tensor.
    make = io_mutation.TRANSFORM_REGISTRY["shard_index"]
    device = _neuron_device()
    first = make(0, device, {"shard_index": 11}, None)
    assert first.data_ptr() != _slot(11, first.device)
    first.fill_(17)
    assert make(0, device, {"shard_index": 11}, None).item() == 11
    passes = [pm("P", in_muts=[inp_add([1], "shard_index", {"shard_index": 11})])]
    assert inject(["a"], passes, device)[1].item() == 11


@requires_neuron
def test_apply_input_mutations_shard_index_reused():
    device = _neuron_device()
    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": 3})])]
    first = inject(["a", "b"], passes, device)[2]
    second = inject(["a", "b"], passes, device)[2]
    assert first.data_ptr() == second.data_ptr()
    assert first.dtype == torch.int64 and first.dim() == 0 and first.item() == 3
    other = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": 4})])]
    fourth = inject(["a", "b"], other, device)[2]
    assert fourth.data_ptr() != first.data_ptr() and fourth.item() == 4


@requires_neuron
def test_apply_input_mutations_shard_index_device_without_index():
    # A device without an index is the current device.
    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": 9})])]
    tensor = inject(["a", "b"], passes, _neuron_device())[2]
    assert inject(["a", "b"], passes, "neuron")[2].data_ptr() == tensor.data_ptr()


def _launch_env(name):
    # The value of an environment variable when the process started. Importing torch_neuronx sets
    # defaults, and Linux keeps the start values in /proc/self/environ.
    try:
        with open("/proc/self/environ", "rb") as f:
            entries = f.read().split(b"\0")
    except OSError:
        return os.environ.get(name)
    prefix = name.encode() + b"="
    return next((e[len(prefix) :].decode() for e in entries if e.startswith(prefix)), None)


# Read during collection. Before each test, a pytest-xdist worker calls setproctitle if it is
# installed, and setproctitle writes the title over the memory that /proc/self/environ shows.
_SCALAR_CACHE_AT_START = _launch_env("TORCH_NEURONX_ENABLE_SCALAR_CACHE")


@requires_neuron
def test_apply_input_mutations_shard_index_scalar_cache_disabled():
    # A process reads TORCH_NEURONX_ENABLE_SCALAR_CACHE one time, so other tests can use the cache
    # first. To run this test, start pytest with the variable set to 0 and select only this test.
    if _SCALAR_CACHE_AT_START != "0":
        pytest.skip(
            "Start pytest with TORCH_NEURONX_ENABLE_SCALAR_CACHE=0 and select only this test."
        )
    import torch_neuronx

    cached = torch_neuronx._C._cached_scalar_tensor(6, torch.int64, None)
    assert cached is None, "the scalar cache binding returned a tensor with the cache disabled"
    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": 6})])]
    first, second = (inject(["a", "b"], passes, _neuron_device())[2] for _ in range(2))
    assert (
        first.data_ptr() != second.data_ptr()
    ), "two calls with the cache disabled shared a tensor"
    assert first.item() == second.item() == 6


@requires_neuron
@pytest.mark.parametrize("value, warm", [(4243, False), (4244, True)], ids=["empty", "warm"])
def test_apply_input_mutations_shard_index_compile_only(binding_results, value, warm):
    # Compile-only mode runs no graph, so each call of the binding returns None and the call gets
    # a new tensor, also for a value used before. "empty" leaves the slot unwritten: a later real
    # call writes it.
    from torch_neuronx.compiler import compile_only

    device = _neuron_device()
    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": value})])]
    if warm:
        assert inject(["a", "b"], passes, device)[2].item() == value
    before = len(binding_results)
    with compile_only():
        inject(["a", "b"], passes, device)
    assert len(binding_results) > before
    assert all(result is None for result in binding_results[before:])
    real = inject(["a", "b"], passes, device)[2]
    assert real.data_ptr() == _slot(value, real.device) and real.item() == value


@requires_neuron
def test_apply_input_mutations_shard_index_two_neuron_streams():
    # Each stream writes the shared slot before its first use, so the value is right on both.
    # The default stream and a created stream have their own queues; created streams share one.
    # The value is new to this test, so the default stream writes it first.
    value = 4245
    passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": value})])]
    device = _neuron_device()
    ptrs = []
    for stream in (torch.neuron.default_stream(), torch.neuron.Stream()):
        with torch.neuron.stream(stream):
            tensor = inject(["a", "b"], passes, device)[2]
            assert tensor.device.type == "neuron" and tensor.dtype == torch.int64
            assert tensor.item() == value
            ptrs.append(tensor.data_ptr())
    assert ptrs[0] == ptrs[1]


@requires_neuron
def test_apply_input_mutations_shard_index_first_use_behind_backlog():
    # A value first used on a created stream behind a backlog: the stream queues the slot's write
    # before the compiled read, so the read gets the value. Then the default stream uses it too.
    device = _neuron_device()
    matmul = torch.compile(lambda a: a @ a, backend="neuron", fullgraph=True, dynamic=False)
    add = torch.compile(lambda x, i: x + i, backend="neuron", fullgraph=True, dynamic=False)
    x = torch.arange(4, dtype=torch.float32, device=device)
    busy = torch.full((2048, 2048), 1 / 2048, device=device)
    add(x, torch.tensor(0, device=device))
    matmul(busy)
    torch.neuron.synchronize()
    value = 4099

    def read():
        passes = [pm("P", in_muts=[inp_add([2], "shard_index", {"shard_index": value})])]
        return add(x, inject(["a", "b"], passes, device)[2])

    created, ahead_of_read = torch.neuron.Stream(), torch.neuron.Event()
    with torch.neuron.stream(created):
        out = busy
        for i in range(96):
            if i == 64:
                ahead_of_read.record()
            out = matmul(out)
        outputs = [read()]
    queued = not ahead_of_read.query()
    outputs.append(read())
    torch.neuron.synchronize()
    for output in outputs:
        assert torch.equal(output.cpu(), torch.arange(4, dtype=torch.float32) + value)
    if not queued:
        pytest.skip("The backlog drained before the read. The outputs are correct.")


def _run_shard_index_executor(shard_index, calls=2):
    # Run an Executor that injects ``shard_index`` with the graph call patched out. Return the
    # device and the injected input of each call.
    from unittest.mock import patch

    from torch_neuronx.neuron_dynamo_backend.executor import Executor
    from torch_neuronx.neuron_dynamo_backend.utils.stablehlo_utils import FunctionIO, TensorSpec

    passes = [
        pm(
            "ShardIndexInjection",
            in_muts=[inp_add([1], "shard_index", {"shard_index": shard_index})],
        )
    ]
    io = FunctionIO(
        inputs=[
            TensorSpec(dtype=torch.float32, shape=(4,)),
            TensorSpec(dtype=torch.int32, shape=()),
        ],
        outputs=[TensorSpec(dtype=torch.float32, shape=(4,))],
    )
    executor = Executor(
        "g", "k", io, [TensorSpec(dtype=torch.float32, shape=(4,))], pass_mutations=passes
    )
    device = _neuron_device()
    x = torch.zeros(4, device=device)
    seen = []
    with patch(
        "torch_neuronx._C.execute_compiled_graph",
        lambda name, key, inputs, outputs, collectives: seen.append(inputs[1]),
    ):
        for _ in range(calls):
            executor(x)
    return device, seen


@requires_neuron
def test_executor_reuses_injected_shard_index():
    # The executor passes the graph the scalar cache's slot at each call.
    device, seen = _run_shard_index_executor(3)
    assert [t.data_ptr() for t in seen] == [_slot(3, torch.device(device))] * 2
    # The graph gets the int64 scalar as a one-element tensor viewed as two int32 words.
    assert [int(t.cpu().view(torch.int64)) for t in seen] == [3, 3]


def test_apply_input_mutations_multi_pass():
    passes = [
        pm("P1", in_muts=[inp_remove([1])]),
        pm("P2", in_muts=[inp_add([2], "shard_index", {"shard_index": 9})]),
    ]
    result = apply_input_mutations(["a", "b", "c"], passes, "cpu")
    assert result[0] == "a" and result[1] == "c" and result[2].item() == 9


# ===========================================================================
# 4. apply_output_mutations
# ===========================================================================


@pytest.mark.parametrize(
    "outputs,passes,original_inputs,expected",
    [
        ([1, 2, 3], [], None, [1, 2, 3]),
        (
            ["a", "c"],
            [pm("P", out_muts=[out_remove([1, 3], "none")])],
            None,
            ["a", None, "c", None],
        ),
        (["copy", "real"], [pm("P", out_muts=[out_add([0])])], None, ["real"]),
        (["a", "b", "c"], [pm("P", out_muts=[alias([1], [0])])], None, ["a", "b", "c"]),
        # Multi-pass reverse: P1=ADD filter, P2=REMOVE re-insert
        # Undo P2 first (re-insert Nones at [1,3]): ["copy",None,"r0",None,"r1"]
        # Then undo P1 (filter out [0]): [None,"r0",None,"r1"]
        (
            ["copy", "r0", "r1"],
            [pm("P1", out_muts=[out_add([0])]), pm("P2", out_muts=[out_remove([1, 3], "none")])],
            None,
            [None, "r0", None, "r1"],
        ),
        # input_passthrough
        (
            ["real"],
            [pm("P", out_muts=[out_remove([1], "input_passthrough", {"index_to_input": {1: 0}})])],
            ["restored"],
            ["real", "restored"],
        ),
    ],
)
def test_apply_output_mutations(outputs, passes, original_inputs, expected):
    result = apply_output_mutations(list(outputs), passes, "cpu", original_inputs)
    assert result == expected


# ===========================================================================
# 5. get_alias_output_buffer_map
# ===========================================================================


@pytest.mark.parametrize(
    "passes,expected",
    [
        ([], {}),
        ([pm("P", out_muts=[out_remove([1], "none")])], {}),
        ([pm("P", out_muts=[alias([2], [1])])], {2: 1}),
        ([pm("P", out_muts=[alias([0], [0], is_mutation=True)])], {0: 0}),
        ([pm("P", out_muts=[alias([0, 2], [1, 3])])], {0: 1, 2: 3}),
        # Subsequent input REMOVE shifts neff_in down
        ([pm("A", out_muts=[alias([1], [2])]), pm("N", in_muts=[inp_remove([0])])], {1: 1}),
        # Subsequent input ADD shifts neff_in up
        (
            [
                pm("A", out_muts=[alias([0], [1])]),
                pm("N", in_muts=[inp_add([0], "shard_index", {"shard_index": 0})]),
            ],
            {0: 2},
        ),
        # Subsequent output ADD shifts neff_out up
        ([pm("A", out_muts=[alias([1], [0])]), pm("N", out_muts=[out_add([0])])], {2: 0}),
        # Subsequent output REMOVE shifts neff_out down
        (
            [pm("A", out_muts=[alias([2], [0])]), pm("N", out_muts=[out_remove([0], "none")])],
            {1: 0},
        ),
        # Alias output eliminated by subsequent pass → not in result
        ([pm("A", out_muts=[alias([1], [0])]), pm("N", out_muts=[out_remove([1], "none")])], {}),
        # Alias input eliminated by subsequent pass → not in result
        ([pm("A", out_muts=[alias([0], [1])]), pm("N", in_muts=[inp_remove([1])])], {}),
        # Alias in middle pass
        (
            [
                pm("P1", in_muts=[inp_remove([0])]),
                pm("P2", out_muts=[alias([1], [1])]),
                pm("P3", in_muts=[inp_add([2], "shard_index", {"shard_index": 0})]),
            ],
            {1: 1},
        ),
    ],
)
def test_get_alias_output_buffer_map(passes, expected):
    assert get_alias_output_buffer_map(passes) == expected


def test_duplicate_alias_output_first_wins():
    """When two passes emit an alias for the same NEFF output index, the first one wins."""
    passes = [
        pm("PassA", out_muts=[alias([0], [1])]),
        pm("PassB", out_muts=[alias([0], [2])]),
    ]
    result = get_alias_output_buffer_map(passes)
    assert result == {0: 1}, f"First alias should win, got {result}"


def test_duplicate_alias_within_same_pass_first_wins():
    """Two ALIAS entries in the same pass targeting the same output: first wins."""
    passes = [
        pm("Pass", out_muts=[alias([0], [1], is_mutation=True), alias([0], [3])]),
    ]
    result = get_alias_output_buffer_map(passes)
    assert result == {0: 1}, f"First alias should win, got {result}"


def test_duplicate_passthrough_input_first_wins():
    """Only the first of two passthrough outputs of one input gets the alias.

    XLA lets an input alias one output only.
    """
    passes = [pm("Pass", out_muts=[alias([0, 6], [8, 8])])]
    result = get_alias_output_buffer_map(passes)
    assert result == {0: 8}, f"The map must keep the first alias. The map is {result}."


@pytest.mark.parametrize(
    "passes",
    [
        # FunctionalizeCopyInplacePass records the passthrough alias before the mutation alias.
        [pm("P", out_muts=[alias([1], [2]), alias([0], [2], is_mutation=True)])],
        [
            pm("PassA", out_muts=[alias([1], [2])]),
            pm("PassB", out_muts=[alias([0], [2], is_mutation=True)]),
        ],
    ],
)
def test_mutation_alias_keeps_input_over_passthrough(passes):
    """The mutation alias keeps its input also when the passthrough alias of that input is first."""
    result = get_alias_output_buffer_map(passes)
    assert result == {0: 2}, f"The map must keep the mutation alias. The map is {result}."
    assert get_mutation_copy_back_inputs(passes) == {0: 2}


# ===========================================================================
# 6. get_mutation_copy_back_inputs
# ===========================================================================


@pytest.mark.parametrize(
    "passes,expected",
    [
        ([], {}),
        ([pm("P", out_muts=[alias([1], [0], is_mutation=False)])], {}),
        ([pm("P", out_muts=[alias([0], [0], is_mutation=True)])], {0: 0}),
        # Predecessor REMOVE shifts caller_in up
        (
            [
                pm("Pre", in_muts=[inp_remove([0])]),
                pm("A", out_muts=[alias([0], [1], is_mutation=True)]),
            ],
            {0: 2},
        ),
        # Predecessor ADD shifts caller_in down
        (
            [
                pm("Pre", in_muts=[inp_add([0], "shard_index", {"shard_index": 0})]),
                pm("A", out_muts=[alias([0], [2], is_mutation=True)]),
            ],
            {0: 1},
        ),
        # Successor output ADD shifts neff_out up
        (
            [
                pm("A", out_muts=[alias([1], [0], is_mutation=True)]),
                pm("S", out_muts=[out_add([0])]),
            ],
            {2: 0},
        ),
        # Successor output REMOVE eliminates neff_out
        (
            [
                pm("A", out_muts=[alias([0], [0], is_mutation=True)]),
                pm("S", out_muts=[out_remove([0], "none")]),
            ],
            {},
        ),
        # Predecessor ADD on the exact slot → caller_in None → not in result
        (
            [
                pm("Pre", in_muts=[inp_add([1], "shard_index", {"shard_index": 0})]),
                pm("A", out_muts=[alias([0], [1], is_mutation=True)]),
            ],
            {},
        ),
        ([pm("P", out_muts=[alias([0, 1], [0, 1], is_mutation=True)])], {0: 0, 1: 1}),
        (
            [
                pm("P1", in_muts=[inp_remove([0])]),
                pm("P2", out_muts=[alias([0], [0], is_mutation=True)]),
                pm("P3", in_muts=[inp_add([2], "shard_index", {"shard_index": 0})]),
            ],
            {0: 1},
        ),
    ],
)
def test_get_mutation_copy_back_inputs(passes, expected):
    assert get_mutation_copy_back_inputs(passes) == expected


def test_duplicate_copy_back_output_first_wins():
    """When two passes emit a mutation alias for the same NEFF output, the first wins."""
    passes = [
        pm("PassA", out_muts=[alias([0], [1], is_mutation=True)]),
        pm("PassB", out_muts=[alias([0], [2], is_mutation=True)]),
    ]
    result = get_mutation_copy_back_inputs(passes)
    assert result == {0: 1}, f"First copy-back should win, got {result}"


def test_duplicate_copy_back_within_same_pass_first_wins():
    """Two mutation ALIAS entries in the same pass for the same output: first wins."""
    passes = [
        pm("Pass", out_muts=[alias([0], [1], is_mutation=True), alias([0], [3], is_mutation=True)]),
    ]
    result = get_mutation_copy_back_inputs(passes)
    assert result == {0: 1}, f"First copy-back should win, got {result}"


# ===========================================================================
# 7. Full pipeline roundtrip using custom PassMutations
#
# Each case defines a sequence of custom passes that manipulate inputs and
# outputs, then verifies:
#   (a) apply_input_mutations produces the correct NEFF inputs
#   (b) apply_output_mutations restores the correct caller outputs
# ===========================================================================


@pytest.mark.parametrize(
    "case",
    [
        {
            "desc": "input remove + output re-insert (None)",
            "original_inputs": ["a", "b", "c"],
            "neff_outputs": ["r0", "r1"],
            "passes": [
                pm("PassA", in_muts=[inp_remove([1])]),  # removes "b"
                pm("PassB", out_muts=[out_remove([2], "none")]),  # re-inserts None at pos 2
            ],
            "exp_neff_inputs": ["a", "c"],
            "exp_caller_outputs": ["r0", "r1", None],
        },
        {
            "desc": "output add filter (copy_ pattern)",
            "original_inputs": ["inp"],
            "neff_outputs": ["copy_result", "real_out"],
            "passes": [
                pm("PassA", out_muts=[out_add([0])]),  # copy_ result added at 0 → filter at exec
            ],
            "exp_neff_inputs": ["inp"],
            "exp_caller_outputs": ["real_out"],
        },
        {
            "desc": "multi-pass: input remove + output add + output re-insert",
            "original_inputs": ["x", "y", "z"],
            "neff_outputs": ["copy_res", "out0", "out1"],
            # Pass1: remove "y" (input[1])
            # Pass2: copy_ added output at [0] → filter at exec
            # Pass3: None removed from output at [3] → re-insert at exec
            "passes": [
                pm("PassA", in_muts=[inp_remove([1])]),
                pm("PassB", out_muts=[out_add([0])]),
                pm("PassC", out_muts=[out_remove([3], "none")]),
            ],
            "exp_neff_inputs": ["x", "z"],
            "exp_caller_outputs": ["out0", "out1", None],
        },
        {
            "desc": "input add (shard) + no output change",
            "original_inputs": ["a", "b"],
            "neff_outputs": ["result"],
            "passes": [
                pm("PassA", in_muts=[inp_add([2], "shard_index", {"shard_index": 4})]),
            ],
            "exp_neff_inputs_check": lambda r: r[0] == "a" and r[1] == "b" and r[2].item() == 4,
            "exp_caller_outputs": ["result"],
        },
        {
            "desc": "output passthrough re-inserted from original_inputs",
            "original_inputs": ["orig"],
            "neff_outputs": ["out"],
            "passes": [
                pm(
                    "PassA",
                    out_muts=[out_remove([1], "input_passthrough", {"index_to_input": {1: 0}})],
                ),
            ],
            "exp_neff_inputs": ["orig"],
            "exp_caller_outputs": ["out", "orig"],
        },
        {
            "desc": "alias mutations are no-ops in apply_input/output",
            "original_inputs": ["x", "y"],
            "neff_outputs": ["r"],
            "passes": [
                pm("PassA", in_muts=[alias([0], [0])], out_muts=[alias([0], [0])]),
            ],
            "exp_neff_inputs": ["x", "y"],
            "exp_caller_outputs": ["r"],
        },
    ],
)
def test_full_pipeline_roundtrip(case):
    passes = case["passes"]
    neff_inputs = apply_input_mutations(list(case["original_inputs"]), passes, "cpu")

    if "exp_neff_inputs" in case:
        assert neff_inputs == case["exp_neff_inputs"]
    if "exp_neff_inputs_check" in case:
        assert case["exp_neff_inputs_check"](neff_inputs)

    caller_outputs = apply_output_mutations(
        list(case["neff_outputs"]), passes, "cpu", list(case["original_inputs"])
    )
    assert caller_outputs == case["exp_caller_outputs"]


# ===========================================================================
# 8. Alias maps integration: verify buffer_map and copy_back together
# ===========================================================================


@pytest.mark.parametrize(
    "passes,exp_buffer_map,exp_copy_back",
    [
        ([], {}, {}),
        # Passthrough only
        ([pm("P", out_muts=[alias([2], [1], is_mutation=False)])], {2: 1}, {}),
        # Mutation only
        ([pm("P", out_muts=[alias([0], [0], is_mutation=True)])], {0: 0}, {0: 0}),
        # Both in same pass
        (
            [
                pm(
                    "P",
                    out_muts=[
                        alias([0, 2], [0, 1], is_mutation=True),
                        alias([3], [2], is_mutation=False),
                    ],
                )
            ],
            {0: 0, 2: 1, 3: 2},
            {0: 0, 2: 1},
        ),
        # Preceding input removal: buffer_map neff_in unchanged (no predecessors), copy_back shifted
        (
            [
                pm("Pre", in_muts=[inp_remove([0])]),
                pm("Alias", out_muts=[alias([1], [1], is_mutation=True)]),
            ],
            {1: 1},
            {1: 2},
        ),
        # Subsequent input add shifts neff_in for buffer_map but not copy_back (no predecessors)
        (
            [
                pm("Alias", out_muts=[alias([0], [0], is_mutation=False)]),
                pm("Shard", in_muts=[inp_add([0], "shard_index", {"shard_index": 0})]),
            ],
            {0: 1},
            {},
        ),
    ],
)
def test_alias_maps_combined(passes, exp_buffer_map, exp_copy_back):
    assert get_alias_output_buffer_map(passes) == exp_buffer_map
    assert get_mutation_copy_back_inputs(passes) == exp_copy_back


# ===========================================================================
# 9. rebase_pre_aot_pass_mutations
# ===========================================================================


@pytest.mark.parametrize(
    "pre_aot_pm,passes_before,exp_buffer_map",
    [
        # None input → None output
        (None, [], None),
        # No passes before: indices unchanged
        (
            pm("AliasingAnalysis", out_muts=[alias([1], [0], is_mutation=False)]),
            [],
            {1: 0},
        ),
        # Preceding input REMOVE shifts alias input index forward
        # passes_before has REMOVE [0] on input → input[0] shifts to None but alias is input[1]
        # input[1] after REMOVE [0] → still 0 (shifts down by 1 since removal at 0 < 1)
        (
            pm("AliasingAnalysis", out_muts=[alias([1], [1], is_mutation=False)]),
            [pm("Flex", in_muts=[inp_remove([0])])],
            {1: 0},  # neff_in: input[1] - 1 removal before = 0
        ),
        # Preceding output ADD shifts alias output index forward
        # passes_before has ADD [0] on output → output[1] shifts up to 2
        (
            pm("AliasingAnalysis", out_muts=[alias([1], [0], is_mutation=False)]),
            [pm("Flex", out_muts=[out_add([0])])],
            {2: 0},  # neff_out: output[1] + 1 insertion at 0 = 2
        ),
        # Preceding input ADD shifts alias input index forward
        # passes_before ADD [0] on input → input[1] shifts up to 2
        (
            pm("AliasingAnalysis", out_muts=[alias([0], [1], is_mutation=False)]),
            [pm("Flex", in_muts=[inp_add([0], "shard_index", {"shard_index": 0})])],
            {0: 2},  # neff_in: input[1] + 1 insertion at 0 = 2
        ),
        # Preceding output REMOVE eliminates alias output → not in result
        (
            pm("AliasingAnalysis", out_muts=[alias([0], [0], is_mutation=False)]),
            [pm("Flex", out_muts=[out_remove([0], "none")])],
            {},  # output[0] removed → None → dropped
        ),
        # Mutation alias (is_mutation=True) also rebased
        (
            pm("AliasingAnalysis", out_muts=[alias([0], [1], is_mutation=True)]),
            [pm("Flex", in_muts=[inp_remove([0])])],
            {0: 0},  # input[1] - 1 removal = 0
        ),
        # Multiple aliases in same PassMutations, mixed directions
        (
            pm(
                "AliasingAnalysis",
                out_muts=[
                    alias([0, 2], [0, 1], is_mutation=False),
                ],
            ),
            [pm("Flex", in_muts=[inp_remove([0])])],
            # input[0] removed → None (dropped); input[1] - 1 = 0
            {2: 0},
        ),
        # Two alias mutations in separate IOMutations
        (
            pm(
                "AliasingAnalysis",
                out_muts=[
                    alias([0], [0], is_mutation=True),
                    alias([2], [1], is_mutation=False),
                ],
            ),
            [],
            {0: 0, 2: 1},
        ),
    ],
)
def test_rebase_pre_aot_pass_mutations(pre_aot_pm, passes_before, exp_buffer_map):
    rebased = rebase_pre_aot_pass_mutations(pre_aot_pm, passes_before)
    if exp_buffer_map is None:
        assert rebased is None
    else:
        assert rebased is not None
        rebased_list = [rebased]
        assert get_alias_output_buffer_map(rebased_list) == exp_buffer_map
