"""
E2E tests for SDPA under a causal sliding-window mask (forward and backward).

The SdpaCausalMaskRewrite pass replaces the call with the nkilib kernels. The
result must match SDPA with the same mask on CPU in float32.

The e2e conftest sets NEURON_LOGICAL_NC_CONFIG=2, so these tests run with LNC2.
"""

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch._dynamo.utils import counters
from torch._inductor.utils import fresh_cache

from torch_neuronx.neuron_dynamo_backend import sdpa_sliding_window as swa


def _mask(q, window, convention="fa", kind="bool", shape="ll"):
    """Build the mask in the traced function, so that the pass can fold it.

    ``convention`` "fa" keeps ``i - j <= window``, and "hf" keeps ``i - j < window``.
    ``kind`` "min" and "-inf" give an additive float mask in the query dtype.
    """
    batch, length = q.shape[0], q.shape[-2]
    rows = torch.arange(length, device=q.device).unsqueeze(1)
    cols = torch.arange(length, device=q.device).unsqueeze(0)
    if convention == "fa":
        mask = (cols <= rows) & ((rows - cols) <= window)
    else:
        mask = (cols <= rows) & (cols > rows - window)
    if kind != "bool":
        dropped = torch.finfo(q.dtype).min if kind == "min" else float("-inf")
        full = torch.full((length, length), dropped, dtype=q.dtype, device=q.device)
        mask = full.masked_fill(mask, 0.0)
    if shape == "11ll":
        mask = mask[None, None]
    elif shape == "b1ll":
        mask = mask[None, None].expand(batch, 1, length, length)
    return mask


@pytest.fixture
def window_calls(monkeypatch):
    """Record ``(window, cache_softmax)`` for each attention_cte call that AOTAutograd traces.

    A training graph uses the softmax cache, and an inference graph does not. An
    AOTAutogradCache hit does not trace the graph, so each test gets an empty cache.
    """
    calls = []
    real = swa._attention_cte

    def spy(query, key, value, window, scale, cache_softmax):
        calls.append((window, cache_softmax))
        return real(query, key, value, window, scale, cache_softmax)

    monkeypatch.setattr(swa, "_attention_cte", spy)
    torch._dynamo.reset()
    with fresh_cache():
        yield calls


def _run(fn, inputs, grad_out, device):
    leaves = [x.detach().clone().to(device).requires_grad_(True) for x in inputs]
    out = fn(*leaves)
    out.backward(grad_out.to(device))
    return [t.detach().float().cpu() for t in (out, *(x.grad for x in leaves))]


# Tolerances against float32 SDPA on CPU, for torch.testing.assert_close. The NKI attention
# kernels run their matmuls in bfloat16 also for float32 operands, so one tolerance applies to
# both dtypes. SDPA with is_causal=True on the same kernels has errors of the same size. The
# cases need at most atol=2.1e-2 at rtol=2e-2, for values of |ref| up to 7.9.
_TOL = {"rtol": 2e-2, "atol": 3e-2}
# A bfloat16 model differs from the float32 model in every layer, not only in the attention. The
# q_proj and k_proj gradients are the smallest, and they differ by up to 4% of their largest value.
# Thus atol is a fraction of the largest value of each gradient.
_MODEL_RTOL, _MODEL_ATOL = 2e-2, 6e-2


def _assert_close(name, got, ref, rtol, atol):
    """Print the max absolute and the max relative error, then call assert_close.

    The relative error is over the cells where ``|ref| >= atol``. In the other
    cells, the absolute tolerance sets the bound.
    """
    assert torch.isfinite(got).all(), name
    error = (got - ref).abs()
    large = ref.abs() >= atol
    relative = (error[large] / ref[large].abs()).max().item() if large.any() else 0.0
    print(f"ERRORS {name}: max abs {error.max().item():.3e}, max rel {relative:.3e}")
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol, msg=lambda m: f"{name}: {m}")


def _compare(fn, inputs, grad_out):
    """Run ``fn`` compiled on Neuron and in float32 on CPU. Check the output and the gradients."""
    expected = _run(fn, [x.float() for x in inputs], grad_out.float(), "cpu")
    actual = _run(torch.compile(fn, backend="neuron", dynamic=False), inputs, grad_out, "neuron")
    for name, got, ref in zip(("out", "dq", "dk", "dv"), actual, expected, strict=True):
        _assert_close(name, got, ref, **_TOL)


def _assert_model_grad_close(name, got, ref):
    _assert_close(name, got, ref, _MODEL_RTOL, _MODEL_ATOL * ref.abs().max().item())


def _operands(batch, heads, kv_heads, length, dim, dtype):
    torch.manual_seed(0)
    q = torch.randn(batch, heads, length, dim, dtype=dtype)
    k = torch.randn(batch, kv_heads, length, dim, dtype=dtype)
    v = torch.randn(batch, kv_heads, length, dim, dtype=dtype)
    grad_out = torch.randn(batch, heads, length, dim, dtype=dtype)
    return (q, k, v), grad_out


_BF16 = torch.bfloat16
_F32 = torch.float32


@pytest.mark.parametrize(
    ("shape", "window", "convention", "scale", "dtype"),
    [
        pytest.param((2, 4, 4, 1024, 128), 255, "fa", None, _BF16, id="bf16-mha"),
        pytest.param((1, 4, 2, 1024, 128), 255, "fa", None, _BF16, id="bf16-gqa"),
        pytest.param((1, 2, 2, 512, 64), 127, "fa", 0.2, _F32, id="f32-d64-scale"),
        pytest.param((1, 2, 2, 512, 128), 255, "fa", None, _F32, id="f32-d128"),
        pytest.param((1, 2, 2, 512, 64), 127, "fa", None, _BF16, id="bf16-d64"),
        pytest.param((1, 2, 2, 512, 128), 256, "hf", 0.1, _BF16, id="bf16-d128-scale-hf"),
        pytest.param((2, 12, 12, 2048, 128), 511, "fa", None, _BF16, id="bf16-2048"),
        pytest.param((1, 3, 3, 512, 128), 127, "fa", None, _BF16, id="gridless-mha"),
        pytest.param((3, 2, 1, 512, 128), 255, "fa", None, _BF16, id="gridless-gqa"),
        pytest.param((1, 2, 2, 4096, 128), 1024, "hf", None, _BF16, id="hf-1024-at-4096"),
        pytest.param((1, 2, 2, 8192, 128), 4096, "hf", None, _BF16, id="hf-4096-at-8192"),
        # Numbers of keys that are not a multiple of 128.
        pytest.param((1, 2, 2, 512, 128), 128, "fa", None, _BF16, id="129-keys"),
        pytest.param((1, 2, 2, 1024, 128), 256, "fa", None, _BF16, id="257-keys"),
        pytest.param((2, 12, 12, 2048, 128), 512, "fa", None, _BF16, id="513-keys-2048"),
        pytest.param((1, 4, 2, 2048, 128), 512, "fa", None, _BF16, id="513-keys-gqa"),
        pytest.param((1, 2, 2, 4096, 128), 1025, "hf", None, _BF16, id="hf-1025-at-4096"),
        pytest.param((1, 2, 2, 512, 64), 100, "hf", 0.2, _F32, id="hf-100-f32-d64-scale"),
    ],
)
def test_sliding_window_matches_cpu(window_calls, shape, window, convention, scale, dtype):
    batch, heads, kv_heads, length, dim = shape
    inputs, grad_out = _operands(batch, heads, kv_heads, length, dim, dtype)

    def fn(q, k, v):
        mask = _mask(q, window, convention)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=scale, enable_gqa=heads != kv_heads
        )

    _compare(fn, inputs, grad_out)
    # AOTAutograd traces the graph more than one time, so count the distinct windows.
    expected = window if convention == "fa" else window - 1
    assert set(window_calls) == {
        (expected, True)
    }, "the pass did not route the call to the nkilib kernels"


@pytest.mark.parametrize(
    ("kind", "shape"),
    [("bool", "11ll"), ("bool", "b1ll"), ("min", "b1ll"), ("-inf", "ll")],
)
def test_mask_forms_match_cpu(window_calls, kind, shape):
    """A broadcast mask with one plane, and the additive float masks of Hugging Face."""
    inputs, grad_out = _operands(2, 2, 2, 512, 128, _BF16)

    def fn(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=_mask(q, 128, "hf", kind, shape))

    _compare(fn, inputs, grad_out)
    assert set(window_calls) == {(127, True)}


def _per_batch_mask(q, k, v):
    rows = torch.arange(q.shape[-2], device=q.device).unsqueeze(1)
    cols = torch.arange(q.shape[-2], device=q.device).unsqueeze(0)
    windows = torch.tensor([127, 255], device=q.device).view(2, 1, 1, 1)
    mask = (cols <= rows) & ((rows - cols) <= windows)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _finite_bias(q, k, v):
    keep = _mask(q, 127)
    mask = torch.where(keep, 0.0, -1e4).to(q.dtype)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


@pytest.mark.parametrize(
    ("fn", "shape"),
    [
        pytest.param(_per_batch_mask, (2, 2, 2, 512, 128), id="per-batch-mask"),
        pytest.param(_finite_bias, (1, 2, 2, 512, 128), id="finite-bias"),
    ],
)
def test_a_kept_mask_matches_cpu(window_calls, fn, shape):
    """The pass keeps the mask. The SDPA decomposition must give the same result as CPU."""
    inputs, grad_out = _operands(*shape, _BF16)
    _compare(fn, inputs, grad_out)
    assert window_calls == []


@pytest.mark.parametrize(
    ("shape", "window", "convention"),
    [
        pytest.param((1, 2, 2, 2048, 128), 512, "fa", id="513-keys"),
        pytest.param((2, 4, 2, 512, 128), 100, "hf", id="hf-100-keys-gqa"),
        pytest.param((1, 2, 2, 1024, 64), 5, "fa", id="6-keys-d64"),
    ],
)
def test_inference_matches_cpu(window_calls, shape, window, convention):
    """Without grad, the pass calls attention_cte without the softmax cache."""
    batch, heads, kv_heads, length, dim = shape
    (q, k, v), _ = _operands(batch, heads, kv_heads, length, dim, _BF16)

    def fn(q, k, v):
        mask = _mask(q, window, convention)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=heads != kv_heads)

    expected = fn(q.float(), k.float(), v.float())
    with torch.no_grad():
        compiled = torch.compile(fn, backend="neuron", dynamic=False)
        out = compiled(*(x.to("neuron") for x in (q, k, v)))
    _assert_close("out", out.float().cpu(), expected, **_TOL)
    keys = window + 1 if convention == "fa" else window
    assert set(window_calls) == {(keys - 1, False)}, "the pass did not call attention_cte"


# In the default mode, AOTAutogradCache saves no entry for the neuron backend, for every graph:
# the Neuron output code has no FX graph cache key. Thus the test uses the bundled mode to get a
# hit. The rewrite does not need a cache mode.
@torch._functorch.config.patch(bundled_autograd_cache=True)
def test_a_second_compile_hits_the_aot_autograd_cache(window_calls):
    """A compile after torch._dynamo.reset() loads the rewritten graph from AOTAutogradCache."""
    inputs, grad_out = _operands(1, 2, 2, 512, 128, _BF16)

    def fn(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=_mask(q, 127))

    counters.clear()
    first = _run(torch.compile(fn, backend="neuron", dynamic=False), inputs, grad_out, "neuron")
    assert set(window_calls) == {(127, True)}
    assert counters["aot_autograd"]["autograd_cache_miss"] == 1
    assert counters["aot_autograd"]["autograd_cache_saved"] == 1

    torch._dynamo.reset()
    window_calls.clear()
    second = _run(torch.compile(fn, backend="neuron", dynamic=False), inputs, grad_out, "neuron")

    assert counters["aot_autograd"]["autograd_cache_hit"] == 1
    # A cache hit does not trace the graph, so AOTAutograd does not call the kernels again.
    assert window_calls == []
    for name, got, ref in zip(("out", "dq", "dk", "dv"), second, first, strict=True):
        assert torch.equal(got, ref), name


def test_dropout_keeps_the_mask(window_calls):
    (q, k, v), _ = _operands(1, 2, 2, 512, 128, _BF16)

    def fn(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=_mask(q, 127), dropout_p=0.5)

    out = torch.compile(fn, backend="neuron", dynamic=False)(*(x.to("neuron") for x in (q, k, v)))
    assert torch.isfinite(out.cpu()).all()
    assert window_calls == []


class _Block(nn.Module):
    """A pre-norm transformer block with sliding-window attention and activation checkpointing.

    ``regions`` 1 puts the whole block in one checkpoint region. ``regions`` 2 puts the
    attention and the MLP in two regions.
    """

    def __init__(self, dim, heads, window, regions):
        super().__init__()
        self.heads, self.window, self.regions = heads, window, regions
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def attention(self, x):
        batch, length, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=_mask(q, self.window))
        return x + self.proj(y.transpose(1, 2).reshape(batch, length, dim))

    def feed_forward(self, x):
        return x + self.mlp(self.norm2(x))

    def both(self, x):
        return self.feed_forward(self.attention(x))

    def forward(self, x):
        checkpoint = torch.utils.checkpoint.checkpoint
        if self.regions == 1:
            return checkpoint(self.both, x, use_reentrant=False)
        x = checkpoint(self.attention, x, use_reentrant=False)
        return checkpoint(self.feed_forward, x, use_reentrant=False)


@pytest.mark.parametrize(("regions", "window"), [(1, 255), (2, 255), (2, 512)])
def test_a_checkpointed_training_step_matches_cpu(window_calls, regions, window):
    """A compiled training step with torch.utils.checkpoint around the attention."""
    torch.manual_seed(0)
    reference = _Block(dim=256, heads=2, window=window, regions=regions)
    model = copy.deepcopy(reference).to(_BF16).to("neuron")
    x = torch.randn(2, 1024, 256)

    def step(module, inputs):
        inputs = inputs.detach().requires_grad_(True)
        loss = module(inputs).float().square().mean()
        loss.backward()
        return loss.detach().cpu(), inputs.grad.float().cpu()

    ref_loss, ref_dx = step(reference, x)
    loss, dx = step(torch.compile(model, backend="neuron", dynamic=False), x.to(_BF16).to("neuron"))

    assert set(window_calls) == {
        (window, True)
    }, "the pass did not route the call to the nkilib kernels"
    assert torch.isfinite(loss) and abs(loss - ref_loss) / ref_loss < 2e-2
    grads = {"x": (dx, ref_dx)}
    for (name, param), ref_param in zip(
        model.named_parameters(), reference.parameters(), strict=True
    ):
        grads[name] = (param.grad.float().cpu(), ref_param.grad)
    for name, (got, ref) in grads.items():
        _assert_model_grad_close(name, got, ref)


@pytest.mark.parametrize("sliding_window", [128, 100])
def test_a_tiny_hf_mistral_training_step_matches_cpu(window_calls, sliding_window):
    """A Hugging Face model with a sliding window and GQA, built from a config."""
    transformers = pytest.importorskip("transformers")
    config = transformers.MistralConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        sliding_window=sliding_window,
        max_position_embeddings=1024,
        use_cache=False,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    reference = transformers.MistralForCausalLM(config)
    model = copy.deepcopy(reference).to(_BF16).to("neuron")
    ids = torch.randint(0, 128, (2, 512))

    ref_loss = reference(input_ids=ids, labels=ids).loss
    ref_loss.backward()
    compiled = torch.compile(model, backend="neuron", dynamic=False)
    loss = compiled(input_ids=ids.to("neuron"), labels=ids.to("neuron")).loss
    loss.backward()

    assert set(window_calls) == {
        (sliding_window - 1, True)
    }, "the pass did not route the call to the nkilib kernels"
    loss = loss.detach().float().cpu()
    assert torch.isfinite(loss) and abs(loss - ref_loss.detach()) / ref_loss.detach() < 2e-2
    for (name, param), ref_param in zip(
        model.named_parameters(), reference.parameters(), strict=True
    ):
        _assert_model_grad_close(name, param.grad.float().cpu(), ref_param.grad)
