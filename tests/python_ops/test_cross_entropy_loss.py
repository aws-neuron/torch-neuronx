"""Test that cross_entropy operation is properly registered with PyTorch dispatcher."""

import re

import pytest
import torch
import torch.fx.traceback as fx_traceback
import torch.nn.functional as functional

import torch_neuronx
from tests.utils.neuron_test_utils import (
    assert_op_runs_on_neuron,
    track_neuron_ops,
)


@pytest.fixture(autouse=True)
def _isolate_fx_current_meta(monkeypatch):
    # SAC traced by make_fx writes ac_graph_id/recompute into the global
    # fx_traceback.current_meta and never resets them, so a later torch.compile in the
    # same worker fails in the partitioner. Give each test its own copy.
    monkeypatch.setattr(fx_traceback, "current_meta", fx_traceback.current_meta.copy())


def _run_cross_entropy(logits_cpu, targets_cpu, backward=False, rtol=1e-4, atol=1e-4, **kwargs):
    """Run cross_entropy on CPU and Neuron, compare results and optionally gradients."""
    if backward:
        logits_cpu = logits_cpu.clone().detach().requires_grad_(True)

    loss_cpu = functional.cross_entropy(logits_cpu, targets_cpu, **kwargs)

    if backward:
        (loss_cpu.sum() if loss_cpu.dim() > 0 else loss_cpu).backward()

    # Neuron
    logits_neuron = logits_cpu.detach().clone().to("neuron")
    if backward:
        logits_neuron.requires_grad_(True)
    targets_neuron = targets_cpu.to("neuron")

    # Move weight to neuron if present
    nkwargs = {
        k: v.to("neuron") if k == "weight" and v is not None else v for k, v in kwargs.items()
    }

    with track_neuron_ops():
        loss_neuron = functional.cross_entropy(logits_neuron, targets_neuron, **nkwargs)
        assert_op_runs_on_neuron("aten::cross_entropy_loss")

    if backward:
        logits_before_backward = logits_neuron.detach().cpu()
        (loss_neuron.sum() if loss_neuron.dim() > 0 else loss_neuron).backward()

    assert loss_cpu.shape == loss_neuron.shape
    assert torch.allclose(loss_cpu, loss_neuron.cpu(), rtol=rtol, atol=atol)

    if backward:
        assert torch.equal(logits_neuron.cpu(), logits_before_backward)
        assert logits_cpu.grad.shape == logits_neuron.grad.shape
        assert torch.allclose(logits_cpu.grad, logits_neuron.grad.cpu(), rtol=rtol, atol=atol)


# ── Test data for parametrized core tests ────────────────────────────────
# (id, logits, targets, kwargs)
_CORE_CASES = [
    ("minimal", torch.randn(4, 5), torch.tensor([0, 1, 2, 3], dtype=torch.long), {}),
    (
        "weights",
        torch.tensor([[2.0, 0.5, 1.0], [0.5, 1.0, 2.0], [0.1, 0.7, 3.0]]),
        torch.tensor([0, 2, 1], dtype=torch.long),
        {"weight": torch.tensor([0.1, 1.0, 2.0])},
    ),
    (
        "ignore_index",
        torch.tensor([[2.0, 0.5, 1.0], [0.5, 1.0, 2.0], [0.1, 0.7, 3.0]]),
        torch.tensor([0, -100, 1], dtype=torch.long),
        {"ignore_index": -100},
    ),
    (
        "label_smoothing",
        torch.tensor([[1.0, 2.0, 0.5], [0.2, 1.0, 3.0]]),
        torch.tensor([0, 2], dtype=torch.long),
        {"label_smoothing": 0.1},
    ),
    (
        "prob_targets",
        torch.tensor([[1.0, 2.0, 0.5], [0.2, 1.0, 3.0]]),
        torch.tensor([[0.2, 0.7, 0.1], [0.05, 0.15, 0.8]]),
        {},
    ),
    (
        "all_params_index",
        torch.tensor([[2.0, 0.5, 1.0, -0.3], [0.5, 1.0, 2.0, 0.7], [0.1, 0.7, 3.0, 1.2]]),
        torch.tensor([0, -100, 3], dtype=torch.long),
        {
            "weight": torch.tensor([0.1, 1.0, 2.0, 0.5]),
            "ignore_index": -100,
            "reduction": "sum",
            "label_smoothing": 0.2,
        },
    ),
    (
        "all_params_prob",
        torch.tensor([[2.0, 0.5, 1.0, -0.3], [0.5, 1.0, 2.0, 0.7]]),
        torch.tensor([[0.2, 0.3, 0.4, 0.1], [0.05, 0.15, 0.5, 0.3]]),
        {
            "weight": torch.tensor([0.1, 1.0, 2.0, 0.5]),
            "reduction": "sum",
            "label_smoothing": 0.1,
        },
    ),
]


@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
class TestCrossEntropy:
    def setup(self):
        """Set up test environment before each test method."""
        torch.manual_seed(42)

    # ── Core forward + backward ──────────────────────────────────────────

    @pytest.mark.parametrize("backward", [False, True])
    @pytest.mark.parametrize(
        "logits, targets, kwargs",
        [pytest.param(lg, t, k, id=name) for name, lg, t, k in _CORE_CASES],
    )
    def test_cross_entropy(self, logits, targets, kwargs, backward):
        """Test cross_entropy forward/backward across core input combinations."""
        _run_cross_entropy(logits, targets, backward=backward, **kwargs)

    @pytest.mark.parametrize("backward", [False, True])
    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_cross_entropy_reduction(self, reduction, backward):
        """Test cross_entropy with different reduction modes."""
        _run_cross_entropy(
            torch.tensor(
                [
                    [2.0, 1.5, 0.3, -1.0, 0.5],
                    [0.5, 0.8, 1.2, 2.0, -0.1],
                    [0.1, -0.3, 0.7, 1.8, -0.2],
                ]
            ),
            torch.tensor([0, 3, 3], dtype=torch.long),
            backward=backward,
            reduction=reduction,
        )

    @pytest.mark.parametrize("backward", [False, True])
    @pytest.mark.parametrize("smoothing", [0.0, 0.1, 0.3])
    def test_cross_entropy_label_smoothing_sweep(self, smoothing, backward):
        """Test cross_entropy across label smoothing values."""
        _run_cross_entropy(
            torch.tensor([[1.0, 2.0, 0.5], [0.2, 1.0, 3.0]]),
            torch.tensor([0, 2], dtype=torch.long),
            backward=backward,
            label_smoothing=smoothing,
        )

    @pytest.mark.parametrize("backward", [False, True])
    @pytest.mark.parametrize("shape", [(2, 3, 4, 4), (2, 3, 2, 3, 2)])
    def test_cross_entropy_multidimensional(self, shape, backward):
        """Test cross_entropy with multi-dimensional inputs (spatial)."""
        logits = torch.randn(shape)
        targets = torch.randint(0, shape[1], (shape[0], *shape[2:]), dtype=torch.long)
        _run_cross_entropy(logits, targets, backward=backward)

    def test_cross_entropy_multidimensional_none_backward(self):
        """Test unreduced backward with a spatial dimension."""
        shape = (2, 3, 4)
        logits = torch.randn(shape)
        targets = torch.randint(0, shape[1], (shape[0], *shape[2:]), dtype=torch.long)
        _run_cross_entropy(logits, targets, backward=True, reduction="none")

    # ── Batch size edge cases ────────────────────────────────────────────

    @pytest.mark.parametrize(
        "batch, n_classes",
        [(1, 5), (128, 10)],
        ids=["single", "large"],
    )
    def test_cross_entropy_batch_sizes(self, batch, n_classes):
        """Test backward with various batch sizes."""
        _run_cross_entropy(
            torch.randn(batch, n_classes),
            torch.randint(0, n_classes, (batch,)),
            backward=True,
        )

    # ── Gradient shape / structural tests ────────────────────────────────

    @pytest.mark.parametrize(
        "shape, targets",
        [
            ((4, 5), torch.tensor([0, 1, 2, 3])),
            ((2, 3, 4, 4), torch.randint(0, 3, (2, 4, 4))),
            ((1, 10), torch.tensor([5])),
        ],
        ids=["2d", "spatial", "single"],
    )
    def test_cross_entropy_gradient_shape(self, shape, targets):
        """Test that gradient shape always matches input shape."""
        _run_cross_entropy(torch.randn(shape), targets, backward=True)

    def test_cross_entropy_targets_receive_no_grad(self):
        """Test that targets don't receive gradients."""
        logits = torch.randn(3, 4).to("neuron").requires_grad_(True)
        targets = torch.tensor([0, 1, 2], dtype=torch.long).to("neuron")

        with track_neuron_ops():
            loss = functional.cross_entropy(logits, targets)
            assert_op_runs_on_neuron("aten::cross_entropy_loss")

        loss.backward()
        assert logits.grad is not None
        assert targets.grad is None

    # ── Ignore-index special cases ───────────────────────────────────────

    def test_cross_entropy_ignore_index_zero_gradient(self):
        """Test that ignored samples produce zero gradient."""
        logits_cpu = torch.tensor(
            [[2.0, 0.5, 1.0], [0.5, 1.0, 2.0], [0.1, 0.7, 3.0]], requires_grad=True
        )
        targets_cpu = torch.tensor([0, -100, 1], dtype=torch.long)

        loss_cpu = functional.cross_entropy(logits_cpu, targets_cpu, ignore_index=-100)
        loss_cpu.backward()

        logits_neuron = logits_cpu.detach().clone().to("neuron").requires_grad_(True)
        targets_neuron = targets_cpu.to("neuron")

        with track_neuron_ops():
            loss_neuron = functional.cross_entropy(logits_neuron, targets_neuron, ignore_index=-100)
            assert_op_runs_on_neuron("aten::cross_entropy_loss")

        loss_neuron.backward()

        assert torch.allclose(logits_cpu.grad[1], torch.zeros(3), atol=1e-6)
        assert torch.allclose(logits_neuron.grad.cpu()[1], torch.zeros(3), atol=1e-6)

    @pytest.mark.parametrize("backward", [False, True])
    def test_cross_entropy_all_ignored(self, backward):
        """Test cross_entropy when all targets are ignored — loss should be NaN."""
        logits_cpu = torch.randn(3, 4)
        targets_cpu = torch.tensor([-100, -100, -100], dtype=torch.long)

        if backward:
            logits_cpu = logits_cpu.requires_grad_(True)

        loss_cpu = functional.cross_entropy(logits_cpu, targets_cpu, ignore_index=-100)

        logits_neuron = logits_cpu.detach().clone().to("neuron")
        if backward:
            logits_neuron.requires_grad_(True)
        targets_neuron = targets_cpu.to("neuron")

        with track_neuron_ops():
            loss_neuron = functional.cross_entropy(logits_neuron, targets_neuron, ignore_index=-100)
            assert_op_runs_on_neuron("aten::cross_entropy_loss")

        assert torch.isnan(loss_cpu)
        assert torch.isnan(loss_neuron.cpu())

        if backward:
            loss_cpu.backward()
            loss_neuron.backward()
            assert logits_cpu.grad.shape == logits_neuron.grad.shape
            assert torch.isnan(logits_cpu.grad).all() == torch.isnan(logits_neuron.grad.cpu()).all()

    # ── Error / validation tests ─────────────────────────────────────────

    def test_cross_entropy_invalid_target_shape(self):
        """Test cross_entropy with invalid target shape."""
        logits = torch.randn(2, 3, 4, 4)
        targets = torch.tensor([0, 1], dtype=torch.long)

        with pytest.raises(RuntimeError) as cpu_exc:
            functional.cross_entropy(logits, targets)

        with pytest.raises(RuntimeError, match=re.escape(str(cpu_exc.value))):
            functional.cross_entropy(logits.to("neuron"), targets.to("neuron"))

    def test_cross_entropy_out_of_range_targets(self):
        """Test cross_entropy with targets outside valid class range."""
        logits = torch.randn(2, 3)
        targets = torch.tensor([1, 5], dtype=torch.long)

        with pytest.raises(IndexError) as cpu_exc:
            functional.cross_entropy(logits, targets)

        with pytest.raises(IndexError, match=re.escape(str(cpu_exc.value))):
            functional.cross_entropy(logits.to("neuron"), targets.to("neuron"))
            # The bounds check runs on the device, so the error arrives on sync.
            torch.neuron.synchronize()

    def test_cross_entropy_invalid_weight_size(self):
        """Test cross_entropy with invalid weight size."""
        logits = torch.randn(2, 3)
        targets = torch.tensor([1, 2], dtype=torch.long)
        weight = torch.tensor([0.5, 1.5])

        with pytest.raises(RuntimeError) as cpu_exc:
            functional.cross_entropy(logits, targets, weight=weight)

        with pytest.raises(RuntimeError, match=re.escape(str(cpu_exc.value))):
            functional.cross_entropy(
                logits.to("neuron"), targets.to("neuron"), weight=weight.to("neuron")
            )

    def test_cross_entropy_probability_shape_mismatch(self):
        """Test cross_entropy when probability targets have wrong shape."""
        logits = torch.randn(2, 3)
        targets = torch.tensor([[0.2, 0.3, 0.4, 0.1], [0.1, 0.2, 0.3, 0.4]])

        with pytest.raises(RuntimeError) as cpu_exc:
            functional.cross_entropy(logits, targets)

        with pytest.raises(Exception, match=re.escape(str(cpu_exc.value))):
            functional.cross_entropy(logits.to("neuron"), targets.to("neuron"))

    def test_cross_entropy_invalid_reduction(self):
        """Test cross_entropy with invalid reduction mode."""
        logits = torch.randn(2, 3)
        targets = torch.tensor([0, 1], dtype=torch.long)

        with pytest.raises(ValueError) as cpu_exc:
            functional.cross_entropy(logits, targets, reduction="invalid")

        with pytest.raises(Exception, match=re.escape(str(cpu_exc.value))):
            functional.cross_entropy(logits.to("neuron"), targets.to("neuron"), reduction="invalid")

    def test_cross_entropy_incompatible_spatial_dimensions(self):
        """Test cross_entropy with incompatible spatial dimensions."""
        logits = torch.randn(2, 3, 4, 4)
        targets = torch.randint(0, 3, (2, 5, 5), dtype=torch.long)

        with pytest.raises(RuntimeError):
            functional.cross_entropy(logits, targets)

        with pytest.raises(RuntimeError):
            functional.cross_entropy(logits.to("neuron"), targets.to("neuron"))

    # ── Large vocab tests (exercise multi-chunk code path) ───────────────

    @pytest.mark.parametrize("vocab_size", [8192, 32768])
    @pytest.mark.parametrize("backward", [False, True])
    def test_cross_entropy_large_vocab(self, vocab_size, backward):
        """Test forward/backward with vocab > _CHUNK_SIZE (4096)."""
        _run_cross_entropy(
            torch.randn(32, vocab_size),
            torch.randint(0, vocab_size, (32,)),
            backward=backward,
            rtol=1e-3,
            atol=1e-3,
        )

    @pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
    def test_cross_entropy_large_vocab_reductions(self, reduction):
        """Test all reductions with large vocab to cover chunked reduction paths."""
        _run_cross_entropy(
            torch.randn(16, 10000),
            torch.randint(0, 10000, (16,)),
            backward=True,
            reduction=reduction,
            rtol=1e-3,
            atol=1e-3,
        )

    def test_cross_entropy_large_vocab_with_weights_and_smoothing(self):
        """Test chunked path with weights, ignore_index, and label smoothing."""
        batch, vocab = 16, 8192
        targets = torch.randint(0, vocab, (batch,))
        targets[3] = -100
        _run_cross_entropy(
            torch.randn(batch, vocab),
            targets,
            backward=True,
            weight=torch.rand(vocab).abs() + 0.1,
            ignore_index=-100,
            label_smoothing=0.1,
            rtol=1e-3,
            atol=1e-3,
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "reduction, backward, extra_kwargs",
        [
            ("mean", False, {}),
            ("sum", False, {}),
            ("none", False, {}),
            ("mean", True, {}),
            ("mean", False, {"ignore_index": -100}),
            ("mean", False, {"label_smoothing": 0.1}),
            ("mean", False, {"use_weight": True}),
            ("mean", False, {"prob_targets": True}),
            ("mean", False, {"large_vocab": True}),
        ],
        ids=[
            "mean",
            "sum",
            "none",
            "mean-bwd",
            "ignore_index",
            "label_smoothing",
            "weight",
            "prob_targets",
            "large_vocab",
        ],
    )
    def test_cross_entropy_mixed_precision(self, dtype, reduction, backward, extra_kwargs):
        """Test that loss and gradient dtypes match input dtype and results
        are numerically close to CPU across all code paths."""
        n_classes = 8192 if extra_kwargs.get("large_vocab") else 10
        logits = torch.randn(4, n_classes, dtype=dtype)
        targets = torch.randint(0, n_classes, (4,), dtype=torch.long)

        kwargs = {"reduction": reduction}
        cpu_kwargs = dict(kwargs)
        if extra_kwargs.get("ignore_index") == -100:
            targets[1] = -100
            kwargs["ignore_index"] = -100
            cpu_kwargs["ignore_index"] = -100
        if extra_kwargs.get("use_weight"):
            weight = torch.rand(n_classes, dtype=dtype)
            kwargs["weight"] = weight.to("neuron")
            cpu_kwargs["weight"] = weight
        if "label_smoothing" in extra_kwargs:
            kwargs["label_smoothing"] = extra_kwargs["label_smoothing"]
            cpu_kwargs["label_smoothing"] = extra_kwargs["label_smoothing"]
        if extra_kwargs.get("prob_targets"):
            targets = torch.rand(4, n_classes, dtype=dtype).softmax(dim=-1)

        # CPU reference
        logits_cpu = logits.clone()
        if backward:
            logits_cpu = logits_cpu.requires_grad_(True)
        loss_cpu = functional.cross_entropy(logits_cpu, targets, **cpu_kwargs)

        # Neuron
        logits_neuron = logits.to("neuron")
        if backward:
            logits_neuron = logits_neuron.requires_grad_(True)
        targets_neuron = targets.to("neuron")

        loss = functional.cross_entropy(logits_neuron, targets_neuron, **kwargs)
        assert loss.dtype == dtype, f"Expected {dtype}, got {loss.dtype}"
        assert torch.allclose(loss.cpu(), loss_cpu, rtol=1e-2, atol=1e-2)

        if backward:
            (loss.sum() if loss.dim() > 0 else loss).backward()
            (loss_cpu.sum() if loss_cpu.dim() > 0 else loss_cpu).backward()
            assert (
                logits_neuron.grad.dtype == dtype
            ), f"Grad dtype {logits_neuron.grad.dtype} != {dtype}"
            assert torch.allclose(logits_neuron.grad.cpu(), logits_cpu.grad, rtol=1e-2, atol=1e-2)

    # ── Input-validation shape stability (regression) ────────────────────
    # `_validate_ce_inputs` used to bounds-check targets via boolean-mask
    # indexing (`target[target != ignore_index]`).  That is nonzero-backed:
    # the output shape depends on tensor *values*, so the number of ignored
    # targets in a batch changed the traced shape and forced a fresh compile
    # on every step.  Real SFT batches vary their padding token count
    # constantly, so this recompiled forever and device utilization sat near
    # zero.  This test pins the shape stability of the eager path.

    def test_cross_entropy_no_recompile_on_varying_ignore_count(self):
        """Varying the *count* of ignored targets at a fixed shape must not
        add compilations."""
        n_classes = 128
        targets_cpu = torch.randint(0, n_classes, (64,))
        logits = torch.randn(64, n_classes).to("neuron")

        def compile_count():
            torch.neuron.synchronize()
            return torch_neuronx._C._get_compilation_cache_stats()["total_entries"]

        # Warm up: the first call compiles for this shape.
        functional.cross_entropy(logits, targets_cpu.to("neuron"), ignore_index=-100)
        baseline = compile_count()

        for n_ignored in (0, 7, 31, 63):
            targets = targets_cpu.clone()
            targets[:n_ignored] = -100
            functional.cross_entropy(logits, targets.to("neuron"), ignore_index=-100)

        assert compile_count() == baseline, (
            "cross_entropy recompiled when the number of ignored targets changed; "
            "input validation must not use value-dependent (nonzero-backed) shapes"
        )

    # ── Cached-dispatch regressions ──────────────────────────────────────

    def test_backward_does_not_mutate_logits(self):
        """The backward must NOT write the gradient over the caller's logits.

        Guards a real bug on main: the backward is not in-place (input 0 is the saved
        LOGITS, read-only; the return value is a fresh gradient), but on main the op
        was named with a trailing underscore, and kernel._call_impl donates output 0
        onto input 0 for any single-output op whose name ends in "_". So `logits` came
        back holding the gradient. Silent, because grad_input is logits-shaped.

        The alias-free schema (no `Tensor(a!) self`) keeps buffer donation off on
        the C++ cached path, which is why this passes.
        """
        logits = torch.randn(8, 10).to("neuron").requires_grad_(True)
        targets = torch.randint(0, 10, (8,)).to("neuron")
        snapshot = logits.detach().clone()

        loss = functional.cross_entropy(logits, targets)
        assert loss.grad_fn is not None, "grad_fn missing: autograd not wired"
        loss.backward()

        assert torch.equal(
            logits.detach().cpu(), snapshot.cpu()
        ), "backward mutated the caller's logits (buffer donation re-enabled?)"
        assert logits.grad is not None

    def test_retain_graph_double_backward_matches(self):
        """Two backward passes over a retained graph must give the same gradient.

        Fails if the logits are clobbered by the first backward.
        """
        logits_cpu = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        lc = logits_cpu.clone().requires_grad_(True)
        functional.cross_entropy(lc, targets).backward()

        ln = logits_cpu.detach().clone().to("neuron").requires_grad_(True)
        out = functional.cross_entropy(ln, targets.to("neuron"))
        out.backward(retain_graph=True)
        first = ln.grad.detach().clone()
        ln.grad = None
        out.backward()
        second = ln.grad.detach().clone()

        assert torch.allclose(first.cpu(), second.cpu(), rtol=1e-4, atol=1e-4)
        assert torch.allclose(first.cpu(), lc.grad, rtol=1e-3, atol=1e-3)

    def test_ignore_index_forks_the_cache_key(self):
        """Same shapes, different ignore_index -> different NEFFs.

        ignore_index is position 4 of static_argnums=(3, 4, 5). Without it in the
        cache key these two calls collide and the second replays the first's NEFF.
        Both calls are in ONE test so they share a process even under pytest-xdist.
        """
        logits = torch.tensor([[2.0, 0.5, 1.0], [0.5, 1.0, 2.0], [0.1, 0.7, 3.0]])
        targets = torch.tensor([0, 2, 1], dtype=torch.long)
        ln, tn = logits.to("neuron"), targets.to("neuron")

        for ignore in (-100, 2):
            expected = functional.cross_entropy(logits, targets, ignore_index=ignore)
            got = functional.cross_entropy(ln, tn, ignore_index=ignore)
            assert torch.allclose(
                expected, got.cpu(), rtol=1e-4, atol=1e-4
            ), f"ignore_index={ignore}: {got.cpu()} != {expected} (cache-key collision?)"

    def test_reduction_forks_the_cache_key(self):
        """Same shapes, different reduction -> different NEFFs, in ONE process."""
        logits = torch.randn(3, 5)
        targets = torch.tensor([0, 3, 4])
        ln, tn = logits.to("neuron"), targets.to("neuron")

        for reduction in ("none", "mean", "sum"):
            expected = functional.cross_entropy(logits, targets, reduction=reduction)
            got = functional.cross_entropy(ln, tn, reduction=reduction)
            assert torch.allclose(
                expected, got.cpu(), rtol=1e-4, atol=1e-4
            ), f"reduction={reduction}: cache-key collision"

    def test_label_smoothing_forks_the_cache_key(self):
        """Same shapes, different label_smoothing -> different NEFFs, one process."""
        logits = torch.tensor([[1.0, 2.0, 0.5], [0.2, 1.0, 3.0]])
        targets = torch.tensor([0, 2], dtype=torch.long)
        ln, tn = logits.to("neuron"), targets.to("neuron")

        for smoothing in (0.0, 0.1, 0.3):
            expected = functional.cross_entropy(logits, targets, label_smoothing=smoothing)
            got = functional.cross_entropy(ln, tn, label_smoothing=smoothing)
            assert torch.allclose(
                expected, got.cpu(), rtol=1e-4, atol=1e-4
            ), f"label_smoothing={smoothing}: cache-key collision"

    def test_no_batch_dim_1d_input(self):
        """1-D input (C,) with a scalar target, the no_batch path.

        This PR moved the no_batch unsqueeze from preprocessing into the traced
        function, and nothing else in this file exercises a 1-D input.
        """
        logits = torch.randn(7)
        target = torch.tensor(3)
        expected = functional.cross_entropy(logits, target)
        got = functional.cross_entropy(logits.to("neuron"), target.to("neuron"))
        assert expected.shape == got.shape
        assert torch.allclose(expected, got.cpu(), rtol=1e-4, atol=1e-4)

    def test_differentiable_target_gets_no_gradient(self):
        """A differentiable target is accepted and receives no gradient.

        The grad_fn is gated on the logits, so when only the target requires grad there
        is no grad_fn and .backward() fails loudly instead of silently leaving
        target.grad as None. Do not make a differentiable target raise: the upstream
        OpInfo suites set requires_grad=True on every tensor input, so a raise fires on
        ordinary probability-target calls.
        """
        probs = torch.rand(4, 6).softmax(dim=-1).to("neuron").requires_grad_(True)

        # logits require grad: gradient flows to the logits only
        logits = torch.randn(4, 6).to("neuron").requires_grad_(True)
        functional.cross_entropy(logits, probs).backward()
        assert logits.grad is not None
        assert probs.grad is None, "target gradient is not implemented"

        # only the target requires grad: no graph is built
        loss = functional.cross_entropy(torch.randn(4, 6).to("neuron"), probs)
        assert loss.grad_fn is None
        with pytest.raises(RuntimeError, match="does not require grad"):
            loss.backward()

    def test_oob_target_by_autograd_mode(self):
        """An out-of-bounds target raises IndexError in every autograd mode, on a cold
        and a warm cache alike.

        The check lives in the traced graph, so it runs on every execution rather than
        only where Python runs. inference_mode is the case that pins this: it excludes
        the autograd keyset, so none of our Python runs and a host-side check would be
        skipped here.

        The check runs on the device, so the error surfaces on synchronize rather than
        at the call. Each block syncs for that reason, and so the fault is observed
        before the next one starts.
        """
        logits = torch.randn(4, 6).to("neuron")
        good = torch.randint(0, 6, (4,)).to("neuron")
        bad = good.clone()
        bad[0] = 99  # out of range for 6 classes

        # cold cache
        with pytest.raises(IndexError):
            functional.cross_entropy(logits, bad)
            torch.neuron.synchronize()

        # warm the NEFF for this shape with a valid target
        functional.cross_entropy(logits, good)

        with pytest.raises(IndexError):
            functional.cross_entropy(logits, bad)
            torch.neuron.synchronize()
        with torch.no_grad(), pytest.raises(IndexError):
            functional.cross_entropy(logits, bad)
            torch.neuron.synchronize()
        with torch.inference_mode(), pytest.raises(IndexError):
            functional.cross_entropy(logits, bad)
            torch.neuron.synchronize()


class TestCrossEntropyUnderDispatchMode:
    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_dispatch_mode_sees_one_loss_op(self, requires_grad):
        """A TorchDispatchMode sees the loss as one op (aten.cross_entropy_loss), not
        the fused kernel's internal ops. test_meta cross-refs every observed op on meta,
        where the internal set_ cannot run."""
        from torch.utils._python_dispatch import TorchDispatchMode

        seen = []

        class Recorder(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                seen.append(str(func))
                return func(*args, **(kwargs or {}))

        logits = torch.randn(2, 3)
        targets = torch.tensor([1, 0])
        logits_neuron = logits.to("neuron").requires_grad_(requires_grad)
        with Recorder():
            result = functional.cross_entropy(logits_neuron, targets.to("neuron"))
        torch.testing.assert_close(result.cpu(), functional.cross_entropy(logits, targets))
        assert "aten.cross_entropy_loss.default" in seen, seen
        assert not any("set_" in op or "empty_like" in op for op in seen), seen
        if requires_grad:
            result.backward()
            expected = logits.clone().requires_grad_()
            functional.cross_entropy(expected, targets).backward()
            torch.testing.assert_close(logits_neuron.grad.cpu(), expected.grad)

    def test_selective_checkpoint_keeps_the_fused_kernel(self):
        """Selective activation checkpointing pushes its own dispatch modes. The loss
        keeps the fused kernel under them, so the (N, vocab) log-softmax is not
        materialized, and values and grads still match CPU."""
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            checkpoint,
            create_selective_checkpoint_contexts,
        )

        seen = []

        def policy(ctx, op, *args, **kwargs):
            seen.append(str(op))
            return CheckpointPolicy.PREFER_RECOMPUTE

        logits = torch.randn(4, 7)
        targets = torch.tensor([1, 0, 6, 3])
        logits_neuron = logits.to("neuron").requires_grad_()
        result = checkpoint(
            functional.cross_entropy,
            logits_neuron,
            targets.to("neuron"),
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(policy),
        )
        result.backward()
        expected = logits.clone().requires_grad_()
        reference = functional.cross_entropy(expected, targets)
        reference.backward()
        torch.testing.assert_close(result.detach().cpu(), reference.detach())
        torch.testing.assert_close(logits_neuron.grad.cpu(), expected.grad)
        assert not any("_log_softmax" in op for op in seen), seen

    def test_selective_checkpoint_under_a_forward_only_mode(self):
        """A non-SAC mode around only the forward must not change the path: the
        recompute runs without it, and non-reentrant checkpoint needs both passes to
        run the same ops."""
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            checkpoint,
            create_selective_checkpoint_contexts,
        )

        class Passthrough(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        def policy(ctx, op, *args, **kwargs):
            return CheckpointPolicy.PREFER_RECOMPUTE

        def loss_fn(x, t):
            return functional.cross_entropy(x * 2, t)

        torch.manual_seed(0)
        logits = torch.randn(8, 11)
        targets = torch.randint(0, 11, (8,))
        logits_neuron = logits.to("neuron").requires_grad_()
        with Passthrough():
            result = checkpoint(
                loss_fn,
                logits_neuron,
                targets.to("neuron"),
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(policy),
            )
        result.backward()
        expected = logits.clone().requires_grad_()
        reference = loss_fn(expected, targets)
        reference.backward()
        torch.testing.assert_close(result.detach().cpu(), reference.detach())
        torch.testing.assert_close(logits_neuron.grad.cpu(), expected.grad)

    def test_make_fx_records_the_loss(self):
        """A real-mode make_fx trace records the loss ops, so replaying the graph with
        new inputs recomputes the loss instead of returning a baked constant."""
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x, t):
            return functional.cross_entropy(x, t)

        x0, t = torch.randn(2, 3).to("neuron"), torch.tensor([1, 0]).to("neuron")
        gm = make_fx(fn, tracing_mode="real")(x0, t)
        targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        assert "aten.cross_entropy_loss.default" in targets, targets
        x1 = torch.randn(2, 3)
        torch.testing.assert_close(
            gm(x1.to("neuron"), t).cpu(), functional.cross_entropy(x1, t.cpu())
        )

    def test_make_fx_over_selective_checkpoint_records_the_loss(self):
        """A make_fx trace over SAC records the loss op, so a replay recomputes the loss
        instead of returning an allocation."""
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            checkpoint,
            create_selective_checkpoint_contexts,
        )

        def policy(ctx, op, *args, **kwargs):
            return CheckpointPolicy.PREFER_RECOMPUTE

        def step(x, t):
            return checkpoint(
                lambda x, t: functional.cross_entropy(x * 2, t),
                x,
                t,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(policy),
            )

        torch.manual_seed(0)
        x0, t = torch.randn(8, 11), torch.randint(0, 11, (8,))
        gm = make_fx(step, tracing_mode="real")(x0.to("neuron"), t.to("neuron"))
        targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        assert "aten.cross_entropy_loss.default" in targets, targets
        x1 = torch.randn(8, 11)
        torch.testing.assert_close(
            gm(x1.to("neuron"), t.to("neuron")).cpu(), functional.cross_entropy(x1 * 2, t)
        )


def _ce_step(x, t):
    return functional.cross_entropy(x * 2, t)


def _checkpointed(kind):
    """Wrap _ce_step in one of the checkpoint kinds Eric's review swept."""
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    def sac(policy_value):
        return lambda: create_selective_checkpoint_contexts(lambda ctx, op, *a, **k: policy_value)

    if kind == "none":
        return _ce_step
    if kind == "plain":
        return lambda x, t: checkpoint(_ce_step, x, t, use_reentrant=False)
    if kind == "reentrant":
        return lambda x, t: checkpoint(_ce_step, x, t, use_reentrant=True)
    policy = {
        "sac_recompute": CheckpointPolicy.PREFER_RECOMPUTE,
        "sac_must_save": CheckpointPolicy.MUST_SAVE,
    }[kind]
    return lambda x, t: checkpoint(_ce_step, x, t, use_reentrant=False, context_fn=sac(policy))


def _mode(kind):
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    return {"recorder": Recorder, "flop_counter": lambda: FlopCounterMode(display=False)}[kind]()


_CHECKPOINTS = ["none", "plain", "reentrant", "sac_recompute", "sac_must_save"]
_MODES = ["no_mode", "recorder_fwd", "recorder_fwd_bwd", "flop_counter_fwd", "flop_counter_fwd_bwd"]


class TestCrossEntropyCheckpointModeGrid:
    """Every checkpoint kind under every mode placement. Checkpoint reruns the forward
    in the backward, so both passes must take the same path whatever modes are active
    in only one of them."""

    @staticmethod
    def _inputs():
        torch.manual_seed(0)
        return torch.randn(8, 11), torch.randint(0, 11, (8,))

    @pytest.mark.parametrize("mode", _MODES)
    @pytest.mark.parametrize("ckpt", _CHECKPOINTS)
    def test_loss_and_grad_match_cpu(self, ckpt, mode):
        from contextlib import nullcontext

        logits, targets = self._inputs()
        fn = _checkpointed(ckpt)
        x = logits.to("neuron").requires_grad_()
        t = targets.to("neuron")
        mode_kind = None if mode == "no_mode" else mode.rsplit("_fwd", 1)[0]
        around_bwd = mode.endswith("_fwd_bwd")
        ctx = _mode(mode_kind) if mode_kind else nullcontext()
        with ctx:
            loss = fn(x, t)
            if around_bwd:
                loss.backward()
        if not around_bwd:
            loss.backward()
        expected = logits.clone().requires_grad_()
        reference = _ce_step(expected, targets)
        reference.backward()
        torch.testing.assert_close(loss.detach().cpu(), reference.detach())
        torch.testing.assert_close(x.grad.cpu(), expected.grad)

    @pytest.mark.parametrize("ckpt", ["plain", "sac_recompute"])
    def test_make_fx_forward_then_backward_outside(self, ckpt):
        """make_fx traces only the forward; the backward runs outside the tracer, so the
        recompute sees no tracer."""
        from torch.fx.experimental.proxy_tensor import make_fx

        logits, targets = self._inputs()
        fn = _checkpointed(ckpt)
        x = logits.to("neuron").requires_grad_()
        stash = []

        def traced(x, t):
            loss = fn(x, t)
            stash.append(loss)
            return loss

        make_fx(traced, tracing_mode="real")(x, targets.to("neuron"))
        stash[0].backward()
        expected = logits.clone().requires_grad_()
        _ce_step(expected, targets).backward()
        torch.testing.assert_close(x.grad.cpu(), expected.grad)

    @pytest.mark.parametrize("ckpt", ["none", "plain", "sac_recompute"])
    def test_make_fx_train_step_replays_loss_and_grad(self, ckpt):
        """A traced train step replays with new inputs: both the loss and the gradient
        are recomputed, not baked from the trace inputs."""
        from torch.fx.experimental.proxy_tensor import make_fx

        fn = _checkpointed(ckpt)

        def step(x, t):
            x = x.detach().requires_grad_()
            loss = fn(x, t)
            (gx,) = torch.autograd.grad(loss, x)
            return loss, gx

        logits, targets = self._inputs()
        t = targets.to("neuron")
        gm = make_fx(step, tracing_mode="real")(logits.to("neuron"), t)
        new_logits = torch.randn(8, 11)
        loss, grad = gm(new_logits.to("neuron"), t)
        expected = new_logits.clone().requires_grad_()
        reference = _ce_step(expected, targets)
        reference.backward()
        torch.testing.assert_close(loss.cpu(), reference.detach())
        torch.testing.assert_close(grad.cpu(), expected.grad)
