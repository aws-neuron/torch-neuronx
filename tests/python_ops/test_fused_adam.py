import contextlib
import os

import pytest
import torch

import torch_neuronx
from tests.utils.neuron_test_utils import assert_op_runs_on_neuron, track_neuron_ops


class TestFusedAdamW:
    def _compare_optimizer_states(self, cpu_opt, neuron_opt):
        """Compare optimizer internal states between CPU and Neuron."""
        cpu_params = list(cpu_opt.param_groups[0]["params"])
        neuron_params = list(neuron_opt.param_groups[0]["params"])

        for cpu_param, neuron_param in zip(cpu_params, neuron_params, strict=False):
            cpu_state = cpu_opt.state.get(cpu_param, {})
            neuron_state = neuron_opt.state.get(neuron_param, {})

            # Compare state keys
            assert set(cpu_state.keys()) == set(neuron_state.keys()), (
                f"State keys mismatch: CPU={set(cpu_state.keys())}, "
                f"Neuron={set(neuron_state.keys())}"
            )

            # Compare state values
            for key in cpu_state:
                if key == "step":
                    # Step is a tensor, compare values
                    cpu_step = (
                        cpu_state[key].item() if hasattr(cpu_state[key], "item") else cpu_state[key]
                    )
                    neuron_step = (
                        neuron_state[key].cpu().item()
                        if hasattr(neuron_state[key], "item")
                        else neuron_state[key]
                    )
                    assert (
                        cpu_step == neuron_step
                    ), f"Step count mismatch: CPU={cpu_step}, Neuron={neuron_step}"
                else:
                    # Other state variables (exp_avg, exp_avg_sq, max_exp_avg_sq)
                    torch.testing.assert_close(
                        neuron_state[key].cpu(),
                        cpu_state[key],
                        rtol=1e-5 if cpu_state[key].dtype == torch.float32 else 1e-3,
                        atol=1e-6 if cpu_state[key].dtype == torch.float32 else 1e-3,
                        msg=f"State '{key}' mismatch",
                    )

    @pytest.mark.parametrize("skip_expert", [False, True], ids=["equal-counters", "skipped-expert"])
    def test_fused_adamw_per_parameter_steps(self, skip_expert, record_property):
        """Bias corrections use each active parameter's runtime counter."""
        import json
        from unittest.mock import patch

        from torch_neuronx.python_ops.torch_mlir.ops import optimizer as optimizer_ops

        if not optimizer_ops._has_nki_adam_kernels:
            pytest.skip("Requires the NKI fused AdamW implementation")

        shapes = [(128,), (128, 2)]
        params_cpu = [
            torch.linspace(-0.02, 0.02, torch.Size(shape).numel()).reshape(shape).requires_grad_()
            for shape in shapes
        ]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_() for p in params_cpu]
        optimizer_cpu = torch.optim.AdamW(params_cpu, lr=4e-4, fused=True)
        optimizer_neuron = torch.optim.AdamW(params_neuron, lr=4e-4, fused=True)
        expert_activity = (False, True, False, True) if skip_expert else (True,) * 4
        expected_steps = [0, 0]
        parameter_checks = []
        full_group_lowering_count = None

        with (
            patch.object(
                optimizer_ops,
                "_make_adam_compute_fn",
                wraps=optimizer_ops._make_adam_compute_fn,
            ) as make_compute_fn,
            patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused_call,
        ):
            for step, expert_active in enumerate(expert_activity, start=1):
                active = (True, expert_active)
                for i, (cpu_param, neuron_param) in enumerate(
                    zip(params_cpu, params_neuron, strict=True)
                ):
                    grad = torch.linspace(0.1, 0.2, cpu_param.numel()).reshape(cpu_param.shape)
                    grad = grad * (1.0 + 0.1 * step)
                    cpu_param.grad = grad if active[i] else None
                    neuron_param.grad = grad.to("neuron") if active[i] else None
                    expected_steps[i] += int(active[i])

                optimizer_cpu.step()
                with track_neuron_ops():
                    optimizer_neuron.step()
                    assert_op_runs_on_neuron("_fused_adamw_")

                # The last fused call is Neuron's: verify its actual grouped counters.
                grouped_params = fused_call.call_args.args[0]
                grouped_steps = [t.cpu().item() for t in fused_call.call_args.args[5]]
                assert all(p.device.type == "neuron" for p in grouped_params)
                assert len(grouped_params) == sum(active)
                assert grouped_steps == [
                    n for n, used in zip(expected_steps, active, strict=True) if used
                ]

                self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)
                own_steps = []
                max_parameter_errors = []
                moment_errors = []
                for i, (cpu_param, neuron_param) in enumerate(
                    zip(params_cpu, params_neuron, strict=True)
                ):
                    cpu_state = optimizer_cpu.state.get(cpu_param, {})
                    neuron_state = optimizer_neuron.state.get(neuron_param, {})
                    if expected_steps[i] == 0:
                        assert not cpu_state and not neuron_state
                        own_steps.append(None)
                    else:
                        assert cpu_state["step"].item() == expected_steps[i]
                        assert neuron_state["step"].cpu().item() == expected_steps[i]
                        own_steps.append(expected_steps[i])
                    moment_errors.append(
                        {
                            key: (neuron_state[key].cpu() - cpu_state[key]).abs().max().item()
                            for key in ("exp_avg", "exp_avg_sq")
                            if key in cpu_state
                        }
                    )
                    expected = cpu_param.detach().clone()
                    actual = neuron_param.detach().cpu().clone()
                    max_parameter_errors.append((actual - expected).abs().max().item())
                    parameter_checks.append((step, i, actual, expected))

                if expert_active:
                    if full_group_lowering_count is None:
                        full_group_lowering_count = make_compute_fn.call_count
                    else:
                        assert (
                            make_compute_fn.call_count == full_group_lowering_count
                        ), "Counter values changed without changing two-parameter metadata"

                record_property(
                    f"step_{step}",
                    json.dumps(
                        {
                            "active": active,
                            "grouped_steps": grouped_steps,
                            "own_steps": own_steps,
                            "parameter_max_abs": max_parameter_errors,
                            "moment_max_abs": moment_errors,
                            "lowering_calls": make_compute_fn.call_count,
                        }
                    ),
                )

        # Check every update after completing skip/resume and cache-reuse coverage.
        for step, i, actual, expected in parameter_checks:
            torch.testing.assert_close(
                actual,
                expected,
                rtol=1e-5,
                atol=1e-6,
                msg=f"Parameter {i} after update {step} used the wrong bias correction",
            )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_fused_adamw_basic(self, dtype):
        """Test AdamW fused accuracy against CPU."""
        torch.manual_seed(42)

        param_cpu = torch.randn(10, dtype=dtype, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.AdamW([param_cpu], lr=0.001, fused=False)
        optimizer_neuron = torch.optim.AdamW([param_neuron], lr=0.001, fused=True)

        for _ in range(3):
            loss_cpu = param_cpu.sum()
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = param_neuron.sum()
            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_multiple_params(self):
        """Test AdamW with multiple parameters of different shapes."""
        torch.manual_seed(42)

        # Params with different shapes
        params_cpu = [
            torch.randn(10, requires_grad=True),
            torch.randn(5, 8, requires_grad=True),
            torch.randn(3, 4, 2, requires_grad=True),
            torch.randn(100, requires_grad=True),
        ]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_(True) for p in params_cpu]

        optimizer_cpu = torch.optim.AdamW(params_cpu, lr=0.01, fused=False)
        optimizer_neuron = torch.optim.AdamW(params_neuron, lr=0.01, fused=True)

        for _ in range(2):
            loss_cpu = sum(p.sum() for p in params_cpu)
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = sum(p.sum() for p in params_neuron)
            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    @pytest.mark.parametrize(
        "lr,betas,weight_decay,eps",
        [
            (0.001, (0.9, 0.999), 0.01, 1e-8),  # defaults
            (0.1, (0.8, 0.95), 0.01, 1e-6),  # high lr
            (0.01, (0.95, 0.999), 0.1, 1e-7),  # high weight decay
            (0.005, (0.85, 0.9), 0.0, 1e-5),  # no weight decay
        ],
    )
    def test_fused_adamw_different_hyperparams(self, lr, betas, weight_decay, eps):
        """Test AdamW with different hyperparameters."""
        torch.manual_seed(42)

        param_cpu = torch.randn(20, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.AdamW(
            [param_cpu], lr=lr, betas=betas, weight_decay=weight_decay, eps=eps, fused=False
        )
        optimizer_neuron = torch.optim.AdamW(
            [param_neuron], lr=lr, betas=betas, weight_decay=weight_decay, eps=eps, fused=True
        )

        for _ in range(3):
            loss_cpu = param_cpu.pow(2).sum()
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = param_neuron.pow(2).sum()
            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_large_tensors(self):
        """Test AdamW with larger tensors."""
        torch.manual_seed(42)

        param_cpu = torch.randn(1000, 512, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.AdamW([param_cpu], lr=0.001, fused=False)
        optimizer_neuron = torch.optim.AdamW([param_neuron], lr=0.001, fused=True)

        loss_cpu = param_cpu.mean()
        loss_cpu.backward()
        optimizer_cpu.step()

        loss_neuron = param_neuron.mean()
        loss_neuron.backward()

        with track_neuron_ops():
            optimizer_neuron.step()
            assert_op_runs_on_neuron("_fused_adamw_")

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_zero_grad(self):
        """Test AdamW with zero gradients."""
        torch.manual_seed(42)

        param_cpu = torch.randn(10, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.AdamW([param_cpu], lr=0.001, fused=False)
        optimizer_neuron = torch.optim.AdamW([param_neuron], lr=0.001, fused=True)

        # Set zero gradients
        param_cpu.grad = torch.zeros_like(param_cpu)
        param_neuron.grad = torch.zeros_like(param_neuron)

        optimizer_cpu.step()

        with track_neuron_ops():
            optimizer_neuron.step()
            assert_op_runs_on_neuron("_fused_adamw_")

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_mixed_shapes(self):
        """Test AdamW with mixed parameter shapes including scalars and vectors."""
        torch.manual_seed(42)

        params_cpu = [
            torch.randn(1, requires_grad=True),
            torch.randn(50, requires_grad=True),  # 1D
            torch.randn(10, 10, requires_grad=True),  # 2D
            torch.randn(2, 3, 4, requires_grad=True),  # 3D
        ]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_(True) for p in params_cpu]

        optimizer_cpu = torch.optim.AdamW(params_cpu, lr=0.005, weight_decay=0.1, fused=False)
        optimizer_neuron = torch.optim.AdamW(params_neuron, lr=0.005, weight_decay=0.1, fused=True)

        for step in range(2):
            # change loss each step
            if step == 0:
                loss_cpu = sum(p.abs().sum() for p in params_cpu)
                loss_neuron = sum(p.abs().sum() for p in params_neuron)
            else:
                loss_cpu = sum(p.pow(2).mean() for p in params_cpu)
                loss_neuron = sum(p.pow(2).mean() for p in params_neuron)

            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_non_128_divisible_shapes(self):
        """Test AdamW with param sizes not divisible by 128 (exercises padding path)."""
        torch.manual_seed(42)

        # 129 % 128 = 1, 200 % 128 = 72, 300 % 128 = 44
        params_cpu = [
            torch.randn(129, requires_grad=True),
            torch.randn(10, 20, requires_grad=True),  # 200 elements
            torch.randn(300, requires_grad=True),
        ]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_(True) for p in params_cpu]

        optimizer_cpu = torch.optim.AdamW(params_cpu, lr=0.01, fused=False)
        optimizer_neuron = torch.optim.AdamW(params_neuron, lr=0.01, fused=True)

        for _ in range(3):
            sum(p.sum() for p in params_cpu).backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            sum(p.sum() for p in params_neuron).backward()
            optimizer_neuron.step()
            optimizer_neuron.zero_grad()

        for pc, pn in zip(params_cpu, params_neuron, strict=False):
            torch.testing.assert_close(pn.detach().cpu(), pc.detach(), rtol=1e-4, atol=1e-4)

    def test_fused_adamw_flag_variants_in_one_process(self):
        """Run both values of amsgrad, and of maximize, inside one test body.

        The kernel cache is per process and keys on compute_fn's code object, which
        every closure from one def shares. When the flags were captured rather than
        passed, the first combination to run installed its kernel and later ones
        lowered its graph: maximize=True kept the un-negated gradient, amsgrad=True
        never updated max_exp_avg_sq. The per-flag tests below only catch that when
        they happen to share a process in the right order; this asserts it directly.
        False runs first because it is the value that installs the kernel.
        """
        for flag in ("amsgrad", "maximize"):
            for value in (False, True):
                torch.manual_seed(42)

                param_cpu = torch.randn(16, requires_grad=True)
                param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

                opt_cpu = torch.optim.AdamW([param_cpu], lr=0.01, fused=False, **{flag: value})
                opt_neuron = torch.optim.AdamW([param_neuron], lr=0.01, fused=True, **{flag: value})

                for _ in range(2):
                    param_cpu.pow(2).sum().backward()
                    opt_cpu.step()
                    opt_cpu.zero_grad()

                    param_neuron.pow(2).sum().backward()
                    opt_neuron.step()
                    opt_neuron.zero_grad()

                self._compare_optimizer_states(opt_cpu, opt_neuron)
                torch.testing.assert_close(
                    param_neuron.detach().cpu(), param_cpu.detach(), rtol=1e-4, atol=1e-4
                )

    def test_fused_adamw_amsgrad(self):
        """Test AdamW with AMSGrad enabled."""
        torch.manual_seed(42)

        param_cpu = torch.randn(20, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.AdamW([param_cpu], lr=0.01, amsgrad=True, fused=False)
        optimizer_neuron = torch.optim.AdamW([param_neuron], lr=0.01, amsgrad=True, fused=True)

        for _ in range(3):
            loss_cpu = param_cpu.pow(2).sum()
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = param_neuron.pow(2).sum()
            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_maximize(self):
        """Test AdamW with maximize=True."""
        torch.manual_seed(42)

        param_cpu = torch.randn(15, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.AdamW([param_cpu], lr=0.01, maximize=True, fused=False)
        optimizer_neuron = torch.optim.AdamW([param_neuron], lr=0.01, maximize=True, fused=True)

        for _ in range(2):
            loss_cpu = param_cpu.sum()
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = param_neuron.sum()
            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_tensor_lr(self):
        """Test AdamW with tensor learning rate."""
        torch.manual_seed(42)

        param_cpu = torch.randn(20, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.AdamW([param_cpu], lr=torch.tensor(0.01), fused=False)
        optimizer_neuron = torch.optim.AdamW(
            [param_neuron], lr=torch.tensor(0.01, device="neuron"), fused=True
        )

        for _ in range(3):
            loss_cpu = param_cpu.pow(2).sum()
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = param_neuron.pow(2).sum()
            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_buffer_donation(self):
        """Test that fused AdamW properly donates buffers for in-place updates."""
        torch.manual_seed(42)

        # Create parameters as leaf tensors on neuron device
        params = [
            torch.randn(50, device="neuron", requires_grad=True),
            torch.randn(10, 10, device="neuron", requires_grad=True),
        ]

        # Store original data pointers
        param_ptrs = [p.data_ptr() for p in params]

        optimizer = torch.optim.AdamW(params, lr=0.001, fused=True)

        # Run a few optimization steps
        for _ in range(3):
            loss = sum(p.sum() for p in params)
            loss.backward()

            with track_neuron_ops():
                optimizer.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer.zero_grad()

        # Verify parameters were updated in-place (same pointers)
        for i, param in enumerate(params):
            assert (
                param.data_ptr() == param_ptrs[i]
            ), f"Parameter {i} should be updated in-place with buffer donation"

        # Verify optimizer state tensors also maintain their pointers
        for param in params:
            state = optimizer.state[param]
            exp_avg_ptr = state["exp_avg"].data_ptr()
            exp_avg_sq_ptr = state["exp_avg_sq"].data_ptr()

            # Run one more step
            loss = param.sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # State tensors should also be updated in-place
            assert state["exp_avg"].data_ptr() == exp_avg_ptr, "exp_avg should be updated in-place"
            assert (
                state["exp_avg_sq"].data_ptr() == exp_avg_sq_ptr
            ), "exp_avg_sq should be updated in-place"

    def test_fused_adamw_amsgrad_buffer_donation(self):
        """Test buffer donation with AMSGrad enabled."""
        torch.manual_seed(42)

        param = torch.randn(30, device="neuron", requires_grad=True)
        param_ptr = param.data_ptr()

        optimizer = torch.optim.AdamW([param], lr=0.01, amsgrad=True, fused=True)

        # Run optimization steps
        for _ in range(3):
            loss = param.pow(2).sum()
            loss.backward()

            with track_neuron_ops():
                optimizer.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer.zero_grad()

        # Verify parameter was updated in-place
        assert param.data_ptr() == param_ptr, "Parameter should be updated in-place"

        # Verify all optimizer state tensors maintain their pointers
        state = optimizer.state[param]
        exp_avg_ptr = state["exp_avg"].data_ptr()
        exp_avg_sq_ptr = state["exp_avg_sq"].data_ptr()
        max_exp_avg_sq_ptr = state["max_exp_avg_sq"].data_ptr()

        # Run one more step
        loss = param.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # All state tensors should be updated in-place
        assert state["exp_avg"].data_ptr() == exp_avg_ptr, "exp_avg should be updated in-place"
        assert (
            state["exp_avg_sq"].data_ptr() == exp_avg_sq_ptr
        ), "exp_avg_sq should be updated in-place"
        assert (
            state["max_exp_avg_sq"].data_ptr() == max_exp_avg_sq_ptr
        ), "max_exp_avg_sq should be updated in-place with AMSGrad"

    def test_fused_adamw_scalar_params(self):
        """Test AdamW with scalar (0-dim) params mixed with normal ones.

        Reproduces the CLIP logit_scale failure where a scalar param caused
        the NKI kernel to crash with: error: invalid shape: cannot be empty
        """
        torch.manual_seed(42)

        params_cpu = [
            torch.randn((), requires_grad=True),  # scalar — triggers the bug
            torch.randn(49408, 768, requires_grad=True),
            torch.randn(768, requires_grad=True),
        ]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_(True) for p in params_cpu]

        optimizer_cpu = torch.optim.AdamW(
            params_cpu, lr=4e-4, betas=(0.9, 0.999), weight_decay=0.01, fused=False
        )
        optimizer_neuron = torch.optim.AdamW(
            params_neuron, lr=4e-4, betas=(0.9, 0.999), weight_decay=0.01, fused=True
        )

        for _ in range(3):
            loss_cpu = sum(p.sum() for p in params_cpu)
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = sum(p.sum() for p in params_neuron)
            loss_neuron.backward()
            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adamw_mixed_zero_size_params(self):
        """Test AdamW with zero-size parameters mixed with normal ones.

        Reproduces the FSDPv2 scenario where DTensor sharding produces zero-size
        parameter shards. Without the fix in optimizer.py, neuronx-cc crashes
        with NCC_ITEN404 when compiling the fused adamw HLO.
        """
        torch.manual_seed(42)

        # Mix of normal and zero-size params in the same optimizer group,
        # mirroring FSDPv2 last-rank shards from the actual failure logs
        params_cpu = [
            torch.randn(39, 768, requires_grad=True),
            torch.randn(0, 768, requires_grad=True),  # zero-size shard
            torch.randn(12, requires_grad=True),
            torch.randn(12, 768, requires_grad=True),
        ]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_(True) for p in params_cpu]

        optimizer_cpu = torch.optim.AdamW(params_cpu, lr=0.001, fused=False)
        optimizer_neuron = torch.optim.AdamW(params_neuron, lr=0.001, fused=True)

        for _step in range(3):
            loss_cpu = sum(p.sum() for p in params_cpu)
            loss_cpu.backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            loss_neuron = sum(p.sum() for p in params_neuron)
            loss_neuron.backward()

            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)


class TestFusedAdamWNKI:
    """Tests specific to the NKI kernel implementation."""

    @pytest.fixture(autouse=True)
    def _default_lowering(self, monkeypatch):
        # These tests cover the compiled lowering. The dynamic NKI kernel serves _fused_adamw_
        # by default and compiles nothing for a new parameter list.
        monkeypatch.setenv("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "0")

    def test_no_recompile_across_steps(self):
        """NKI kernels should compile once and cache across optimizer steps."""
        from unittest.mock import patch

        from torch_neuronx.neuron_dynamo_backend.fx.fx_transform import convert_fx_to_stablehlo

        torch.manual_seed(42)
        params = [
            torch.randn(64, 128, device="neuron", requires_grad=True),
            torch.randn(256, device="neuron", requires_grad=True),
        ]
        opt = torch.optim.AdamW(params, lr=0.001, fused=True)

        with patch(
            "torch_neuronx.neuron_dynamo_backend.fx.fx_transform.convert_fx_to_stablehlo",
            wraps=convert_fx_to_stablehlo,
        ) as mock_compiler:
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()
            opt.zero_grad()
            count_after_step1 = mock_compiler.call_count
            assert count_after_step1 > 0, "No compilation on first step"

            for _ in range(4):
                for p in params:
                    p.grad = torch.randn_like(p)
                opt.step()
                opt.zero_grad()

            assert (
                mock_compiler.call_count == count_after_step1
            ), f"Recompilation detected: {mock_compiler.call_count} vs {count_after_step1}"

    def test_no_recompile_with_lr_scheduler(self):
        """LR scheduler changes should not trigger recompilation."""
        from unittest.mock import patch

        from torch_neuronx.neuron_dynamo_backend.fx.fx_transform import convert_fx_to_stablehlo
        from torch_neuronx.python_ops.compilation import hlo_cache as _hlo_cache_mod

        _orig_enabled = _hlo_cache_mod._enabled
        _hlo_cache_mod._enabled = False

        torch.manual_seed(42)
        params = [
            torch.randn(64, 128, device="neuron", requires_grad=True),
            torch.randn(256, device="neuron", requires_grad=True),
        ]
        opt = torch.optim.AdamW(params, lr=0.001, fused=True)
        scheduler = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=5)

        with patch(
            "torch_neuronx.neuron_dynamo_backend.fx.fx_transform.convert_fx_to_stablehlo",
            wraps=convert_fx_to_stablehlo,
        ) as mock_compiler:
            # Step 1: compiles
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()
            scheduler.step()
            opt.zero_grad()
            count_after_step1 = mock_compiler.call_count
            assert count_after_step1 > 0, "No compilation on first step"

            # Steps 2-5: LR changes each step, should not recompile
            for _ in range(4):
                for p in params:
                    p.grad = torch.randn_like(p)
                opt.step()
                scheduler.step()
                opt.zero_grad()

            assert (
                mock_compiler.call_count == count_after_step1
            ), f"Recompilation on LR change: {mock_compiler.call_count} vs {count_after_step1}"

        _hlo_cache_mod._enabled = _orig_enabled

    def test_no_recompile_amsgrad(self):
        """AMSGrad variant should also not recompile across steps."""
        from unittest.mock import patch

        from torch_neuronx.neuron_dynamo_backend.fx.fx_transform import convert_fx_to_stablehlo

        torch.manual_seed(42)
        params = [torch.randn(128, device="neuron", requires_grad=True)]
        opt = torch.optim.AdamW(params, lr=0.01, amsgrad=True, fused=True)

        with patch(
            "torch_neuronx.neuron_dynamo_backend.fx.fx_transform.convert_fx_to_stablehlo",
            wraps=convert_fx_to_stablehlo,
        ) as mock_compiler:
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()
            opt.zero_grad()
            count_after_step1 = mock_compiler.call_count

            for _ in range(4):
                for p in params:
                    p.grad = torch.randn_like(p)
                opt.step()
                opt.zero_grad()

            assert mock_compiler.call_count == count_after_step1

    def test_gpt_shapes(self):
        """Correctness with GPT-OSS parameter shapes."""
        torch.manual_seed(42)
        shapes = [
            (2374, 4096),
            (8,),
            (64, 4096),
            (16, 4096),
            (256, 1024),
            (192, 4096),
            (256, 3072),
            (256,),
        ]

        params_cpu = [torch.randn(s, requires_grad=True) for s in shapes]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_(True) for p in params_cpu]

        opt_cpu = torch.optim.AdamW(params_cpu, lr=0.001, amsgrad=True, fused=False)
        opt_neuron = torch.optim.AdamW(params_neuron, lr=0.001, amsgrad=True, fused=True)

        for _ in range(3):
            sum(p.sum() for p in params_cpu).backward()
            opt_cpu.step()
            opt_cpu.zero_grad()

            sum(p.sum() for p in params_neuron).backward()
            with track_neuron_ops():
                opt_neuron.step()
                assert_op_runs_on_neuron("_fused_adamw_")
            opt_neuron.zero_grad()

        for i, (pc, pn) in enumerate(zip(params_cpu, params_neuron, strict=False)):
            torch.testing.assert_close(
                pn.detach().cpu(),
                pc.detach(),
                rtol=1e-4,
                atol=1e-5,
                msg=f"param[{i}] shape={shapes[i]} mismatch",
            )

    def test_many_steps_accumulation(self):
        """10 optimizer steps to verify state accumulation."""
        torch.manual_seed(42)
        p_cpu = torch.randn(128, requires_grad=True)
        p_neuron = p_cpu.detach().clone().to("neuron").requires_grad_(True)

        opt_cpu = torch.optim.AdamW([p_cpu], lr=0.001, fused=False)
        opt_neuron = torch.optim.AdamW([p_neuron], lr=0.001, fused=True)

        for _ in range(10):
            p_cpu.pow(2).sum().backward()
            opt_cpu.step()
            opt_cpu.zero_grad()

            p_neuron.pow(2).sum().backward()
            opt_neuron.step()
            opt_neuron.zero_grad()

        torch.testing.assert_close(
            p_neuron.detach().cpu(),
            p_cpu.detach(),
            rtol=1e-4,
            atol=1e-5,
        )

    @staticmethod
    def _fp32_ulp(x):
        import math

        return 2.0 ** (math.frexp(abs(x))[1] - 24)

    @pytest.mark.parametrize("betas", [(0.9, 0.95), (0.9, 0.999), (0.0, 0.0)])
    def test_bias_correction_tables_correctly_rounded(self, betas):
        """Every table row is the double-precision bias correction rounded once to fp32."""
        import math

        from torch_neuronx.python_ops.torch_mlir.ops import optimizer as optimizer_ops

        beta1, beta2 = betas
        inv_bc1, inv_bc2_sqrt, complete = optimizer_ops._bias_correction_tables(beta1, beta2)
        assert complete, "table should end where both corrections round to 1.0"
        rows = torch.tensor([inv_bc1, inv_bc2_sqrt], dtype=torch.float32)
        assert rows[:, -1].tolist() == [1.0, 1.0]
        for t in range(1, len(inv_bc1) + 1):
            exact1 = 1.0 / (1.0 - beta1**t)
            exact2 = 1.0 / math.sqrt(1.0 - beta2**t)
            for got, exact in ((rows[0, t - 1].item(), exact1), (rows[1, t - 1].item(), exact2)):
                assert abs(got - exact) <= 0.5 * self._fp32_ulp(exact) * (1 + 1e-6), (t, got, exact)

    @pytest.mark.parametrize("betas", [(0.9, 0.95), (0.9, 0.999)])
    def test_fused_adamw_bias_correction_on_device(self, betas, monkeypatch):
        """The fused op hands the NKI kernel correctly rounded bias corrections at every step.

        A stand-in kernel writes the step size and the inverse sqrt bias correction it receives
        into the parameter and exp_avg outputs, so the values come from the same compiled graph
        as a real step. Expected: step_size = lr / (1 - beta1**t) within 1.5 ulp (a 0.5 ulp table
        row times the runtime fp32 lr, one more rounding), inv_bc2_sqrt within 0.5 ulp.
        """
        import math

        from torch_neuronx.python_ops.nki_kernels import adamw as adamw_ops
        from torch_neuronx.python_ops.torch_mlir.ops import optimizer as optimizer_ops

        if not optimizer_ops._has_nki_adam_kernels:
            pytest.skip("Requires the NKI fused AdamW implementation")

        def capture_kernel(param, grad, exp_avg, exp_avg_sq, max_exp_avg_sq, ss, ibc, wd, *args):
            return (
                torch.zeros_like(param) + ss.reshape(-1)[0],
                torch.zeros_like(exp_avg) + ibc.reshape(-1)[0],
                exp_avg_sq.clone(),
            )

        monkeypatch.setattr(adamw_ops, "adamw_nki", capture_kernel)
        lr = 8e-4
        beta1, beta2 = betas
        # A shape no other test uses, so the lowering is not a cache hit on the real kernel.
        param = torch.zeros(128, 7, device="neuron", requires_grad=True)
        opt = torch.optim.AdamW([param], lr=lr, betas=betas, weight_decay=0.1, fused=True)
        lr32 = torch.tensor(lr, dtype=torch.float32).item()  # the device sees lr in fp32
        worst = [0.0, 0.0]
        for t in range(1, 41):
            param.grad = torch.ones_like(param)
            opt.step()
            step_size = param.detach().cpu().reshape(-1)[0].item()
            inv_bc2_sqrt = opt.state[param]["exp_avg"].cpu().reshape(-1)[0].item()
            exact_ss = lr32 / (1.0 - beta1**t)
            exact_ibc = 1.0 / math.sqrt(1.0 - beta2**t)
            worst[0] = max(worst[0], abs(step_size - exact_ss) / self._fp32_ulp(exact_ss))
            worst[1] = max(worst[1], abs(inv_bc2_sqrt - exact_ibc) / self._fp32_ulp(exact_ibc))
        assert worst[0] <= 1.5, f"step_size off by {worst[0]:.2f} ulp"
        assert worst[1] <= 0.5, f"inv_bc2_sqrt off by {worst[1]:.2f} ulp"


class TestFusedAdam:
    """Tests for fused Adam (L2 regularization, not decoupled weight decay)."""

    def _compare_optimizer_states(self, cpu_opt, neuron_opt):
        """Compare optimizer internal states between CPU and Neuron."""
        cpu_params = list(cpu_opt.param_groups[0]["params"])
        neuron_params = list(neuron_opt.param_groups[0]["params"])

        for cpu_param, neuron_param in zip(cpu_params, neuron_params, strict=False):
            cpu_state = cpu_opt.state.get(cpu_param, {})
            neuron_state = neuron_opt.state.get(neuron_param, {})

            assert set(cpu_state.keys()) == set(neuron_state.keys()), (
                f"State keys mismatch: CPU={set(cpu_state.keys())}, "
                f"Neuron={set(neuron_state.keys())}"
            )

            for key in cpu_state:
                if key == "step":
                    cpu_step = (
                        cpu_state[key].item() if hasattr(cpu_state[key], "item") else cpu_state[key]
                    )
                    neuron_step = (
                        neuron_state[key].cpu().item()
                        if hasattr(neuron_state[key], "item")
                        else neuron_state[key]
                    )
                    assert cpu_step == neuron_step, "Step count mismatch"
                else:
                    torch.testing.assert_close(
                        neuron_state[key].cpu(),
                        cpu_state[key],
                        rtol=1e-5 if cpu_state[key].dtype == torch.float32 else 1e-3,
                        atol=1e-6 if cpu_state[key].dtype == torch.float32 else 1e-3,
                        msg=f"State '{key}' mismatch",
                    )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_fused_adam_basic(self, dtype):
        """Test Adam fused accuracy against CPU."""
        torch.manual_seed(42)

        param_cpu = torch.randn(10, dtype=dtype, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.Adam([param_cpu], lr=0.001, fused=False)
        optimizer_neuron = torch.optim.Adam([param_neuron], lr=0.001, fused=True)

        for _ in range(3):
            param_cpu.sum().backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            param_neuron.sum().backward()
            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adam_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adam_with_weight_decay(self):
        """Test Adam with L2 weight decay."""
        torch.manual_seed(42)

        param_cpu = torch.randn(20, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.Adam([param_cpu], lr=0.01, weight_decay=0.1, fused=False)
        optimizer_neuron = torch.optim.Adam([param_neuron], lr=0.01, weight_decay=0.1, fused=True)

        for _ in range(3):
            param_cpu.pow(2).sum().backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            param_neuron.pow(2).sum().backward()
            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adam_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adam_multiple_params(self):
        """Test Adam with multiple parameters."""
        torch.manual_seed(42)

        params_cpu = [
            torch.randn(10, requires_grad=True),
            torch.randn(5, 8, requires_grad=True),
            torch.randn(100, requires_grad=True),
        ]
        params_neuron = [p.detach().clone().to("neuron").requires_grad_(True) for p in params_cpu]

        optimizer_cpu = torch.optim.Adam(params_cpu, lr=0.01, weight_decay=0.01, fused=False)
        optimizer_neuron = torch.optim.Adam(params_neuron, lr=0.01, weight_decay=0.01, fused=True)

        for _ in range(2):
            sum(p.sum() for p in params_cpu).backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            sum(p.sum() for p in params_neuron).backward()
            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adam_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adam_amsgrad(self):
        """Test Adam with AMSGrad."""
        torch.manual_seed(42)

        param_cpu = torch.randn(20, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.Adam([param_cpu], lr=0.01, amsgrad=True, fused=False)
        optimizer_neuron = torch.optim.Adam([param_neuron], lr=0.01, amsgrad=True, fused=True)

        for _ in range(3):
            param_cpu.pow(2).sum().backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            param_neuron.pow(2).sum().backward()
            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adam_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adam_maximize(self):
        """Test Adam with maximize=True."""
        torch.manual_seed(42)

        param_cpu = torch.randn(15, requires_grad=True)
        param_neuron = param_cpu.detach().clone().to("neuron").requires_grad_(True)

        optimizer_cpu = torch.optim.Adam([param_cpu], lr=0.01, maximize=True, fused=False)
        optimizer_neuron = torch.optim.Adam([param_neuron], lr=0.01, maximize=True, fused=True)

        for _ in range(2):
            param_cpu.sum().backward()
            optimizer_cpu.step()
            optimizer_cpu.zero_grad()

            param_neuron.sum().backward()
            with track_neuron_ops():
                optimizer_neuron.step()
                assert_op_runs_on_neuron("_fused_adam_")
            optimizer_neuron.zero_grad()

        self._compare_optimizer_states(optimizer_cpu, optimizer_neuron)

    def test_fused_adam_no_recompile(self):
        """Adam NKI kernels should not recompile across steps."""
        from unittest.mock import patch

        from torch_neuronx.neuron_dynamo_backend.fx.fx_transform import convert_fx_to_stablehlo

        torch.manual_seed(42)
        params = [torch.randn(64, 128, device="neuron", requires_grad=True)]
        opt = torch.optim.Adam(params, lr=0.001, weight_decay=0.01, fused=True)

        with patch(
            "torch_neuronx.neuron_dynamo_backend.fx.fx_transform.convert_fx_to_stablehlo",
            wraps=convert_fx_to_stablehlo,
        ) as mock_compiler:
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()
            opt.zero_grad()
            count_after_step1 = mock_compiler.call_count

            for _ in range(4):
                for p in params:
                    p.grad = torch.randn_like(p)
                opt.step()
                opt.zero_grad()

            assert (
                mock_compiler.call_count == count_after_step1
            ), f"Recompilation detected: {mock_compiler.call_count} vs {count_after_step1}"


# The dynamic NKI kernel serves _fused_adamw_ by default; these tests run with the defaults.
_DYN_ON = os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", "1") != "0"


def _entry(op_name):
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
        get_dynamic_nki_entry,
    )

    e = get_dynamic_nki_entry(op_name)
    assert e is not None, f"{op_name} not registered (is the flag exported?)"
    return e


@contextlib.contextmanager
def _assert_dynamic_ran(op_name, min_execs=1):
    """Assert the dynamic kernel ran (exec_count advanced). Guards the
    silent-fallback trap: a correct result can come from the default lowering."""
    e = _entry(op_name)
    before = e._exec_count
    yield e
    got = e._exec_count - before
    assert got >= min_execs, (
        f"{op_name}: dynamic kernel did NOT run (exec_count +{got}, expected "
        f">= {min_execs}) — the op fell back to the default lowering"
    )


@contextlib.contextmanager
def _assert_dynamic_skipped(op_name):
    """Assert the dynamic kernel did NOT run (op declined -> default lowering)."""
    e = _entry(op_name)
    before = e._exec_count
    yield e
    assert e._exec_count == before, f"{op_name}: dynamic kernel ran but should have declined"


# ===============================================================================
# Dynamic _fused_adamw_: one NEFF for each dtype, size tier and slot count
# ===============================================================================

_ADAMW_HP = {"lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "weight_decay": 1e-2, "eps": 1e-8}
_F32_TILE = 128 * 2048  # fp32 elements in one [128, 2048] tile of the size tiers


def test_fused_adamw_traced_size_fits_every_numel():
    """The traced size is never above the element count, and it keeps the tier (CPU only)."""
    from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.fused_adamw_kernel import (
        _halves,
        _tier,
        _traced_tier,
        padding_numel,
        trace_numel,
    )

    numels = {2 * k * _F32_TILE + d for k in range(1, 20) for d in range(-3, 4)}
    numels |= {2 * h + d for h in (1, 2, 128, 4096, _F32_TILE) for d in (-1, 0, 1)}
    for n in sorted(x for x in numels if x >= 2):
        traced = trace_numel(n, "float32", 2)
        assert traced <= n, (n, traced)
        assert _traced_tier(traced, 2) == _tier(max(_halves(n, 2)), "float32"), n
        pad = padding_numel(traced, "float32", 2)
        assert trace_numel(pad, "float32", 2) == traced, (n, traced, pad)


def _adamw_step(lists):
    """Run _fused_adamw_ in place on (params, grads, exp_avgs, exp_avg_sqs, steps)."""
    params, grads, exp_avgs, exp_avg_sqs, steps = lists
    torch._fused_adamw_(
        params, grads, exp_avgs, exp_avg_sqs, [], steps, amsgrad=False, maximize=False, **_ADAMW_HP
    )


# _fused_adamw_ is on the allow list, so these tests also run with it on.
@pytest.mark.skipif(
    not _DYN_ON,
    reason="dynamic NKI is off: unset TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS to run",
)
@pytest.mark.skipif(torch_neuronx.device_count() == 0, reason="No Neuron devices available")
@pytest.mark.filterwarnings("error:.*TryDynNkiDispatch")
class TestDynamicNkiFusedAdamw:
    """_fused_adamw_ runs the dynamic kernel and matches a float64 step."""

    @pytest.fixture(autouse=True)
    def _beta_on(self, monkeypatch):
        # _fused_adamw_ is in the beta list. Turn the beta kernels on for these tests.
        monkeypatch.setenv("TORCH_NEURONX_DYNAMIC_NKI_BETA_LIST", "1")

    @pytest.mark.parametrize("numel", [1, 3, 1001, 3145735])
    def test_fused_adamw_bf16_exp_avg_cancellation(self, numel):
        """beta1 * exp_avg and (1 - beta1) * grad cancel to 2% to 5% of each term.

        A bf16 rounding of either term alone is then up to 10% of the new exp_avg, so each
        element must be within 2**-7 of the float64 value. The sizes cover the one-element,
        small and loop tiers. The steps are large integers.
        """
        torch.manual_seed(0)
        b1 = _ADAMW_HP["beta1"]
        steps = (350.0, 1000.0, 5000.0, 100000.0)
        grads = [torch.randn(numel, dtype=torch.bfloat16) for _ in steps]
        exp_avgs = []
        for g in grads:
            d = (torch.rand(numel) * 0.03 + 0.02) * torch.randn(numel).sign()
            exp_avgs.append((-(1 - b1) / b1 * g.float() * (1 + d)).bfloat16())
        lists = [
            [torch.randn(numel, dtype=torch.bfloat16) for _ in steps],
            grads,
            exp_avgs,
            [torch.rand(numel, dtype=torch.bfloat16) for _ in steps],
            [torch.tensor(s) for s in steps],
        ]
        dev = [[t.to("neuron") for t in ts] for ts in lists]
        with _assert_dynamic_ran("_fused_adamw_"):
            _adamw_step(dev)
        ref = [[t.double() for t in ts] for ts in lists]
        _adamw_step(ref)
        for k, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq")):
            for i, s in enumerate(steps):
                got, want = dev[k][i].cpu().double(), ref[k][i]
                err = (got - want).abs()
                if k == 2:
                    worst = (err / want.abs()).max().item()
                    assert worst <= 2**-7, f"{name} step {s}: max elementwise rel err {worst:.3g}"
                else:
                    worst = err.max().item() / want.abs().max().item()
                    assert worst <= 1e-2, f"{name} step {s}: max rel err {worst:.3g}"

    # 1001: two small tiles. 3145735: a static tier of six tiles. 5505025: all loop-tier loops.
    # 18087937 and 34078724: tile offsets past 2**24 that fp32 cannot hold exactly.
    # 2 * k * tile + 1: the smaller half is one element below the static tier of k + 1 tiles.
    @pytest.mark.parametrize(
        "numel",
        [1, 1001, 3145735, 5505025, 18087937, 34078724]
        + [2 * k * _F32_TILE + d for k in range(2, 8) for d in (0, 1, 2)],
    )
    def test_fused_adamw_fp32_matches_default_lowering(self, numel, monkeypatch):
        """fp32 results match the default lowering: bit for bit on trn2, near it on trn3.

        The kernel uses the op order of the default lowering. A small rounding difference in
        each step can move a long training run away from the default lowering. On trn3 the
        ScalarE sqrt and reciprocal change only the param, by at most 2 ulp plus 0.1% of the
        update. The values have training sizes, and the steps include the first steps, where the
        bias corrections are largest.
        """
        from torch_neuronx.utils import get_platform_target

        exact = get_platform_target() in ("trn1", "trn2")
        torch.manual_seed(0)
        steps = (1.0, 2.0, 10.0, 100.0)
        lists = [
            [torch.randn(numel) * 0.02 for _ in steps],
            [torch.randn(numel) * 1e-3 for _ in steps],
            [torch.randn(numel) * 1e-4 for _ in steps],
            [torch.rand(numel) * 1e-6 for _ in steps],
            [torch.tensor(s) for s in steps],
        ]
        params = [t.clone() for t in lists[0]]
        dyn = [[t.to("neuron") for t in ts] for ts in lists]
        with _assert_dynamic_ran("_fused_adamw_"):
            _adamw_step(dyn)
        default = [[t.to("neuron") for t in ts] for ts in lists]
        monkeypatch.setattr(_entry("_fused_adamw_"), "can_handle", lambda *a, **k: False)
        with _assert_dynamic_skipped("_fused_adamw_"):
            _adamw_step(default)
        for k, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq"))[0 if exact else 1 :]:
            for i, s in enumerate(steps):
                got, want = dyn[k][i].cpu(), default[k][i].cpu()
                diff = (got != want).float().mean().item()
                assert diff == 0, f"{name} step {s}: {diff:.1%} of the values differ from default"
        for i, s in enumerate(steps):
            got, want = dyn[0][i].cpu().double(), default[0][i].cpu()
            ulp = (torch.nextafter(want.abs(), torch.tensor(float("inf"))) - want.abs()).double()
            bound = 2 * ulp + 1e-3 * (want.double() - params[i].double()).abs()
            bad = ((got - want.double()).abs() > bound).sum().item()
            assert bad == 0, f"param step {s}: {bad} values exceed 2 ulp + 0.1% of the update"

    @staticmethod
    def _check_against_float64(dev, ref, rtol):
        """Each of param, exp_avg, exp_avg_sq is within rtol of the float64 step, per tensor."""
        for k, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq")):
            for i in range(len(ref[k])):
                got, want = dev[k][i].cpu().double(), ref[k][i]
                worst = (got - want).abs().max().item() / max(want.abs().max().item(), 1e-30)
                assert worst <= rtol, f"{name}[{i}]: max rel err {worst:.3g}"

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
    @pytest.mark.parametrize("numel", [1001, 3145735])
    def test_fused_adamw_tiny_grads(self, dtype, numel):
        """|grad| ~ 1e-3: (1 - beta2) * grad^2 is below the smallest fp16 value.

        The sqrt must use the new exp_avg_sq before it is rounded to the storage dtype; a
        rounded zero makes the update lr * m / eps (param 1.0 goes to about -99).
        """
        torch.manual_seed(0)
        lists = [
            [torch.ones(numel, dtype=dtype)],
            [(torch.randn(numel) * 1e-3).to(dtype)],
            [torch.zeros(numel, dtype=dtype)],
            [torch.zeros(numel, dtype=dtype)],
            [torch.tensor(1.0)],
        ]
        dev = [[t.to("neuron") for t in ts] for ts in lists]
        with _assert_dynamic_ran("_fused_adamw_"):
            _adamw_step(dev)
        ref = [[t.double() for t in ts] for ts in lists]
        _adamw_step(ref)
        got = dev[0][0].cpu().double()
        assert (got - ref[0][0]).abs().max().item() <= 2e-3, "param moved far from the float64 step"

    @pytest.mark.parametrize("numel", [1001, 3145735])
    def test_fused_adamw_fp16_subnormal_exp_avg(self, numel):
        """|grad| ~ 1e-6 in fp16: the new exp_avg (1 - beta1) * grad is subnormal.

        The update must use the new exp_avg before it is rounded to fp16. The rounded value
        is off by up to half of itself, and so is the update.
        """
        torch.manual_seed(0)
        lists = [
            [torch.zeros(numel, dtype=torch.float16)],
            [(torch.randn(numel) * 1e-6).to(torch.float16)],
            [torch.zeros(numel, dtype=torch.float16)],
            [torch.zeros(numel, dtype=torch.float16)],
            [torch.tensor(1.0)],
        ]
        dev = [[t.to("neuron") for t in ts] for ts in lists]
        with _assert_dynamic_ran("_fused_adamw_"):
            _adamw_step(dev)
        ref = [[t.double() for t in ts] for ts in lists]
        _adamw_step(ref)
        got, want = dev[0][0].cpu().double(), ref[0][0]
        err = ((got - want).abs() / want.abs().clamp_min(1e-30)).max().item()
        assert err <= 2e-3, f"param update off by {err:.1%} of itself"

    @pytest.mark.parametrize("count", [3, 11])
    @pytest.mark.parametrize("numel", [4096, 1048578])
    def test_fused_adamw_padding_slots(self, count, numel):
        """count parameters of one size: 3 runs with one padding slot, 11 runs 8 + 3 with one."""
        torch.manual_seed(0)

        def mk():
            return [torch.randn(numel) for _ in range(count)]

        lists = [
            mk(),
            mk(),
            mk(),
            [torch.rand(numel) for _ in range(count)],
            [torch.tensor(float(i + 1)) for i in range(count)],
        ]
        dev = [[t.to("neuron") for t in ts] for ts in lists]
        with _assert_dynamic_ran("_fused_adamw_"):
            _adamw_step(dev)
        ref = [[t.double() for t in ts] for ts in lists]
        _adamw_step(ref)
        self._check_against_float64(dev, ref, 1e-5)

    def test_fused_adamw_beta1_changes_every_step(self):
        """A momentum schedule gives a new bias table each step; the device cache stays bounded."""
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.adapters import fused_adamw

        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(1001, device="neuron"))]
        opt = torch.optim.AdamW(params, lr=1e-3, fused=True)
        ref_p = [torch.nn.Parameter(params[0].detach().cpu().double())]
        ref = torch.optim.AdamW(ref_p, lr=1e-3)
        for step in range(11):
            beta1 = 0.85 + 0.01 * step
            for o in (opt, ref):
                o.param_groups[0]["betas"] = (beta1, 0.999)
            g = torch.randn(1001)
            params[0].grad, ref_p[0].grad = g.to("neuron"), g.double()
            with _assert_dynamic_ran("_fused_adamw_"):
                opt.step()
            ref.step()
            assert len(fused_adamw._BIAS_CACHE) <= 4, "one 512 KiB device table per beta1 value"
        got = params[0].detach().cpu().double()
        assert (got - ref_p[0].detach()).abs().max().item() <= 1e-5

    @pytest.mark.filterwarnings("ignore:.*TryDynNkiDispatch")
    def test_fused_adamw_compile_error_updates_once(self, monkeypatch):
        """A compile error for a later size group leaves every parameter unchanged.

        The dispatcher then either falls back to the default lowering, which takes the one
        step, or (with TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1) raises the error.
        """
        from torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.registry import (
            get_dynamic_nki_entry,
        )

        entry = get_dynamic_nki_entry("_fused_adamw_")
        real, seen = entry.get_compiled, []

        def flaky(key):
            seen.append(key)
            if len({k[1] for k in seen}) > 1:  # the second size tier
                raise RuntimeError("injected compile error")
            return real(key)

        monkeypatch.setattr(entry, "get_compiled", flaky)
        torch.manual_seed(0)
        sizes = (4096, 1048578)
        lists = [[torch.randn(n) for n in sizes] for _ in range(3)]
        lists += [[torch.rand(n) for n in sizes], [torch.tensor(1.0) for _ in sizes]]
        dev = [[t.to("neuron") for t in ts] for ts in lists]
        before = entry._exec_count
        try:
            _adamw_step(dev)
            raised = False
        except RuntimeError as e:
            assert "injected compile error" in str(e)
            raised = True
        assert entry._exec_count == before, "a dynamic launch ran before the compile error"
        if raised:
            for k in range(4):
                for got, want in zip(dev[k], lists[k], strict=True):
                    assert torch.equal(got.cpu(), want), "a tensor changed before the error"
        else:
            ref = [[t.double() for t in ts] for ts in lists]
            _adamw_step(ref)
            self._check_against_float64(dev, ref, 1e-5)

    def test_fused_adamw_routes_to_dynamic_by_default(self, monkeypatch):
        """With the default allow list, AdamW(fused=True) runs the dynamic kernel."""
        monkeypatch.delenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", raising=False)
        params = [torch.nn.Parameter(torch.randn(n, device="neuron")) for n in (3, 1001, 4096)]
        opt = torch.optim.AdamW(params, lr=1e-3, fused=True)
        for p in params:
            p.grad = torch.randn_like(p)
        with _assert_dynamic_ran("_fused_adamw_", min_execs=len(params)):
            opt.step()
            torch_neuronx.synchronize()

    @pytest.mark.parametrize("kwargs", [{"amsgrad": True}, {"betas": (0.9, 0.9999)}])
    def test_fused_adamw_declines_to_default_lowering(self, monkeypatch, kwargs):
        """amsgrad and a beta2 past the bias-correction table run the default lowering."""
        monkeypatch.delenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST", raising=False)
        params = [torch.nn.Parameter(torch.randn(1001, device="neuron"))]
        opt = torch.optim.AdamW(params, lr=1e-3, fused=True, **kwargs)
        params[0].grad = torch.randn_like(params[0])
        with _assert_dynamic_skipped("_fused_adamw_"):
            opt.step()
            torch_neuronx.synchronize()
