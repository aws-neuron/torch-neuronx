"""Tests for CPU fallback with complex inputs.

Unregistered ops can use CPU fallback for real and complex inputs.
Guard tests disable complex decomposition.
"""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

import torch_neuronx  # Registers neuron backend and ops

FLAG_ENV = "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS"
FLAG_ENABLED = os.environ.get(FLAG_ENV) == "1"


def _run_in_subprocess(snippet: str, flag_value: str) -> subprocess.CompletedProcess:
    """Run a Python snippet with TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS set.

    The flag is cached in C++ at module load, so we need a fresh process to
    exercise the "flag unset" path in an environment where the default build
    sets the flag to "1".
    """
    env = os.environ.copy()
    env[FLAG_ENV] = flag_value
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class TestComplexFallback:
    """Complex fallback behavior in the currently-running process.

    Runs against whatever value of TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS
    the C++ module was loaded with. DEV builds default to "1".
    """

    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    def test_registered_complex_input_raises_when_flag_set(self, monkeypatch):
        """Registered ops retain the guard when decomposition is disabled."""
        monkeypatch.setenv("TORCH_NEURONX_COMPLEX_DECOMPOSE", "0")
        assert torch._C._dispatch_has_kernel_for_dispatch_key("aten::asinh", "PrivateUse1")
        z = torch.randn(4, 4, dtype=torch.complex64).to("neuron")
        with pytest.raises(RuntimeError) as excinfo:
            torch.asinh(z)
        msg = str(excinfo.value)
        # The raise message is produced by RaiseComplexFallbackDisabled in
        # DispatchUtils.h — assert its key components.
        assert "CPU fallback disabled" in msg
        assert "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1" in msg
        assert "complex-dtype input" in msg
        assert "aten::asinh" in msg  # op name interpolated into message

    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    def test_complex_output_from_real_inputs_does_not_raise(self):
        """Complex outputs from real inputs remain valid when the flag is set."""
        real = torch.randn(4, 4, device="neuron")
        imag = torch.randn(4, 4, device="neuron")
        result = torch.complex(real, imag)
        assert result.dtype == torch.complex64
        assert result.shape == real.shape
        # Result is CPU-backed from the fallback; dtype + numerical correctness is
        # enough — matching against torch.complex(real.cpu(), imag.cpu()) confirms
        # the fallback executed successfully.
        expected = torch.complex(real.cpu(), imag.cpu())
        assert torch.allclose(result.cpu(), expected)

    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    def test_whitelisted_view_on_complex_does_not_raise(self):
        """Complex views remain valid when the flag is set."""
        real = torch.randn(4, 2, device="neuron")  # last dim = 2 for complex pairing
        result = torch.view_as_complex(real)
        assert result.dtype == torch.complex64

    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    def test_unimplemented_non_complex_op_still_falls_back(self):
        """Unregistered random factory ops remain valid when the flag is set."""
        x = torch.randn(4, 4, device="neuron")
        assert x.shape == (4, 4)
        assert x.device.type == "neuron"


class TestUnimplementedLinalgFallback:
    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    @pytest.mark.parametrize("dtype", ["float32", "complex64", "complex128"])
    @pytest.mark.parametrize(
        "op_name,fallback_op",
        [
            ("qr", "aten::linalg_qr.out"),
            ("eigh", "aten::_linalg_eigh.eigenvalues"),
        ],
    )
    def test_unimplemented_op_falls_back(self, op_name, fallback_op, dtype):
        """Unregistered linalg ops preserve results and report CPU fallback."""
        assert not torch._C._dispatch_has_kernel_for_dispatch_key(fallback_op, "PrivateUse1")
        x_cpu = torch.randn(4, 4, dtype=getattr(torch, dtype))
        x_cpu = x_cpu + x_cpu.mH
        op = getattr(torch.linalg, op_name)
        expected = op(x_cpu)
        x = x_cpu.to("neuron")
        torch_neuronx.clear_op_tracking()
        actual = op(x)
        torch_neuronx.synchronize()
        assert fallback_op in torch_neuronx.get_fallback_ops()
        for result, reference in zip(actual, expected, strict=True):
            assert result.device == x.device
            assert result.dtype == reference.dtype
            torch.testing.assert_close(result.cpu(), reference, rtol=1e-4, atol=1e-4)


class TestComplexFallbackFlagUnset:
    """Behavior when TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS is unset.

    The flag is cached at C++ module load so we use subprocesses to isolate.
    """

    def test_complex_input_silent_fallback_when_flag_unset(self):
        """With the flag unset, complex inputs silently fall back to CPU — no raise."""
        snippet = """
            import torch
            import torch_neuronx
            z = torch.randn(4, 4, dtype=torch.complex64).to("neuron")
            result = torch.asinh(z)
            assert result.dtype == torch.complex64, f"got {result.dtype}"
            # Correctness vs pure CPU reference.
            expected = torch.asinh(z.cpu())
            assert torch.allclose(result.cpu(), expected, atol=1e-5), "mismatch vs CPU"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    def test_complex_output_from_real_inputs_works_when_flag_unset(self):
        """Regression: complex-output ops must also work with flag unset."""
        snippet = """
            import torch
            import torch_neuronx
            real = torch.randn(4, 4, device="neuron")
            imag = torch.randn(4, 4, device="neuron")
            result = torch.complex(real, imag)
            assert result.dtype == torch.complex64
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout


class TestComplexCPUFallbackOps:
    """Verify non-allowlisted complex ops fall back to CPU correctly.

    Uses subprocesses with FALLBACK_ONLY=0 since the default (=1) raises
    for complex inputs.
    """

    @pytest.mark.parametrize(
        "op_snippet,expected_dtype",
        [
            ("x + y", "torch.complex64"),
            ("x - y", "torch.complex64"),
            ("torch.sqrt(x)", "torch.complex64"),
            ("torch.abs(x)", "torch.float32"),
        ],
        ids=["add", "sub", "sqrt", "abs"],
    )
    def test_complex_op_falls_back_correctly(self, op_snippet, expected_dtype):
        snippet = f"""
            import torch
            import torch_neuronx
            x_cpu = torch.randn(4, 4, dtype=torch.complex64)
            y_cpu = torch.randn(4, 4, dtype=torch.complex64)
            x = x_cpu.to("neuron")
            y = y_cpu.to("neuron")
            result = {op_snippet}
            assert result.dtype == {expected_dtype}, f"got {{result.dtype}}"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    @pytest.mark.parametrize(
        ("shape", "make_noncontig"),
        [
            ((8, 8), lambda t: t.transpose(0, 1)),
            ((8, 8), lambda t: t[::2, :]),
            ((2, 3, 4), lambda t: t.permute(2, 0, 1)),
        ],
        ids=["transpose", "slice", "permute"],
    )
    def test_complex_contiguous_runs_on_device_when_flag_set(self, shape, make_noncontig):
        """Complex contiguous() is an on-device copy_, so it does not need the fallback."""
        x_cpu = torch.randn(*shape, dtype=torch.complex64)
        result = make_noncontig(x_cpu.to("neuron")).contiguous()
        assert result.is_contiguous()
        torch.testing.assert_close(result.cpu(), make_noncontig(x_cpu).contiguous())

    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    def test_complex128_contiguous_still_raises_when_flag_set(self, monkeypatch):
        """The guard rejects complex128 contiguous copies without decomposition."""
        monkeypatch.setenv("TORCH_NEURONX_COMPLEX_DECOMPOSE", "0")
        x = torch.randn(8, 8, dtype=torch.complex128).to("neuron").transpose(0, 1)
        with pytest.raises(RuntimeError, match="aten::contiguous"):
            x.contiguous()

    @pytest.mark.skipif(
        not FLAG_ENABLED, reason="Requires TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"
    )
    def test_complex_channels_last_contiguous_still_raises_when_flag_set(self, monkeypatch):
        """The guard rejects channels_last contiguous copies without decomposition."""
        monkeypatch.setenv("TORCH_NEURONX_COMPLEX_DECOMPOSE", "0")
        x = torch.randn(2, 3, 4, 5, dtype=torch.complex64).to("neuron")
        with pytest.raises(RuntimeError, match="aten::contiguous"):
            x.contiguous(memory_format=torch.channels_last)

    def test_complex_contiguous_noop_when_already_contiguous(self):
        """Already-contiguous returns as-is — no fallback, no raise."""
        x_cpu = torch.randn(4, 4, dtype=torch.complex64)
        x_neuron = x_cpu.to("neuron")
        assert x_neuron.is_contiguous()
        result = x_neuron.contiguous()
        assert result.data_ptr() == x_neuron.data_ptr()
        torch.testing.assert_close(result.cpu(), x_cpu)

    def test_complex_transpose_then_mul_falls_back(self):
        """Transpose + mul: non-contiguous complex input falls back to CPU gracefully."""
        snippet = """
            import torch
            import torch_neuronx
            x = torch.randn(4, 8, dtype=torch.complex64, device="neuron")
            y = torch.randn(8, 4, dtype=torch.complex64, device="neuron")
            x_t = x.transpose(0, 1)
            result = x_t * y
            expected = x.cpu().transpose(0, 1) * y.cpu()
            assert torch.allclose(result.cpu(), expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    def test_complex_permute_then_div_falls_back(self):
        """Permute + div: non-contiguous complex input falls back to CPU gracefully."""
        snippet = """
            import torch
            import torch_neuronx
            x = torch.randn(2, 3, 4, dtype=torch.complex64, device="neuron")
            y = torch.randn(4, 2, 3, dtype=torch.complex64, device="neuron")
            x_p = x.permute(2, 0, 1)
            result = x_p / y
            expected = x.cpu().permute(2, 0, 1) / y.cpu()
            assert torch.allclose(result.cpu(), expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    def test_complex_noncontiguous_out_falls_back(self):
        """mul.out with non-contiguous out= tensor falls back to CPU gracefully."""
        snippet = """
            import torch
            import torch_neuronx
            x = torch.randn(4, 4, dtype=torch.complex64, device="neuron")
            y = torch.randn(4, 4, dtype=torch.complex64, device="neuron")
            out = torch.empty(8, 4, dtype=torch.complex64, device="neuron").transpose(0, 1)[:4, :]
            torch.mul(x, y, out=out)
            expected = x.cpu() * y.cpu()
            assert torch.allclose(out.cpu(), expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    @pytest.mark.xfail(
        reason="cpu_fallback can't make non-contiguous neuron tensor contiguous"
        " (view op can't cross devices), produces silent wrong results",
        strict=False,
    )
    def test_noncontiguous_inplace_complex_mul(self):
        """mul_ on non-contiguous self: cpu_fallback produces incorrect results."""
        snippet = """
            import torch
            import torch_neuronx
            x = torch.randn(4, 8, dtype=torch.complex64, device="neuron")
            y = torch.randn(8, 4, dtype=torch.complex64, device="neuron")
            x_t = x.transpose(0, 1)  # non-contiguous
            x_t.multiply_(y)
            expected = x.cpu().transpose(0, 1) * y.cpu()
            assert torch.allclose(x_t.cpu(), expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout


class TestConjNegNonContiguousCopy:
    """Non-contiguous complex copy with conj/neg bits requires CPU fallback.

    These tests exercise copy_ paths where the source or destination is
    non-contiguous AND has conj/neg metadata, and run with fallback enabled.
    """

    def test_copy_conj_non_contiguous_src_to_neuron(self):
        """Transposed + conj'd source into contiguous Neuron dst."""
        snippet = """
            import torch
            import torch_neuronx
            t = torch.randn(4, 4, dtype=torch.complex64)
            src_neuron = t.to("neuron").transpose(0, 1).conj()
            dst = torch.empty(4, 4, dtype=torch.complex64, device="neuron")
            dst.copy_(src_neuron)
            expected = t.transpose(0, 1).conj().resolve_conj()
            assert torch.allclose(dst.cpu(), expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    def test_copy_conj_into_non_contiguous_dst(self):
        """Conj'd source into transposed (non-contiguous) Neuron destination."""
        snippet = """
            import torch
            import torch_neuronx
            src = torch.randn(4, 4, dtype=torch.complex64)
            src_neuron = src.to("neuron").conj()
            dst = torch.empty(4, 4, dtype=torch.complex64, device="neuron").t()
            dst.copy_(src_neuron)
            expected = src.conj().resolve_conj()
            assert torch.allclose(dst.cpu(), expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    @pytest.mark.xfail(reason="Segfaults — non-contiguous complex conj copy not yet supported")
    def test_copy_conj_non_contiguous_src_to_cpu(self):
        """Non-contiguous conj'd Neuron src copied directly to CPU dst."""
        snippet = """
            import torch
            import torch_neuronx
            t = torch.randn(4, 4, dtype=torch.complex64)
            t_neuron = t.to("neuron").transpose(0, 1).conj()
            dst = torch.empty(4, 4, dtype=torch.complex64)
            dst.copy_(t_neuron)
            expected = t.transpose(0, 1).conj().resolve_conj()
            assert torch.allclose(dst, expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout

    @pytest.mark.xfail(reason="Segfaults — non-contiguous complex conj clone not yet supported")
    def test_clone_conj_non_contiguous(self):
        """clone() on a non-contiguous conj'd Neuron tensor."""
        snippet = """
            import torch
            import torch_neuronx
            t = torch.randn(4, 4, dtype=torch.complex64)
            t_neuron = t.to("neuron").transpose(0, 1).conj()
            result = t_neuron.clone().cpu()
            expected = t.transpose(0, 1).conj().resolve_conj()
            assert torch.allclose(result, expected, atol=1e-5), "mismatch"
            print("OK")
        """
        result = _run_in_subprocess(snippet, flag_value="0")
        assert (
            result.returncode == 0
        ), f"subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
        assert "OK" in result.stdout
