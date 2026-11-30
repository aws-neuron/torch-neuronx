"""Unit tests for neuron_op_info sample construction — index dtype correctness."""

from __future__ import annotations

import pytest
import torch

from . import neuron_op_info
from .neuron_op_info import (
    _DTYPE_MAP,
    NeuronOpInfo,
    _build_value,
    _is_plain_default,
    _to_fake,
)
from .neuron_shape_registry import NeuronShapeRegistry


class TestIndexDtypeCorrectness:
    """Integer-typed tensor specs must produce integer tensors, never float.

    The shape registry generator emits standard dtype strings ("int64", "int32")
    for index tensors. The sample builder must map these correctly so ops like
    embedding, gather, scatter, and index_select receive integer indices.
    """

    @pytest.mark.parametrize(
        "dtype_str,expected",
        [
            ("int64", torch.long),
            ("int32", torch.int32),
            ("int16", torch.int16),
            ("int8", torch.int8),
            ("uint8", torch.uint8),
            ("long", torch.long),
            ("int", torch.int32),
        ],
    )
    def test_integer_dtype_spec_produces_integer_tensor(self, dtype_str, expected):
        raw = {"shape": [4, 2048], "dtype": dtype_str}
        t = _build_value("Tensor", raw, "cpu", torch.float32)
        assert (
            t.dtype == expected
        ), f"dtype spec {dtype_str!r} produced {t.dtype}, expected {expected}"

    @pytest.mark.parametrize(
        "dtype_str,expected",
        [
            ("int64", torch.long),
            ("int32", torch.int32),
        ],
    )
    def test_index_tensor_with_bounds(self, dtype_str, expected):
        raw = {"shape": [1, 2048], "dtype": dtype_str, "low": 0, "high": 32000}
        t = _build_value("Tensor", raw, "cpu", torch.float32)
        assert t.dtype == expected
        assert t.min() >= 0
        assert t.max() < 32000

    def test_integer_dtype_not_overridden_by_default(self):
        """Even when default dtype is bfloat16, an int64 spec must stay int64."""
        raw = {"shape": [8, 512], "dtype": "int64"}
        t = _build_value("Tensor", raw, "cpu", torch.bfloat16)
        assert t.dtype == torch.long

    def test_bool_dtype_spec(self):
        raw = {"shape": [4, 4], "dtype": "bool"}
        t = _build_value("Tensor", raw, "cpu", torch.float32)
        assert t.dtype == torch.bool

    @pytest.mark.parametrize("dtype_str", ["float32", "float"])
    def test_float_dtype_spec_uses_default(self, dtype_str):
        """Float specs use the caller's default dtype (sentinel behavior)."""
        raw = {"shape": [4, 4], "dtype": dtype_str}
        t = _build_value("Tensor", raw, "cpu", torch.bfloat16)
        assert t.dtype == torch.bfloat16

    def test_bare_shape_list_uses_default_dtype(self):
        """Shape without dtype metadata uses whatever default is passed in."""
        raw = [4, 4]
        t = _build_value("Tensor", raw, "cpu", torch.float32)
        assert t.dtype == torch.float32

    def test_dtype_map_covers_generator_output(self):
        """All dtype strings the generator can emit must be in _DTYPE_MAP."""
        generator_dtypes = [
            "float32",
            "float64",
            "float16",
            "bfloat16",
            "int64",
            "int32",
            "int16",
            "int8",
            "uint8",
            "bool",
        ]
        for dtype_str in generator_dtypes:
            assert dtype_str in _DTYPE_MAP, f"{dtype_str!r} missing from _DTYPE_MAP"


class TestDistinctIndices:
    @pytest.mark.parametrize(
        "shape,dims",
        [([64, 1024], [0]), ([1024, 64], [1]), ([1024, 64], [-1]), ([4, 8, 16], [0, 2])],
    )
    def test_distinct_dims_are_unique_per_slab(self, shape, dims):
        raw = {
            "shape": shape,
            "dtype": "long",
            "low": 0,
            "high": 256,
            "distinct": True,
            "distinct_dims": dims,
        }
        t = _build_value("Tensor", raw, "cpu", torch.float32)
        assert t.shape == tuple(shape) and t.dtype == torch.long
        assert t.min() >= 0 and t.max() < 256
        slab = t.movedim(dims, list(range(len(dims)))).flatten(0, len(dims) - 1)
        assert (slab.sort(dim=0).values.diff(dim=0) != 0).all()


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_log_softmax_spec_builds_log_softmax_output(dim):
    raw = {"shape": [16, 64], "log_softmax": dim}
    t = _build_value("Tensor", raw, "cpu", torch.float32)
    assert t.shape == (16, 64) and (t <= 0).all()
    torch.testing.assert_close(t.exp().sum(dim), torch.ones(64 if dim == 0 else 16))


_CONV_BACKWARD_SHAPES = {
    "grad_output": (1, 8, 16),
    "input": (1, 4, 16),
    "weight": (8, 4, 3),
    "bias_sizes": [8],
    "stride": [1],
    "padding": [1],
    "dilation": [1],
    "transposed": False,
    "output_padding": [0],
    "groups": 1,
}

_BN_SHAPES = {
    "input": (2, 4, 8),
    "weight": (4,),
    "bias": (4,),
    "running_mean": (4,),
    "running_var": (4,),
    "momentum": 0.1,
    "eps": 1e-5,
    "out0": (2, 4, 8),
    "out1": (0,),
    "out2": (0,),
}


def _out_sample(op_name: str, arg_shapes: dict):
    info = NeuronOpInfo.from_schema(op_name)
    return info._with_out_kwargs(info.make_sample(arg_shapes, "cpu", torch.float32))


def _bn_out_shapes(sample) -> list:
    return [sample.kwargs[k].shape for k in ("out0", "out1", "out2")]


class TestOutSamples:
    """An out= sample must hold the out tensors that the functional op returns."""

    def test_default_alpha_is_dropped(self):
        sample = _out_sample("aten::add.Scalar_out", {"self": (4, 8), "other": 1.0, "alpha": 1.0})
        assert sample.args == (1.0,)
        assert sample.kwargs["out"].shape == (4, 8)

    def test_non_default_alpha_is_kept(self):
        sample = _out_sample("aten::add.Scalar_out", {"self": (4, 8), "other": 1.0, "alpha": 2.0})
        assert sample.args == (1.0, 2.0)

    def test_functional_with_positional_write_is_a_probe(self):
        shapes = {"self": (4, 8), "noise": (4, 8), "lower": 1.0, "upper": 1.0, "out": (0,)}
        sample = _out_sample("aten::rrelu_with_noise.out", shapes)
        assert sample.kwargs["out"].shape == (4, 8)

    def test_undefined_output_drops_the_sample(self):
        shapes = _CONV_BACKWARD_SHAPES
        op = "aten::convolution_backward.out"
        assert _out_sample(op, {**shapes, "output_mask": [False, True, True]}) is None
        sample = _out_sample(op, {**shapes, "output_mask": [True, True, True]})
        assert [sample.kwargs[k].shape for k in ("out0", "out1", "out2")] == [
            (1, 4, 16),
            (8, 4, 3),
            (8,),
        ]

    def test_undefined_output_entries_drop_before_the_cap(self, monkeypatch):
        functional, op = "aten::convolution_backward", "aten::convolution_backward.out"
        registry = NeuronShapeRegistry()
        # The masked-off entry is larger, so a cap of 1 keeps it if the drop comes later.
        registry.register(functional, dict(_CONV_BACKWARD_SHAPES, output_mask=[True, True, True]))
        big = dict(_CONV_BACKWARD_SHAPES, input=(4, 4, 16), grad_output=(4, 8, 16))
        registry.register(functional, dict(big, output_mask=[False, True, True]))
        registry.propagate_to_compatible_overloads({functional, op})
        assert len(registry.get(op)) == 1
        monkeypatch.setattr(neuron_op_info, "SHAPE_REGISTRY", registry)
        monkeypatch.setenv("NEURON_MAX_SHAPES_PER_OP", "1")
        entries = NeuronOpInfo.from_schema(op)._registry_entries()
        assert [e.arg_shapes["output_mask"] for e in entries] == [(True, True, True)]

    # In inference, batch norm returns an empty save_mean on CPU and a (C,)
    # save_mean on other devices. The meta device stands for the Neuron device.
    def test_batch_norm_stats_follow_the_device(self, monkeypatch):
        monkeypatch.setattr(neuron_op_info, "_probe_device", lambda: "meta")
        sample = _out_sample("aten::_native_batch_norm_legit_no_training.out", _BN_SHAPES)
        assert _bn_out_shapes(sample) == [(2, 4, 8), (4,), (4,)]

    def test_batch_norm_probe_falls_back_to_cpu(self, monkeypatch):
        def fail(value, device):
            raise RuntimeError(f"no {device} probe")

        monkeypatch.setattr(neuron_op_info, "_probe_device", lambda: "meta")
        monkeypatch.setattr(neuron_op_info, "_to_fake", fail)
        sample = _out_sample("aten::_native_batch_norm_legit_no_training.out", _BN_SHAPES)
        assert _bn_out_shapes(sample) == [(2, 4, 8), (0,), (0,)]

    def test_to_fake_converts_dict_values(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = _to_fake({"sorter": torch.zeros(3, dtype=torch.int64), "side": "left"}, "meta")
        assert fake["sorter"].device.type == "meta"
        assert fake["sorter"].shape == (3,)
        assert fake["sorter"].dtype == torch.int64
        assert fake["side"] == "left"

    @pytest.mark.parametrize(
        "val,default,expected",
        [(1.0, 1, True), (None, None, True), (True, 1, False), (0, None, False), ([0], [0], False)],
    )
    def test_is_plain_default(self, val, default, expected):
        assert _is_plain_default(val, default) is expected
