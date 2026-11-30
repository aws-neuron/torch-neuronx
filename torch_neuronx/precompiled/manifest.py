"""The calls that the build of the pre-compiled packs compiles.

``MANIFEST`` maps an ATen op (with its overload, for example ``aten::add.Tensor``) to:

- ``impl`` (optional): the implementation that each call must select;
- ``env`` (optional): the environment to build with;
- ``calls``: the calls of each ``<target>_lnc<lnc>`` variant. A call maps each argument name of
  the op schema to its value: ``tensor(...)``, a list of them, ``dtype(...)``, or a Python
  scalar, bool, string or ``None``.

A ``dynamic_nki::<name>`` key names a dynamic NKI entry of the registry. Each of its calls is
``{"compile_key": [...]}``, the compile key of one NEFF of the entry.
"""

import json


def tensor(dtype, shape, strides=None):
    """A tensor argument. ``strides=None`` is contiguous."""
    spec = {"tensor": dtype, "shape": list(shape)}
    if strides is not None:
        spec["strides"] = list(strides)
    return spec


def dtype(name):
    """A ``torch.dtype`` argument, for example ``dtype("float32")``."""
    return {"dtype": name}


def _experts(rows, experts, projections):
    """The grouped_mm calls of one MoE layer with stock experts.

    Each projection ``(k, n)`` has a weight that is a transposed ``[experts, k, n]`` view. Its
    forward, input gradient and weight gradient calls have the strides of the real calls.
    """
    calls = []
    for k, n in projections:
        for a, a_strides, b, b_strides in (
            ([rows, k], None, [experts, k, n], [n * k, 1, k]),
            ([rows, n], None, [experts, n, k], None),
            ([n, rows], [1, n], [rows, k], None),
        ):
            calls.append(
                {
                    "self": tensor("bfloat16", a, a_strides),
                    "mat2": tensor("bfloat16", b, b_strides),
                    "offs": tensor("int32", [experts]),
                }
            )
    return calls


def _keys(*keys):
    return [{"compile_key": list(key)} for key in keys]


def _adamw(*tiers):
    """The dynamic fused AdamW NEFFs of float32 parameters, by (traced size tier, slot count)."""
    return _keys(*((dtype("float32"), tier, slots) for tier, slots in tiers))


_BF16 = dtype("bfloat16")
# The dynamic NKI settings of the calls, so a change of their defaults does not change the packs.
_DYNAMIC_NKI_ENV = {
    "TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS": "1",
    "TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST": "1",
    "TORCH_NEURONX_DYNAMIC_NKI_BETA_LIST": "1",
}
# The recipes run with the same per-rank shapes on trn2 and trn3 at LNC 2.
_VARIANTS = ("trn2_lnc2", "trn3_lnc2")


def _calls(calls):
    """The calls of each variant. A call that two recipes share is listed once."""
    unique = list({json.dumps(call, sort_keys=True): call for call in calls}.values())
    return {variant: unique for variant in _VARIANTS}


# The stock grouped_mm recipes of NeuronTorchTitan at TP4 x FSDP16, local batch 4 and sequence
# 4096: Qwen3-30B-A3B, GPT-OSS-20B and DeepSeek-V3-16B, in eager, fused-combine and SimpleFSDP
# form. The MoE combine ("gather" mode: tokens, top-k, dim) takes its slot count from the index
# values, so an ATen call with an empty index cannot give its compile key.
MANIFEST = {
    "aten::_grouped_mm": {
        "env": _DYNAMIC_NKI_ENV,
        "impl": "torch_neuronx.python_ops.grouped_mm.GroupedMMRaggedNKIImpl",
        "calls": _calls(
            [
                *_experts(131072, 128, [(2048, 192), (192, 2048)]),
                *_experts(65536, 32, [(2880, 1440), (720, 2880)]),
                *_experts(98304, 64, [(2048, 352), (352, 2048)]),
            ]
        ),
    },
    "dynamic_nki::scatter_add": {
        "env": _DYNAMIC_NKI_ENV,
        "calls": _calls(
            _keys(
                ("gather", 16384, 8, 2048, _BF16),
                ("gather", 16384, 4, 2880, _BF16),
                ("gather", 16384, 6, 2048, _BF16),
            )
        ),
    },
    "dynamic_nki::_fused_adamw_": {
        "env": _DYNAMIC_NKI_ENV,
        "calls": _calls(
            [
                *_adamw((2621442, 8), (1048576, 2), (131072, 8), (65536, 8), (8192, 8), (64, 1)),
                *_adamw((64, 8), (4, 8)),
                *_adamw((3670018, 8), (1048576, 8), (4096, 8), (2048, 8), (128, 1), (128, 8)),
                *_adamw((2, 8), (1, 8)),
                *_adamw((3145730, 2), (262144, 4), (65536, 4), (32768, 4), (32768, 8)),
                *_adamw((16384, 4), (16384, 8), (4096, 2), (16, 4), (16, 8)),
            ]
        ),
    },
}
