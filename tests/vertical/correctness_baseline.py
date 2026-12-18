"""Known correctness failures of the vertical op gate.

Each ``Group`` is one root cause. Fix the cause, then delete the group. Each entry is
a case key with ``*`` wildcards (see testing/vertical/correctness_gate.py). Start each
reason with a ``[category]`` or a ``[category: root cause]`` tag.

The gate (NEURON_COVERAGE_GATE=1) fails when:
  - a judged case fails and no entry matches it,
  - a case that an entry matches passes with an error of at most FIXED_MARGIN of its
    budget (remove or narrow the entry). A group with ``may_pass=True`` allows the pass.
    Use it only for a short-term cause, for example two CI lanes with different compilers.

A case that an entry matches and that passes above FIXED_MARGIN of its budget keeps
its entry. Thus a small compiler change near the budget does not fail the gate.

An entry that matches no judged case does not fail the gate. The gate tests fewer
shapes for each op than the nightly. Thus an entry can name a shape that the gate does
not test. The runner reports each such entry.

To make a candidate file from a device run, run
``python testing/vertical/run_vertical.py --mode coverage --write-baseline``. The run
writes correctness_baseline_candidate.py next to the CSVs.

The entries come from CI nightly coverage runs (runs 40029491770 and 40648733098) at up to 6 shapes
per op, which includes the gate's 1-shape cases. Make the baseline again after a
compiler or runtime update, and when the shape registry or the metric changes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    """One root cause and the case entries it covers."""

    reason: str
    cases: tuple[tuple[str, str, str, str], ...] = ()
    # The cases can pass or fail, for example when two CI lanes use different compilers.
    # A passing case then does not fail the gate. Use this only for a known, short-term cause.
    may_pass: bool = False


BASELINE_GROUPS: list[Group] = [
    Group(
        "[accuracy: device transcendental precision] The device kernel of the function is less accurate than the CPU kernel at the same dtype.",  # noqa: E501
        (
            ("aten::exp", "*", "float32", "float32[8192,37984]"),
            ("aten::exp.out", "*", "float32", "float32[1,448,30000], out=float32[1,448,30000]"),
            ("aten::log2", "*", "float32", "float32[256,4096]"),
            ("aten::log2.out", "*", "float32", "float32[256,4096], out=float32[256,4096]"),
            ("aten::sqrt.out", "*", "float32", "float32[256,4096], out=float32[256,4096]"),
            ("aten::acosh", "*", "float32", "float32[256,4096]"),
            ("aten::acosh.out", "*", "float32", "float32[256,4096], out=float32[256,4096]"),
            ("aten::asinh", "*", "float32", "float32[256,4096]"),
            ("aten::asinh.out", "*", "float32", "float32[256,4096], out=float32[256,4096]"),
            ("aten::celu", "*", "float32", "float32[256,4096], 1.0"),
            ("aten::exp", "*", "float32", "float32[8192,32064]"),
            ("aten::exp", "*", "float32", "float32[4096,50512]"),
            ("aten::exp", "*", "float32", "float32[4096,37984]"),
            ("aten::exp", "*", "float32", "float32[4096,25600]"),
            ("aten::exp", "*", "float32", "float32[2048,12288]"),
            ("aten::exp.out", "*", "float32", "float32[256,4096], out=float32[256,4096]"),
            ("aten::exp.out", "*", "float32", "float32[1,32,30000], out=float32[1,32,30000]"),
            ("aten::exp.out", "*", "float32", "float32[1,16,30000], out=float32[1,16,30000]"),
            ("aten::exp.out", "*", "float32", "float32[1,96,3000], out=float32[1,96,3000]"),
            ("aten::exp.out", "*", "float32", "float32[1,32,3000], out=float32[1,32,3000]"),
            (
                "aten::gelu_backward",
                "*",
                "float32",
                "float32[1,480,64,50], float32[1,480,64,50], approximate='none'",
            ),
            ("aten::softplus", "*", "float32", "float32[1,96,64], 1, 20"),
            ("aten::softplus", "*", "float32", "float32[1,96,32], 1, 20"),
            ("aten::softplus", "*", "float32", "float32[1,32,32], 1, 20"),
            ("aten::sqrt", "*", "float32", "float32[2048,12288]"),
            ("aten::sqrt", "*", "float32", "float32[4096,4096]"),
            ("aten::sqrt", "*", "float32", "float32[1024,12288]"),
            ("aten::sqrt", "*", "float32", "float32[2374,4096]"),
            ("aten::sqrt", "*", "float32", "float32[2048,4096]"),
        ),
    ),
    Group(
        "[accuracy: device tan precision] The device tan has a large error near the poles.",
        (
            ("aten::tan", "*", "float32", "float32[256,4096]"),
            ("aten::tan.out", "*", "float32", "float32[256,4096], out=float32[256,4096]"),
        ),
    ),
    Group(
        "[accuracy: compiler version tan precision] The compiled tan passes with neuronx-cc 2.0.427787 and fails with 2.0.428545, which reverts the sin/cos/tan range reduction fix. Delete this group when all CI lanes use one tan lowering.",  # noqa: E501
        (
            (
                "aten::_foreach_tan.default",
                "compile",
                "float32",
                "[float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096],float32[256,4096]]",
            ),
        ),
        may_pass=True,
    ),
    Group(
        "[accuracy: compile elementwise precision] The compile path is less accurate than the CPU kernel at the same dtype. The root cause is not known.",  # noqa: E501
        (
            ("aten::rad2deg", "compile", "float32", "float32[256,4096]"),
            ("aten::rad2deg.out", "compile", "float32", "float32[256,4096], out=float32[256,4096]"),
            ("aten::hypot", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            ("aten::hypot_", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            ("aten::logaddexp", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            ("aten::xlogy.Tensor", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            (
                "aten::xlogy.OutTensor",
                "compile",
                "float32",
                "float32[256,4096], float32[256,4096], out=float32[256,4096]",
            ),
            ("aten::special_xlog1py", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            (
                "aten::special_xlog1py.out",
                "compile",
                "float32",
                "float32[256,4096], float32[256,4096], out=float32[256,4096]",
            ),
            ("aten::lgamma", "compile", "float32", "float32[256,4096]"),
            ("aten::lgamma_", "compile", "float32", "float32[256,4096]"),
            ("aten::mvlgamma", "compile", "float32", "float32[256,4096], 1"),
            ("aten::digamma_.default", "compile", "float32", "float32[256,4096]"),
        ),
    ),
    Group(
        "[accuracy: compile special function precision] The compile path of the special function is less accurate than the CPU kernel at the same dtype.",  # noqa: E501
        (
            ("aten::i0", "compile", "float32", "float32[256,4096]"),
            ("aten::i0_", "compile", "float32", "float32[256,4096]"),
            ("aten::igamma", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            ("aten::igamma_", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            ("aten::igammac", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            ("aten::igammac_", "compile", "float32", "float32[256,4096], float32[256,4096]"),
            ("aten::special_erfcx", "compile", "float32", "float32[256,4096]"),
            ("aten::special_i0e", "compile", "float32", "float32[256,4096]"),
            ("aten::special_i1", "compile", "float32", "float32[256,4096]"),
            ("aten::special_ndtri", "compile", "float32", "float32[256,4096]"),
        ),
    ),
    Group(
        "[accuracy: device transcendental precision] The device kernel of erfinv is less accurate than the CPU kernel. A device with a more accurate kernel passes these cases.",  # noqa: E501
        (
            ("aten::erfinv", "*", "float32", "float32[256,4096]"),
            ("aten::erfinv.out", "*", "float32", "float32[256,4096], out=float32[256,4096]"),
            ("aten::erfinv_.default", "compile", "float32", "float32[256,4096]"),
        ),
        may_pass=True,
    ),
    Group(
        "[accuracy: division remainder] The compiled fmod gives a wrong remainder for some inputs. A device with a more accurate division passes this case.",  # noqa: E501
        (("aten::fmod.Tensor", "compile", "float32", "float32[256,4096], float32[256,4096]"),),
        may_pass=True,
    ),
    Group(
        "[accuracy: division remainder] The device gives a wrong floor quotient or remainder for some inputs. The compile path also gives a wrong value for a zero divisor.",  # noqa: E501
        (
            ("aten::remainder.Scalar", "compile", "float32", "float32[262144], 0.0"),
            (
                "aten::div_.Tensor_mode",
                "compile",
                "float32",
                "float32[256,4096], float32[256,4096], rounding_mode='floor'",
            ),
            (
                "aten::remainder.Tensor_out",
                "*",
                "float32",
                "float32[256,4096], float32[256,4096], out=float32[256,4096]",
            ),
        ),
    ),
    Group(
        "[accuracy: compile special_entr negative input] The compile path does not give the same NaN or infinity as the CPU for some inputs.",  # noqa: E501
        (
            ("aten::special_entr", "compile", "float32", "float32[256,4096]"),
            (
                "aten::special_entr.out",
                "compile",
                "float32",
                "float32[256,4096], out=float32[256,4096]",
            ),
        ),
    ),
    Group(
        "[accuracy: compile index accumulate] The compile path adds the values at the indices incorrectly.",  # noqa: E501
        (
            (
                "aten::index_add_",
                "compile",
                "float32",
                "float32[32,4032], 0, int64[10], float32[10,4032], alpha=1",
            ),
            (
                "aten::scatter_add_",
                "compile",
                "bfloat16",
                "bfloat16[1,1024,1024], 1, int64[1,256,1024], bfloat16[1,256,1024]",
            ),
            (
                "aten::_index_put_impl_",
                "compile",
                "bfloat16",
                "bfloat16[8,4088,2048], [int64[64]], bfloat16[64,4088,2048], True, True",
            ),
            (
                "aten::index_add_",
                "compile",
                "float32",
                "float32[32,4032], 0, int64[11], float32[11,4032], alpha=1",
            ),
            (
                "aten::index_add_",
                "compile",
                "float32",
                "float32[32,4032], 0, int64[12], float32[12,4032], alpha=1",
            ),
            (
                "aten::index_add_",
                "compile",
                "float32",
                "float32[32,4032], 0, int64[13], float32[13,4032], alpha=1",
            ),
            (
                "aten::index_add_",
                "compile",
                "float32",
                "float32[32,4032], 0, int64[14], float32[14,4032], alpha=1",
            ),
            (
                "aten::index_add_",
                "compile",
                "float32",
                "float32[32,4032], 0, int64[15], float32[15,4032], alpha=1",
            ),
            (
                "aten::scatter_add_",
                "compile",
                "float32",
                "float32[4096,128], 1, int64[4096,8], float32[4096,8]",
            ),
            (
                "aten::scatter_add_",
                "compile",
                "float32",
                "float32[4096,64], 1, int64[4096,6], float32[4096,6]",
            ),
            (
                "aten::scatter_add_",
                "compile",
                "float32",
                "float32[4096,16], 1, int64[4096,1], float32[4096,1]",
            ),
            (
                "aten::scatter_add_",
                "compile",
                "bfloat16",
                "bfloat16[96,384], 1, int64[96,8], bfloat16[96,8]",
            ),
            (
                "aten::scatter_add_",
                "compile",
                "float32",
                "float32[96,128], 1, int64[96,4], float32[96,4]",
            ),
        ),
    ),
    Group(
        "[accuracy: compile argsort ties] The compile argsort orders equal values differently than the stable CPU order.",  # noqa: E501
        (("aten::argsort", "compile", "float32", "float32[256,4096], 1, False"),),
    ),
    Group(
        "[accuracy: compile binary_cross_entropy.out reduction] The compile path gives a wrong reduced loss for the out= overload.",  # noqa: E501
        (
            (
                "aten::binary_cross_entropy.out",
                "compile",
                "float32",
                "float32[256,1024], float32[256,1024], out=float32[]",
            ),
        ),
    ),
    Group(
        "[accuracy: int8 weight matmul] The device result is not close to the CPU result at the input dtype. The CPU has no float64 kernel for this op.",  # noqa: E501
        (
            (
                "aten::_weight_int8pack_mm",
                "*",
                "float32",
                "float32[32,4096], int8[4096,4096], float32[4096]",
            ),
        ),
    ),
    Group(
        "[harness: ormqr sample] The random sample is not a valid input, so the results have NaN at different places. Make a valid sample.",  # noqa: E501
        (
            (
                "aten::ormqr",
                "compile",
                "float32",
                "float32[256,128], float32[128], float32[256,64], True, False",
            ),
        ),
    ),
    Group(
        "[accuracy: compile index_put overwrite] The compile path writes wrong values for index_put without accumulate, also with unique indices.",  # noqa: E501
        (
            (
                "aten::_index_put_impl_",
                "compile",
                "float32",
                "float32[2048,12288], [int64[1024]], float32[1024,12288], True, False",
            ),
            (
                "aten::_index_put_impl_",
                "compile",
                "float32",
                "float32[4096,4096], [int64[2048]], float32[2048,4096], True, False",
            ),
            (
                "aten::_index_put_impl_",
                "compile",
                "float32",
                "float32[8192,2048], [int64[4096]], float32[4096,2048], True, False",
            ),
            (
                "aten::_index_put_impl_",
                "compile",
                "float32",
                "float32[4096,4096], [int64[4096]], float32[4096,4096], True, False",
            ),
            (
                "aten::_index_put_impl_",
                "compile",
                "float32",
                "float32[4096,4096], [int64[256]], float32[256,4096], True, False",
            ),
        ),
    ),
    Group(
        "[accuracy: compile int64 repeat] The compile path gives wrong values for repeat of an int64 tensor.",  # noqa: E501
        (
            ("aten::repeat", "compile", "int64", "int64[1,448], [1,1]"),
            ("aten::repeat.out", "compile", "int64", "int64[1,448], [1,1], out=int64[1,448]"),
        ),
    ),
    Group(
        "[dtype: norm statistics] For a bfloat16 or float16 input, the device norm ops return float32 statistics (mean and rstd or invstd). The CPU returns the input dtype.",  # noqa: E501
        (
            (
                "aten::_native_batch_norm_legit",
                "eager",
                "bfloat16",
                "bfloat16[2,64,1024], bfloat16[64], bfloat16[64], float32[64], float32[64], True, 0.1, 1e-05",  # noqa: E501
            ),
            (
                "aten::native_layer_norm",
                "eager",
                "bfloat16",
                "bfloat16[1,1025,512], [512], bfloat16[512], bfloat16[512], 1e-05",
            ),
        ),
    ),
]
