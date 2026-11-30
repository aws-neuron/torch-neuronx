"""Per-op dynamic NKI adapters.

Each module exposes ``register()`` that adds its DynamicNkiEntry(ies) to the
registry. ``elementwise`` covers silu/exp/sin/cos/sigmoid/log/neg/add/mul via one factory;
``cast`` covers _to_copy/copy_ (one cast kernel, two destinations);
matmul/gather/scatter stay bespoke. ``register_all()`` wires them all; the
package ``__init__`` calls it behind the feature flag.
"""


def register_all():
    """Register every dynamic NKI adapter in this package."""
    from . import (
        bitwise,
        cast,
        comparison,
        concat,
        div,
        elementwise,
        fused_adamw,
        gather,
        logical,
        matmul,
        matmul_k,
        reduction,
        row_split,
        scatter,
        silu_bwd,
        strided_lane,
        where,
    )

    silu_bwd.register()
    elementwise.register()
    cast.register()
    matmul.register()
    matmul_k.register()
    gather.register()
    scatter.register()
    reduction.register()
    concat.register()
    where.register()
    bitwise.register()
    comparison.register()
    logical.register()
    div.register()
    row_split.register()
    strided_lane.register()
    fused_adamw.register()
