"""DTensor handler for any / all over all dims. Reduce the local shard, then all-reduce the scalar.

any is the max of the shard results and all is the min, so a sharded input needs no all-gather.
"""

import torch
import torch.distributed._functional_collectives as funcol
from torch.distributed.tensor import DTensor, Replicate
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._redistribute import redistribute_local_tensor

aten = torch.ops.aten

_REDUCE_OPS = {aten.any.default: "max", aten.all.default: "min"}


def bool_full_reduction_handler(op_call, args, kwargs):
    """Return any(x) / all(x) of a DTensor as a Replicate scalar. Do not gather x."""
    spec = args[0]._spec
    mesh = spec.mesh
    # Other device types keep the upstream path: replicate the input, then reduce.
    keep_shards = mesh.device_type == "neuron" and mesh.get_coordinate() is not None
    placements = tuple(
        p if keep_shards and not p.is_partial() else Replicate() for p in spec.placements
    )
    local = args[0]._local_tensor
    if placements != spec.placements:
        target = DTensorSpec(mesh, placements, tensor_meta=spec.tensor_meta)
        local = redistribute_local_tensor(local, spec, target)
    out = op_call(local)
    for mesh_dim, p in enumerate(placements):
        if not p.is_replicate():
            out = funcol.all_reduce(out, _REDUCE_OPS[op_call], (mesh, mesh_dim))
    if isinstance(out, funcol.AsyncCollectiveTensor):
        out = funcol.wait_tensor(out)
    replicate = (Replicate(),) * mesh.ndim
    out_spec = DTensorSpec(
        mesh, replicate, tensor_meta=TensorMeta(out.shape, out.stride(), out.dtype)
    )
    return DTensor._op_dispatcher.wrap(out, out_spec)


for _op in _REDUCE_OPS:
    DTensor._op_dispatcher._custom_op_handlers[_op] = bool_full_reduction_handler
