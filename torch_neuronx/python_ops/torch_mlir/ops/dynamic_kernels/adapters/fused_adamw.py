"""_fused_adamw_ dynamic NKI adapter: a fixed set of NEFFs for every parameter list.

The static lowering compiles one NEFF for the full parameter list, so each new
model or sharding compiles again. Here ``run_fn`` groups the parameters by dtype
and size tier (see ``trace_numel``) and executes one precompiled NEFF for each
batch of up to ``_SLOTS`` parameters. A short batch uses the NEFF with the next
power-of-two slot count, and padding slots fill the rest.
The parameter tensors are both the NEFF inputs and outputs, so the update is in
place. A small int32 ``ctrl`` tensor (cached per batch) gives the kernel its trip
counts and row offsets. The step counts stay on the device, and the bias
corrections are computed in the kernel.

The adapter declines amsgrad, maximize, a tensor lr, grad_scale, found_inf and beta1 <= 0.5.
"""

import functools

import torch

from torch_neuronx import _C
from torch_neuronx.utils import get_logical_neuron_cores

from ...optimizer import _bias_correction_tables
from ..adapter_utils import _compile_or_load_neff, _device_key
from ..fused_adamw_kernel import (
    BIAS_ROWS,
    CTRL_LEN,
    HYPER_LEN,
    fused_adamw_ctrl,
    padding_numel,
    trace_numel,
)
from ..registry import DynamicNkiEntry, register_dynamic_nki

_GRAPH_NAME = "dynamic_nki_fused_adamw"
_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@functools.cache
def _num_programs():
    # Read at the first call, not at import: the LNC query can need the Neuron runtime.
    return int(get_logical_neuron_cores())


# Parameters per NEFF execution. Each execution has a fixed cost, so batch them.
# A padding slot costs as much as a real one, so short batches use fewer slots.
_SLOTS = 8
_SLOT_COUNTS = (1, 2, 4, 8)

_CTRL_CACHE: dict = {}
_PAD_CACHE: dict = {}
_HYPER_CACHE: dict = {}
_HYPER_CACHE_MAX = 64
_BIAS_CACHE: dict = {}
# A momentum schedule (OneCycleLR cycles beta1 by default) gives a new table each step; each
# table is 512 KiB on the device, so keep only the latest few.
_BIAS_CACHE_MAX = 4


def _name(dtype):
    return str(dtype).removeprefix("torch.")


def _ctrl(numels, dtype, traced, slots, device):
    """int32 [slots, CTRL_LEN]. A padding slot updates its scratch buffer of the tier."""
    key = (numels, dtype, traced, slots, *_device_key(device))
    t = _CTRL_CACHE.get(key)
    if t is None:
        rows = [fused_adamw_ctrl(n, _name(dtype), _num_programs()) for n in numels]
        pad_n = _pad_numel(dtype, traced)
        pad = fused_adamw_ctrl(pad_n, _name(dtype), _num_programs(), padding=True)
        rows += [pad] * (slots - len(rows))
        # A row of another tier addresses outside its tensor, and nothing checks it.
        for n in (*numels, pad_n):
            assert trace_numel(n, _name(dtype), _num_programs()) == traced, (n, traced)
        t = torch.tensor(rows, dtype=torch.int32, device=device)
        _CTRL_CACHE[key] = t
    return t


def _pad_numel(dtype, traced):
    """Scratch element count in the tier of ``traced`` (see ``padding_numel``)."""
    return padding_numel(traced, _name(dtype), _num_programs())


def _pad_slot(dtype, traced, device):
    """(step, param, grad, exp_avg, exp_avg_sq) for a padding slot of one size tier."""
    key = (dtype, traced, *_device_key(device))
    slot = _PAD_CACHE.get(key)
    if slot is None:
        # A padding slot computes on garbage in its own scratch buffer, so no op fills it.
        buf = torch.empty(_pad_numel(dtype, traced), dtype=dtype, device=device)
        step = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        slot = (step, buf, buf, buf, buf)
        _PAD_CACHE[key] = slot
    return slot


def _hyper(lr, beta1, beta2, weight_decay, eps, device):
    # An LR schedule changes lr at each step, so bound the cache.
    key = (lr, beta1, beta2, weight_decay, eps, *_device_key(device))
    t = _HYPER_CACHE.get(key)
    if t is None:
        if len(_HYPER_CACHE) >= _HYPER_CACHE_MAX:
            _HYPER_CACHE.clear()
        # The default lowering computes 1 - lr * weight_decay in fp32 on the device.
        f32 = functools.partial(torch.tensor, dtype=torch.float32)
        decay = (1.0 - f32(lr) * f32(weight_decay)).item()
        values = [lr, beta1, beta2, 1.0 - beta1, 1.0 - beta2, eps, decay]
        assert len(values) == HYPER_LEN
        # An LR schedule misses the cache each step. A blocking copy of more than one element
        # synchronizes the stream, so the host would wait for all queued work each step.
        t = torch.tensor([values], dtype=torch.float32).to(device, non_blocking=True)
        _HYPER_CACHE[key] = t
    return t


@functools.lru_cache(maxsize=32)
def _bias_values(beta1, beta2):
    """Return 1 / (1 - beta1^t) and 1 / sqrt(1 - beta2^t), t = 1..BIAS_ROWS, as fp32 [BIAS_ROWS, 2].

    The values are those of the default lowering (``optimizer._bias_correction_tables``). Rows
    after the end of that table repeat its last row, which is 1.0 in fp32. Return None when that
    table is not complete: a later step clamps to the last row and would get a wrong value.
    """
    inv_bc1, inv_bc2_sqrt, complete = _bias_correction_tables(beta1, beta2)
    if not complete:
        return None
    table = torch.tensor([inv_bc1, inv_bc2_sqrt], dtype=torch.float64).T.to(torch.float32)
    return torch.cat([table, table[-1:].expand(BIAS_ROWS - len(table), 2)]).contiguous()


def _bias_table(beta1, beta2, device):
    key = (float(beta1), float(beta2), *_device_key(device))
    t = _BIAS_CACHE.get(key)
    if t is None:
        if len(_BIAS_CACHE) >= _BIAS_CACHE_MAX:
            del _BIAS_CACHE[next(iter(_BIAS_CACHE))]  # the oldest table
        t = _bias_values(float(beta1), float(beta2)).to(device, non_blocking=True)
        _BIAS_CACHE[key] = t
    return t


def _can_handle(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
    lr=1e-3,
    beta1=0.9,
    beta2=0.999,
    weight_decay=1e-2,
    eps=1e-8,
    amsgrad=False,
    maximize=False,
    grad_scale=None,
    found_inf=None,
    **_,
):
    if amsgrad or maximize or grad_scale is not None or found_inf is not None:
        return False
    if isinstance(lr, torch.Tensor) or not params:
        return False
    if isinstance(beta1, torch.Tensor) or isinstance(beta2, torch.Tensor):
        return False
    # The kernel has the lerp form of the default lowering's first moment for beta1 > 0.5 only.
    if not (0.5 < beta1 < 1.0 and 0.0 <= beta2 < 1.0):
        return False
    if _bias_values(float(beta1), float(beta2)) is None:
        return False
    if not (len(params) == len(grads) == len(exp_avgs) == len(exp_avg_sqs) == len(state_steps)):
        return False
    for i in range(len(params)):
        p = params[i]
        if p.device.type != "neuron" or p.dtype not in _DTYPES:
            return False
        for t in (grads[i], exp_avgs[i], exp_avg_sqs[i]):
            if t.dtype != p.dtype or t.shape != p.shape or t.device != p.device:
                return False
        for t in (p, grads[i], exp_avgs[i], exp_avg_sqs[i]):
            if not t.is_contiguous():
                return False
        step = state_steps[i]
        if step.device != p.device or step.dtype != torch.float32 or step.numel() != 1:
            return False
    return True


def _tier(p):
    return p.dtype, trace_numel(p.numel(), _name(p.dtype), _num_programs())


def _compile_fn(compile_key):
    """Trace the NEFF for one dtype, size tier and slot count."""
    from torch_neuronx.python_ops.torch_mlir.kernel import TorchMlirKernel

    from .. import wrappers

    dtype, numel, num_slots = compile_key
    slots = []
    for _ in range(num_slots):
        slots.append(torch.empty(1, 1, dtype=torch.float32, device="meta"))
        slots.extend(torch.empty(numel, dtype=dtype, device="meta") for _ in range(4))
    hyper = torch.empty(1, HYPER_LEN, dtype=torch.float32, device="meta")
    bias_table = torch.empty(BIAS_ROWS, 2, dtype=torch.float32, device="meta")
    ctrl = torch.empty(num_slots, CTRL_LEN, dtype=torch.int32, device="meta")
    kernel = TorchMlirKernel(torch_fn=wrappers.dynamic_fused_adamw_nki, op_name=_GRAPH_NAME)
    return _compile_or_load_neff(kernel, _GRAPH_NAME, (hyper, bias_table, ctrl, slots), None)


def _make_run_fn(entry):
    def run_fn(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs,
        state_steps,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        weight_decay=1e-2,
        eps=1e-8,
        dest=None,
        **_,
    ):
        """Execute one NEFF per batch of parameters. Return ``()``: the op has no output."""
        tiers: dict = {}
        for i in range(len(params)):
            if params[i].numel():
                tiers.setdefault(_tier(params[i]), []).append(i)
        # Prepare every launch before the first one runs. An error here (for example a NEFF
        # that fails to compile) falls back to the default lowering for the whole op, so no
        # parameter may be updated yet: it would get two steps.
        launches = []
        for key, idx in tiers.items():
            dtype, traced = key
            device = params[idx[0]].device
            hyper = _hyper(lr, beta1, beta2, weight_decay, eps, device)
            bias_table = _bias_table(beta1, beta2, device)
            for b in range(0, len(idx), _SLOTS):
                batch = idx[b : b + _SLOTS]
                slots = next(k for k in _SLOT_COUNTS if k >= len(batch))
                _hlo, cache_key = entry.get_compiled((dtype, traced, slots))
                inputs, outputs = [], []
                for i in batch:
                    p, ea, eas = params[i].view(-1), exp_avgs[i].view(-1), exp_avg_sqs[i].view(-1)
                    inputs += [state_steps[i].view(1, 1), p, grads[i].view(-1), ea, eas]
                    outputs += [p, ea, eas]
                pad = _pad_slot(dtype, traced, device)
                for _ in range(slots - len(batch)):
                    inputs += list(pad)
                    outputs += list(pad[1:4])
                ctrl = _ctrl(tuple(params[i].numel() for i in batch), dtype, traced, slots, device)
                launches.append((cache_key, [hyper, bias_table, ctrl, *inputs], outputs, batch))
        for cache_key, inputs, outputs, batch in launches:
            _C.execute_compiled_graph("_fused_adamw_", cache_key, inputs, outputs, False)
            for i in batch:
                entry.record_exec(params[i].numel())
        return ()

    return run_fn


def register():
    """Register the dynamic fused AdamW adapter."""
    entry = DynamicNkiEntry(
        compile_fn=_compile_fn,
        can_handle=_can_handle,
        prepare_io=None,
    )
    entry.run_fn = _make_run_fn(entry)
    register_dynamic_nki("_fused_adamw_", entry)
