"""NKI ops of the varlen attention kernel in ``varlen_attn.py``."""

import torch

from torch_neuronx import nki_op, wrap_nki
from torch_neuronx.python_ops.nki_kernels.varlen_attn import (
    varlen_attn_flat_bwd,
    varlen_attn_flat_fwd,
)
from torch_neuronx.utils import get_logical_neuron_cores

__all__ = [
    "varlen_attn_flat_bwd_nki",
    "varlen_attn_flat_bwd_op",
    "varlen_attn_flat_fwd_nki",
    "varlen_attn_flat_fwd_op",
]


def varlen_attn_flat_fwd_nki(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gtab_s: torch.Tensor,
    gtab_p: torch.Tensor,
    ftab: torch.Tensor,
    gtab_l: torch.Tensor,
    gtab_m: torch.Tensor,
    n: torch.Tensor,
    scale: float,
    causal: bool,
    lanes: int,
    hcc: int,
    hb: int,
    sec: int,
    gql: int,
    sep: int,
    head_major: bool = False,
    window: int = 0,
    prescale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the flat-schedule varlen attention forward through NKI.

    Args:
        q (torch.Tensor): Queries ``(T, Hq, d)``, contiguous.
        k (torch.Tensor): Keys ``(T, Hkv, d)``, contiguous.
        v (torch.Tensor): Values ``(T, Hkv, d)``, contiguous.
        gtab_s (torch.Tensor): Groups with at least ``sec`` interior key blocks.
        gtab_p (torch.Tensor): The other groups.
        ftab (torch.Tensor): Lane table.
        gtab_l (torch.Tensor): 2048-row groups of long causal sequences.
        gtab_m (torch.Tensor): 1024-row groups of long causal sequences.
        n (torch.Tensor): Section, plain, lane iteration, 2048-row and 1024-row group counts.
        scale (float): Softmax scale.
        causal (bool): Causal masking.
        lanes (int): Lanes per iteration.
        hcc (int): Query heads per core that one pass handles.
        hb (int): Query heads per batch inside a pass.
        sec (int): Interior key blocks per section.
        gql (int): Query tiles of a long group.
        sep (int): Kernel schedule setting of the long groups.
        head_major (bool): Return the output ``(Hq, T, d)`` and the logsumexp ``(Hq, T)``.
        prescale (bool): Scale the scores before the row max (False: in the exp).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Output ``(T + 128, Hq * d)`` and fp32 logsumexp
        ``(T + 128, Hq)``, rows past ``T`` are scratch; head major, ``(Hq, T, d)`` and ``(Hq, T)``.
    """
    grid = (int(get_logical_neuron_cores()),)
    return wrap_nki(varlen_attn_flat_fwd)[grid](
        q,
        k,
        v,
        gtab_s,
        gtab_p,
        ftab,
        gtab_l,
        gtab_m,
        n,
        scale=scale,
        causal=causal,
        lanes=lanes,
        with_lse=True,
        hcc=hcc,
        hb=hb,
        tp="dma",
        ps_o=3,
        sec=sec,
        tp_l="pe",
        ps_w=2,
        wide=True,
        gql=gql,
        sep=sep,
        head_major=head_major,
        window=window,
        prescale=prescale,
    )


@nki_op("nki_kernels::varlen_attn_flat_fwd")
def varlen_attn_flat_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gtab_s: torch.Tensor,
    gtab_p: torch.Tensor,
    ftab: torch.Tensor,
    gtab_l: torch.Tensor,
    gtab_m: torch.Tensor,
    n: torch.Tensor,
    scale: float,
    causal: bool,
    lanes: int,
    hcc: int,
    hb: int,
    sec: int,
    gql: int,
    sep: int,
    prescale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the flat-schedule varlen attention forward. See ``varlen_attn_flat_fwd_nki``."""
    return varlen_attn_flat_fwd_nki(
        q,
        k,
        v,
        gtab_s,
        gtab_p,
        ftab,
        gtab_l,
        gtab_m,
        n,
        scale,
        causal,
        lanes,
        hcc,
        hb,
        sec,
        gql,
        sep,
        prescale=prescale,
    )


def varlen_attn_flat_bwd_nki(
    q: torch.Tensor,
    grad_out: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    tab_w: torch.Tensor,
    tab_w1: torch.Tensor,
    tab_f: torch.Tensor,
    tab_f1: torch.Tensor,
    tab_p: torch.Tensor,
    tab_1: torch.Tensor,
    rows_p: torch.Tensor,
    rows_1: torch.Tensor,
    tab_s: torch.Tensor,
    tab_s1: torch.Tensor,
    rows_s: torch.Tensor,
    rows_s1: torch.Tensor,
    n: torch.Tensor,
    fin_wp: torch.Tensor,
    fin_w1: torch.Tensor,
    fin_part: torch.Tensor,
    fin_tiny: torch.Tensor,
    tile_start: torch.Tensor,
    scale: float,
    p_items: int,
    p_wide: int,
    p_short: int,
    kv_split: bool,
    n_seq: int,
    window: int = 0,
    lse_grad: bool = False,
    dq_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the flat-schedule varlen attention backward through NKI.

    Args:
        q, grad_out, out (torch.Tensor): Queries, output gradients and outputs ``(T, Hq * d)``.
        k, v (torch.Tensor): Keys and values, ``(T, Hkv * d)`` rows.
        lse (torch.Tensor): fp32 logsumexp ``(Hq, T)``.
        tab_w, tab_w1 (torch.Tensor): 256-row window steps with masks.
        tab_f, tab_f1 (torch.Tensor): 256-row window steps without masks.
        tab_p, tab_1, rows_p, rows_1 (torch.Tensor): 128-row window steps.
        tab_s, tab_s1, rows_s, rows_s1 (torch.Tensor): Steps of sequences of at most 128 rows.
        n (torch.Tensor): ``(1, 19)`` loop bounds.
        fin_wp, fin_w1, fin_part, fin_tiny (torch.Tensor): Finalize block tables.
        tile_start (torch.Tensor): Query tile starts of the dQ pass.
        scale (float): Softmax scale.
        p_items, p_wide, p_short (int): Steps per loop iteration of each table.
        kv_split (bool): Each core owns ``Hkv / lnc`` key heads.
        n_seq (int): Sequences in the step tables.
        lse_grad (bool): ``lse`` is ``(2 * Hq, T)``: the logsumexp, then its gradient.
        dq_rows (bool): Return dq in natural ``(T, Hq * d)`` rows.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: dq ``(Hq, d, Tk)`` (``(Tk, Hq * d)``
        with ``dq_rows``), dk and dv ``(Hkv, d, Tk)`` bf16, or fp32 per-core dk and dv without
        split key heads.
    """
    grid = (int(get_logical_neuron_cores()),)
    return wrap_nki(varlen_attn_flat_bwd)[grid](
        q,
        grad_out,
        k,
        v,
        out,
        lse,
        tab_w,
        tab_w1,
        tab_f,
        tab_f1,
        tab_p,
        tab_1,
        rows_p,
        rows_1,
        tab_s,
        tab_s1,
        rows_s,
        rows_s1,
        n,
        fin_wp,
        fin_w1,
        fin_part,
        fin_tiny,
        tile_start,
        scale=scale,
        p_items=p_items,
        p_wide=p_wide,
        p_short=p_short,
        kv_split=kv_split,
        n_seq=n_seq,
        window=window,
        lse_grad=lse_grad,
        dq_rows=dq_rows,
    )


@nki_op("nki_kernels::varlen_attn_flat_bwd")
def varlen_attn_flat_bwd_op(
    q: torch.Tensor,
    grad_out: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    tab_w: torch.Tensor,
    tab_w1: torch.Tensor,
    tab_f: torch.Tensor,
    tab_f1: torch.Tensor,
    tab_p: torch.Tensor,
    tab_1: torch.Tensor,
    rows_p: torch.Tensor,
    rows_1: torch.Tensor,
    tab_s: torch.Tensor,
    tab_s1: torch.Tensor,
    rows_s: torch.Tensor,
    rows_s1: torch.Tensor,
    n: torch.Tensor,
    fin_wp: torch.Tensor,
    fin_w1: torch.Tensor,
    fin_part: torch.Tensor,
    fin_tiny: torch.Tensor,
    tile_start: torch.Tensor,
    scale: float,
    p_items: int,
    p_wide: int,
    p_short: int,
    kv_split: bool,
    n_seq: int,
    dq_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the flat-schedule varlen attention backward. See ``varlen_attn_flat_bwd_nki``."""
    return varlen_attn_flat_bwd_nki(
        q,
        grad_out,
        k,
        v,
        out,
        lse,
        tab_w,
        tab_w1,
        tab_f,
        tab_f1,
        tab_p,
        tab_1,
        rows_p,
        rows_1,
        tab_s,
        tab_s1,
        rows_s,
        rows_s1,
        n,
        fin_wp,
        fin_w1,
        fin_part,
        fin_tiny,
        tile_start,
        scale,
        p_items,
        p_wide,
        p_short,
        kv_split,
        n_seq,
        dq_rows=dq_rows,
    )
