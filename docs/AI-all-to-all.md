# All-to-All collective support (`all_to_all`, `all_to_all_single` / a2a-v)

Reference for the all-to-all family on the `"neuron"` backend. The C++
`NeuronBackend` owns dispatch; see `docs/AI-distributed.md` for the backend
contract and shared collective lowering path.

> **Source navigation.** Run this command from the repository root:
>
> `rg -n 'NeuronBackend::alltoall|alltoall_base|nki_all_to_all_v_single|_all_to_all_v_hbm|UseNkiAllToAllV' torch_neuronx/csrc/distributed torch_neuronx/distributed tests/distributed`
>
> If `rg` is unavailable, use `git grep -n -E` with the same pattern and paths.

## Surface and routing

`torch_neuronx/csrc/distributed/NeuronBackend.cpp` handles both list-form and
single-tensor APIs:

- `dist.all_to_all(out_list, in_list)` calls `NeuronBackend::alltoall`. Each rank
  selects the path from its own chunk shapes. Equal chunk shapes use the even
  `ALLTOALL` lowering. If chunk sizes differ only in dim 0, the rank concatenates
  its input list and routes the packed buffer and per-rank row counts to
  `nki_all_to_all_v_single`. All trailing dimensions must match. If NKI a2a-v is
  disabled or does not support the group, the backend uses the padded even
  fallback. A rank with equal chunks cannot join peers with unequal chunks, so
  give unequal chunks to all ranks of the group, or use `all_to_all_single` with
  split sizes.
- `dist.all_to_all_single(out, in, output_split_sizes, input_split_sizes)` calls
  `NeuronBackend::alltoall_base`. It selects the path from whether the caller
  passes split sizes, not from their values. Without split sizes, it uses the
  even `ALLTOALL` lowering with no all-reduce. With split sizes, also equal ones,
  it uses NKI a2a-v when enabled and supported. Otherwise, it uses the padded
  even fallback.

`UseNkiAllToAllV()` reads `NEURON_USE_NKI_ALLTOALLV` at dispatch time. The NKI
path is enabled when the variable is unset or set to `1`. Any other value
disables NKI. Uneven `alltoall_base` and unequal list-form `all_to_all` then
use the padded even fallback.

### Padded even fallback

The fallback pads every chunk to the largest chunk of the group, rounded up to
one of 8 sizes for each power of two, runs the even `alltoall`, and copies the
real rows out. All ranks use the same padded size,
so they compile the same NEFF. The largest chunk comes from the a2a-v capacity
all-reduce when the a2a-v buffer is too large, or from a MAX all-reduce in the
other cases. The fallback supports trailing dimensions and the list form.

The backend uses the fallback in these cases:

- NKI a2a-v is disabled.
- On trn3, LNC is not 2.
- On trn2, the group is on more than one chip and does not have 8 ranks on two
  chips, for example a group with one rank on each chip.
- On trn2, an a2a-v buffer of a group on more than one chip is larger than 8 MiB,
  or larger than half of the RDH channel buffer
  (`NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE`, 40 MiB by default).

## NKI a2a-v buffers and metadata

`torch_neuronx/python_ops/nki_kernels/all_to_all_v.py` defines the kernels.
Collective source, destination, and metadata tensors must be named
`nl.shared_hbm` buffers. The kernels stage input and metadata into those
buffers, run the collective, and stage the result back to the kernel output.
Do not pass kernel I/O tensors directly to the collective.

`torch_neuronx/distributed/ops/all_to_all_v.py` owns the host-side layout:

1. Flatten each row to width `H` and keep the payload packed by destination.
2. Build `uint32` metadata with shape `[4, EP]`. Its rows are send counts,
   send displacements, receive counts, and receive displacements. Counts and
   displacements are in elements, so row counts are multiplied by `H`.
3. All-reduce `[send_rows, recv_rows, largest send chunk]` with MAX. This gives
   every rank the same source and destination capacities and therefore the same
   kernel shapes.
4. Round both capacities up to a multiple of `EP`. If a buffer is larger than the
   runtime limit, every rank returns the largest send chunk, and the backend uses
   the padded even fallback.
5. Round both capacities up to one of 8 sizes for each power of two, then to a
   multiple of `EP`. Cap each capacity at the largest multiple of `EP` that fits
   in the runtime limit, so that the rounding alone never causes the fallback.
   Pad only the buffers; the metadata still addresses the real packed prefixes.
   MoE routing changes the splits on every step, and the 8 sizes keep the number
   of compiled NEFF shapes small, with less than 12.5% padding.
6. Call `_all_to_all_v_hbm` with `recv_counts_known=True` and
   `has_rdispls=True`. Explicit receive displacements make the received blocks
   a packed source-major prefix.
7. Copy the packed prefix into the output tensor, or copy each source block
   into its corresponding output-list tensor.

`tests/distributed/collective_ops/test_alltoall_v.py` checks the `[4, EP]`
metadata values, global capacities, packed list output, uneven single-tensor
routing, uneven list-form routing, empty ranks, zero-width chunks, explicit
even splits, invalid splits, and the padded even fallback (disabled NKI, an
unsupported group size, and a buffer above the runtime limit).
`tests/distributed/collective_ops/test_alltoall_v_16_ranks.py` checks a 16-rank
group on 4 chips and groups with one rank on each chip.

## Group-size support

The even `alltoall` lowering accepts group sizes 2, 4, 8, 16, or a multiple of
32. It also validates replica-group alignment.

`NeuronBackend::NkiAllToAllVSupportsGroup` selects the NKI a2a-v path. It
accepts group sizes 4, 8, 16, or a multiple of 32. Each replica group must start
at a multiple of the group size, so a strided group does not use NKI a2a-v. On
trn2, the group must be on one chip, or have 8 ranks on two chips. On trn3, LNC
must be 2.

If NKI a2a-v does not support the group, uneven `alltoall_base` and unequal
list-form `all_to_all` use the padded even fallback.

## Runtime dependency

The a2a-v mesh subtype requires runtime and collectives packages that support
`ALLTOALL_V`. Upgrade both packages if the runtime rejects the operation at
load time. The even `alltoall` on a group with one rank on each chip needs the
runtime fix for the one-rank-per-chip size check (KaenaRuntime, merged after
2.x.90542).

## Notes and limits

- Each `all_to_all_single` with split sizes and each unequal list-form `all_to_all`
  costs one all-reduce and a host read. If all chunks of the group have the same
  size, `all_to_all_single` then runs the even `alltoall`. To avoid it for an equal exchange, call
  `dist.all_to_all_single` without split sizes. The functional
  `all_to_all_single` always passes split sizes.

- Ranks with explicit zero splits still enter a2a-v so peers can exchange data.
  An implicit globally empty equal exchange keeps the no-op fast path. Chunks
  with a row width of 0 also return at once, because no rank has data.
- Variable a2a-v is an eager path. `all_to_all_single` split lists are host
  values, so device-derived routing counts are not directly captured by
  `torch.compile`.

## See also

- `docs/AI-distributed.md` - backend, collective lowering, SPMD, and mesh.
- `docs/AI-compilation-kernels.md` - NKI and NEFF compilation paths.
