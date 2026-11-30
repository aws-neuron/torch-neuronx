"""trn2 fast path of ``aten.grid_sampler_2d``: nkilib's ``grid_sample`` kernel.

``nkilib.experimental.vision.grid_sample`` rewrites the input into an HBM scratch of 2 x 2
neighbourhoods and fetches the taps of every output pixel with batched indirect DMA gathers.
``grid_sample_nki_eligible`` decides which calls the kernel takes, and ``grid_sample_nki``
runs it. nkilib's ``grid_sample_supported`` checks the kernel's own limits. It comes in the
same nkilib release as the kernel: without it there is no fast path, and the grid_sampler_2d
decomposition takes every call.
"""

from torch_neuronx.utils import get_logical_neuron_cores

_MODES = ("bilinear", "nearest")
_PADDING_MODES = ("zeros", "border", "reflection")
# For rows (C elements) of this size or more, the single gather is faster than the kernel.
_MAX_ROW_BYTES = 2048

try:
    from nkilib.experimental.vision.grid_sample import grid_sample as _grid_sample_kernel
    from nkilib.experimental.vision.grid_sample import grid_sample_supported

    from torch_neuronx.nki_hop import wrap_nki

    _wrapped_grid_sample = wrap_nki(_grid_sample_kernel)
    _has_nki_grid_sample = True
except (ImportError, ModuleNotFoundError):
    _has_nki_grid_sample = False


def grid_sample_nki_eligible(input, grid, interpolation_mode, padding_mode):
    """Whether nkilib's grid_sample kernel takes a grid_sampler_2d call.

    The kernel runs on trn2 at one or two logical cores, for bilinear and nearest sampling of
    float32, bfloat16 or float16 device inputs of static shapes. ``grid_sample_supported``
    checks the rest of its limits on the host. Rows of ``_MAX_ROW_BYTES`` or more keep the
    single gather, which is faster there.

    Args:
        input (torch.Tensor): Input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oH, oW, 2)``.
        interpolation_mode (int): ``0`` bilinear, ``1`` nearest, ``2`` bicubic.
        padding_mode (int): ``0`` zeros, ``1`` border, ``2`` reflection.

    Returns:
        bool: ``True`` when the kernel takes the call.
    """
    if not _has_nki_grid_sample or interpolation_mode not in (0, 1):
        return False
    if padding_mode not in (0, 1, 2) or input.device.type == "cpu":
        return False
    if input.dim() != 4 or grid.dim() != 4:
        return False
    if not all(isinstance(d, int) for d in (*input.shape, *grid.shape)):
        return False  # symbolic sizes: the kernel is traced for static shapes
    if input.shape[1] * input.element_size() >= _MAX_ROW_BYTES:
        return False
    try:
        from torch_neuronx.utils import get_platform_target

        platform_target = get_platform_target()
    except RuntimeError:
        return False
    return int(get_logical_neuron_cores()) in (1, 2) and grid_sample_supported(
        tuple(input.shape),
        tuple(grid.shape),
        str(input.dtype).removeprefix("torch."),
        _MODES[interpolation_mode],
        _PADDING_MODES[padding_mode],
        platform_target,
        str(grid.dtype).removeprefix("torch."),
    )


def grid_sample_nki(input, grid, interpolation_mode, padding_mode, align_corners):
    """Sample a grid_sampler_2d call with nkilib's grid_sample kernel.

    Call it only for a call that ``grid_sample_nki_eligible`` accepts.

    Args:
        input (torch.Tensor): Input of shape ``(N, C, H, W)``.
        grid (torch.Tensor): Normalized grid of shape ``(N, oH, oW, 2)``.
        interpolation_mode (int): ``0`` bilinear, ``1`` nearest.
        padding_mode (int): ``0`` zeros, ``1`` border, ``2`` reflection.
        align_corners (bool): Whether -1 and 1 are the centers of the corner pixels.

    Returns:
        torch.Tensor: Sampled tensor of shape ``(N, C, oH, oW)``.
    """
    return _wrapped_grid_sample[(int(get_logical_neuron_cores()),)](
        input.contiguous(),
        grid.contiguous(),
        _MODES[interpolation_mode],
        _PADDING_MODES[padding_mode],
        bool(align_corners),
    )
