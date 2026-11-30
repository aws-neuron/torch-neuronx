"""Pre-compiled NEFFs that ship in the torch-neuronx package.

The NEFF cache reads a NEFF from the pack of this platform target and logical core count when
its persistent NEFF key is not in the cache directory. Build the packs with
``python -m torch_neuronx.precompiled.build``. ``TORCH_NEURONX_DISABLE_PRECOMPILED=1``
turns the library off.
"""

from pathlib import Path

from torch_neuronx import _C

PACKS_DIR = Path(__file__).parent / "packs"

_C._precompiled_set_root(str(PACKS_DIR))


def status() -> str:
    """Return ``"ok"``, ``"off"``, or the reason why the library is empty in this process."""
    return _C._precompiled_status()
