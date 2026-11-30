"""Neuron custom FX Importer."""

import functools
import logging
import os
import re
import sys

import torch.fx
from torch_mlir import ir
from torch_mlir.dialects import torch as torch_d
from torch_mlir.extras.fx_importer import ContextCache, FxImporter, FxImporterHooks
from torch_mlir.ir import Location

from torch_neuronx.neuron_dynamo_backend.settings import _getenv_bool

ATEN_HIERARCHY_ENV_VAR = "TORCH_NEURONX_ATEN_HIERARCHY"
INLINE_INVOKE_SUBGRAPH_ENV_VAR = "TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH"

logger = logging.getLogger(__name__)


def enable_aten_hierarchy() -> bool:
    """Report whether node hierarchy strings include an ATen operation leaf.

    Returns:
        bool: ``True`` when ``TORCH_NEURONX_ATEN_HIERARCHY`` is enabled.

    Note:
        The setting is disabled by default and read from the process environment.
    """
    return bool(_getenv_bool(ATEN_HIERARCHY_ENV_VAR, False))


def inline_invoke_subgraph() -> bool:
    """Whether to import each invoke_subgraph body at each call site.

    By default each body is one private function and each call site is a func.call.
    """
    return bool(_getenv_bool(INLINE_INVOKE_SUBGRAPH_ENV_VAR, False))


def _module_stack(node: torch.fx.Node) -> dict | None:
    # fwd_nn_module_stack is set by AOT autograd on backward nodes
    return node.meta.get("nn_module_stack") or node.meta.get("fwd_nn_module_stack")


def _stack_keys(stack: dict | None) -> tuple:
    return tuple(stack or {})


@functools.cache
def _warn_no_rebase(call_site_keys: tuple) -> None:
    logger.warning(
        "Cannot move the module stack of an inlined nested_compile_region body to the call "
        f"site {list(call_site_keys)}: the body was traced at a call site of other modules. "
        "The ops of this call site keep the module hierarchy of the first call site."
    )


def _rebase_module_stack(
    stack: dict | None, call_site: list[tuple] | None, trace_sites=()
) -> dict | None:
    """Move the module stack of an inlined invoke_subgraph body node to a call site.

    All call sites of a nested_compile_region share one body, traced at one call site,
    so the leading entries of each body node stack name that call site's modules.
    Replace them with ``call_site``, the module stack entries of the call site that the
    body is imported at. ``call_site`` is None outside an inlined body.

    ``trace_sites`` are the module stack keys of the call sites of the body. The trace
    site is the one whose keys are a prefix of the body node stack keys. This works if
    the call sites are in modules of different classes or depths. If no call site
    matches, for example because AOTAutograd inlined the trace site, replace the leading
    ``len(call_site)`` entries if their module classes match ``call_site``. Else keep the
    stack and log a warning.

    Only the call-site prefix is moved. The call counts (``@N``) of the modules below it
    stay as in the trace site, so a module called at more than one call site, for
    example a module of the parent that each block calls, can have a different count
    than without the region.

    A body node without a module stack keeps none, as without the region: AOTAutograd
    adds such nodes, for example gradient accumulation in the backward.
    """
    if call_site is None or not stack:
        return stack
    entries = list(stack.items())
    keys = [key for key, _ in entries]
    for trace in sorted(trace_sites, key=len, reverse=True):
        if list(trace) == keys[: len(trace)]:
            return dict(call_site + entries[len(trace) :])
    n = len(call_site)
    if (
        n
        and len(entries) >= n
        and all(body[1][1] == site[1][1] for body, site in zip(entries, call_site, strict=False))
    ):
        return dict(call_site + entries[n:])
    if n:
        _warn_no_rebase(tuple(key for key, _ in call_site))
    return stack


def _get_hierarchy_string(node: torch.fx.Node) -> str | None:
    """Build hierarchy string from FX node metadata.

    If 'call_hierarchy' metadata is present (function call and module stacks),
    uses it directly. Otherwise falls back to nn_module_stack (module-only).

    Output format (default): ClassName[attr][count]/func_name[count]/...

    When TORCH_NEURONX_ATEN_HIERARCHY=1, an aten-op leaf is appended:
        ClassName[attr][count]/.../aten.op.overload[node_name]
    An invoke_subgraph call site gets no leaf: the compiler moves the ops of the
    callee to the hierarchy of the call site, and they have their own leaves.
    """
    # Preferred path: unified call hierarchy
    call_hierarchy = node.meta.get("call_hierarchy")
    if call_hierarchy:
        # TODO (pending PyTorch Upstream)
        pass

    # Fallback: module-only hierarchy from nn_module_stack
    nn_module_stack = _module_stack(node)
    aten_hierarchy = enable_aten_hierarchy()

    # Legacy behavior when the flag is off: no module stack -> no hierarchy.
    # With the flag on, a call_function node still gets an aten-op leaf.
    if not nn_module_stack and not aten_hierarchy:
        return None

    segments = []
    for key, (path, cls) in (nn_module_stack or {}).items():
        path = path.replace("L['self'].", "")

        if path == "L['self']":
            continue  # skip root module entry

        cls_name = cls.__name__ if hasattr(cls, "__name__") else str(cls)
        attr = path.rsplit(".", 1)[-1] if "." in path else path
        call_count = int(str(key).split("@")[1]) if "@" in str(key) else 0
        segments.append(f"{cls_name}[{attr}][{call_count}]")

    if (
        aten_hierarchy
        and node.op == "call_function"
        and node.target is not torch.ops.higher_order.invoke_subgraph
    ):
        segments.append(f"{node.target}[{node.name}]")

    return "/".join(segments) if segments else None


@functools.lru_cache(maxsize=8)
def _import_roots(sys_path: tuple[str, ...], cwd: str) -> tuple[str, ...]:
    roots = {os.path.normpath(os.path.join(cwd, p)) for p in sys_path}
    return tuple(sorted(roots, key=len, reverse=True))


@functools.lru_cache(maxsize=4096)
def _relative_source_path(path: str, roots: tuple[str, ...]) -> str:
    """Return ``path`` relative to the longest import root that contains it.

    The NEFF cache key hashes the MLIR, so an absolute install path in a location gives a
    different key in each virtualenv. A path under no root stays unchanged.
    """
    for root in roots:
        prefix = root.rstrip(os.sep) + os.sep
        if path.startswith(prefix):
            return path[len(prefix) :]
    return path


class NeuronContextCache(ContextCache):
    """Track hierarchy-aware source locations during FX import.

    Args:
        *args: Positional arguments forwarded to ``ContextCache``.
        **kwargs: Keyword arguments forwarded to ``ContextCache``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.has_hierarchy = False

    def get_node_location(self, node: torch.fx.Node) -> Location | None:
        """Fuse an FX node hierarchy with its source location.

        Args:
            node (torch.fx.Node): FX node whose import location is requested.

        Returns:
            Location | None: Fused hierarchy and source location, either location
            alone, or ``None`` when neither is available.

        Note:
            Finding a hierarchy sets ``has_hierarchy`` on this cache. Each file path is
            relative to its ``sys.path`` entry.
        """
        source_loc = self._source_location(node)
        hierarchy = _get_hierarchy_string(node)

        if not hierarchy:
            return source_loc

        self.has_hierarchy = True
        hierarchy_loc = Location.name(hierarchy, context=self._c)
        return (
            Location.fused([hierarchy_loc, source_loc], context=self._c)
            if source_loc
            else hierarchy_loc
        )

    def _source_location(self, node: torch.fx.Node) -> Location | None:
        # Same frames as ContextCache.get_node_location, with import-root-relative paths.
        if node.meta.get("stack_trace") is None:
            return None
        frames = re.findall(r"""File "([^"]+)", line ([0-9]+),""", node.stack_trace or "")
        try:
            cwd = os.getcwd()
        except FileNotFoundError:
            # The working directory was removed. Relative sys.path entries then match no frame.
            cwd = ""
        roots = _import_roots(tuple(p for p in sys.path if isinstance(p, str)), cwd)
        locations = [
            Location.file(_relative_source_path(f, roots), int(line), col=0, context=self._c)
            for f, line in frames
        ]
        if len(locations) > 1:
            return Location.callsite(locations[-1], locations[-2::-1], context=self._c)
        if locations:
            return locations[0]
        return Location.unknown(context=self._c)


class NeuronFxImporter(FxImporter):
    """Import FX graphs through the Neuron-customized torch-MLIR context.

    Args:
        hooks (FxImporterHooks | None, optional): Hooks for custom import behavior.
            Defaults to ``None``.
        **kwargs: Additional keyword arguments forwarded to ``FxImporter``.

    Note:
        This class is the central extension point for Neuron FX importer
        customizations and installs ``NeuronContextCache``.
    """

    def __init__(self, *, hooks: FxImporterHooks | None = None, **kwargs):
        context = ir.Context()
        torch_d.register_dialect(context)
        super().__init__(context=context, hooks=hooks, **kwargs)

        self._cc = NeuronContextCache(self._c, py_attr_tracker=self._py_attr_tracker)

    @property
    def has_hierarchy(self) -> bool:
        """Report whether any imported node produced hierarchy metadata.

        Returns:
            bool: ``True`` after importing at least one hierarchy-aware node.
        """
        return self._cc.has_hierarchy
