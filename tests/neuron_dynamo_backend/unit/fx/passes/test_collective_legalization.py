"""
Unit tests for collective_legalization fx pass.
"""

import inspect
import os
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
from torch.fx import GraphModule, Node
from torch.torch_version import TorchVersion

from torch_neuronx.distributed import mesh_registry
from torch_neuronx.neuron_dynamo_backend.fx.passes import collective_legalization
from torch_neuronx.neuron_dynamo_backend.fx.passes.collective_legalization import (
    CollectiveLegalization,
)

_HAS_PRESERVE_RANK_ORDER = TorchVersion(torch.__version__) >= "2.15.0a0"
_NEEDS_PRESERVE = pytest.mark.skipif(
    not _HAS_PRESERVE_RANK_ORDER, reason="torch 2.15 added preserve_rank_order"
)


def _process_group(group_name):
    return MagicMock(spec=dist.ProcessGroup, group_name=group_name)


class TestGetProcessGroupRanks:
    """Test get_process_group_ranks function"""

    @patch(
        "torch_neuronx.neuron_dynamo_backend.fx.passes.collective_legalization.get_all_replica_groups"
    )
    def test_get_process_group_ranks_uses_registry(self, mock_get_all):
        """Test that _get_process_group_ranks delegates to get_all_replica_groups"""
        mock_get_all.return_value = [[0, 1], [2, 3]]

        result = collective_legalization._get_process_group_ranks("test_group")

        mock_get_all.assert_called_once_with("test_group")
        assert result == [[0, 1], [2, 3]]

    @patch(
        "torch_neuronx.neuron_dynamo_backend.fx.passes.collective_legalization.get_all_replica_groups"
    )
    def test_get_process_group_ranks_unresolved_raises(self, mock_get_all):
        """A failed lookup stops compilation. The world group gives wrong numerics."""
        mock_get_all.side_effect = RuntimeError("unresolved group")

        with pytest.raises(RuntimeError, match="unresolved group"):
            collective_legalization._get_process_group_ranks("invalid_group")


class TestNeuronSpmdDisable:
    """Test TORCH_NEURONX_SPMD_DISABLE env var bypasses the mesh registry."""

    @patch("torch.distributed.get_process_group_ranks", return_value=[0, 1])
    @patch("torch.distributed.get_world_size", return_value=4)
    @patch("torch.distributed.is_initialized", return_value=True)
    @patch("torch.distributed.distributed_c10d._resolve_process_group")
    def test_disable_bypasses_registry(
        self, mock_resolve, mock_is_initialized, mock_world_size, mock_ranks
    ):
        """When TORCH_NEURONX_SPMD_DISABLE is set, get_all_replica_groups falls back to per-rank."""
        from torch_neuronx.distributed.mesh_registry import (
            _MESH_REGISTRY,
            get_all_replica_groups,
        )

        _MESH_REGISTRY["test_pg"] = [[0, 1], [2, 3]]
        try:
            os.environ["TORCH_NEURONX_SPMD_DISABLE"] = "1"
            result = get_all_replica_groups("test_pg")
            assert result == [[0, 1]], f"Expected fallback, got {result}"
            mock_resolve.assert_called_once_with("test_pg")
        finally:
            os.environ.pop("TORCH_NEURONX_SPMD_DISABLE", None)
            _MESH_REGISTRY.pop("test_pg", None)

    def test_registry_used_when_not_disabled(self):
        """When TORCH_NEURONX_SPMD_DISABLE is unset, registry is used."""
        from torch_neuronx.distributed.mesh_registry import (
            _MESH_REGISTRY,
            get_all_replica_groups,
        )

        _MESH_REGISTRY["test_pg2"] = [[0, 1], [2, 3]]
        os.environ.pop("TORCH_NEURONX_SPMD_DISABLE", None)
        try:
            result = get_all_replica_groups("test_pg2")
            assert result == [[0, 1], [2, 3]]
        finally:
            _MESH_REGISTRY.pop("test_pg2", None)


class TestDeviceMeshGroupCapture:
    @pytest.fixture(autouse=True)
    def reset_registry(self):
        mesh_registry.clear_mesh_registry()
        yield
        mesh_registry.clear_mesh_registry()

    def test_init_process_groups_parameters_are_pinned(self):
        # A new upstream parameter must fail here. Then update the wrapper to handle it.
        expected = ["layout", "rank_map", "mesh_dim_names", "backend_override"]
        if _HAS_PRESERVE_RANK_ORDER:
            expected.append("preserve_rank_order")
        params = list(inspect.signature(mesh_registry._original_init_process_groups).parameters)
        assert params == expected
        assert mesh_registry._UNSUPPORTED_INIT_PROCESS_GROUPS_PARAMS == []

    @pytest.mark.parametrize(
        "extra_args,extra_kwargs,preserve_rank_order",
        [
            pytest.param((), {}, False, id="legacy_four_args"),
            pytest.param((False,), {}, False, id="positional_false", marks=_NEEDS_PRESERVE),
            pytest.param((True,), {}, True, id="positional_true", marks=_NEEDS_PRESERVE),
            pytest.param(
                (), {"preserve_rank_order": False}, False, id="keyword_false", marks=_NEEDS_PRESERVE
            ),
            pytest.param(
                (), {"preserve_rank_order": True}, True, id="keyword_true", marks=_NEEDS_PRESERVE
            ),
        ],
    )
    def test_init_process_groups_registers_torch_groups(
        self, extra_args, extra_kwargs, preserve_rank_order
    ):
        from torch.distributed._mesh_layout import _MeshLayout

        layout = _MeshLayout.from_sizes_strides((4, 2))
        # The permuted rank map makes the "tp" ranks unsorted, so the rank order matters.
        rank_map = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])
        mesh_dim_names = ("fsdp", "tp")
        backend_override = ((None, None), (None, None))
        group_names = ["mesh_fsdp", "mesh_tp"]

        with (
            patch.object(
                mesh_registry, "_original_init_process_groups", return_value=group_names
            ) as mock_init,
            patch.object(mesh_registry.logger, "warning") as mock_warning,
        ):
            result = mesh_registry._patched_init_process_groups(
                layout, rank_map, mesh_dim_names, backend_override, *extra_args, **extra_kwargs
            )

        mock_init.assert_called_once()
        signature = mesh_registry._INIT_PROCESS_GROUPS_SIGNATURE
        forwarded = signature.bind(*mock_init.call_args.args, **mock_init.call_args.kwargs)
        expected = signature.bind(
            layout, rank_map, mesh_dim_names, backend_override, *extra_args, **extra_kwargs
        )
        assert forwarded.arguments == expected.arguments
        assert result is group_names
        tp_groups = [[1, 0], [3, 2], [5, 4], [7, 6]]
        if preserve_rank_order:
            expected_registry = {"mesh_fsdp": [[1, 3, 5, 7], [0, 2, 4, 6]], "mesh_tp": tp_groups}
        else:
            # Without preserve_rank_order, the groups and the list of groups are sorted.
            expected_registry = {
                "mesh_fsdp": [[0, 2, 4, 6], [1, 3, 5, 7]],
                "mesh_tp": [[0, 1], [2, 3], [4, 5], [6, 7]],
            }
        assert expected_registry == mesh_registry._MESH_REGISTRY
        mock_warning.assert_not_called()

    def test_init_process_groups_registers_custom_mesh_tensor(self):
        from torch.distributed._mesh_layout import _MeshLayout

        mesh = torch.tensor([[0, 4], [1, 5], [2, 6], [3, 7]])
        layout = _MeshLayout.from_sizes_strides(tuple(mesh.size()), tuple(mesh.stride()))
        backend_override = ((None, None), (None, None))
        with patch.object(
            mesh_registry, "_original_init_process_groups", return_value=["mesh_a", "mesh_b"]
        ):
            mesh_registry._patched_init_process_groups(
                layout, mesh.flatten(), ("a", "b"), backend_override
            )

        assert mesh_registry._MESH_REGISTRY == {
            "mesh_a": [[0, 1, 2, 3], [4, 5, 6, 7]],
            "mesh_b": [[0, 4], [1, 5], [2, 6], [3, 7]],
        }

    def test_unsupported_init_process_groups_params(self):
        def future(layout, rank_map, mesh_dim_names, backend_override, new_option=False):
            pass

        def dropped(layout, mesh_dim_names, backend_override):
            pass

        find = mesh_registry._unsupported_init_process_groups_params
        assert find(inspect.signature(future)) == ["new_option"]
        assert find(inspect.signature(dropped)) == ["(missing) rank_map"]

    def test_init_process_groups_rejects_unknown_parameter(self):
        with (
            patch.object(mesh_registry, "_UNSUPPORTED_INIT_PROCESS_GROUPS_PARAMS", ["new_option"]),
            patch.object(mesh_registry, "_original_init_process_groups") as mock_init,
            pytest.raises(RuntimeError, match="new_option"),
        ):
            mesh_registry._patched_init_process_groups(None, None, None, None)

        mock_init.assert_not_called()


_WORLD_SIZE = 8
_PERMUTED_MESH = [[1, 0], [3, 2], [5, 4], [7, 6]]


def _build_meshes(preserve_rank_order):
    """Return (label, mesh) pairs. The mesh dims cover the cases that set the registered ranks."""
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

    kwargs = {} if preserve_rank_order is None else {"preserve_rank_order": preserve_rank_order}
    meshes = [
        ("init_8", init_device_mesh("cpu", (8,), mesh_dim_names=("w",))),
        ("init_4x2", init_device_mesh("cpu", (4, 2), mesh_dim_names=("dp", "tp"))),
        (
            "custom_strides",
            DeviceMesh(
                "cpu", torch.tensor([[0, 4], [1, 5], [2, 6], [3, 7]]), mesh_dim_names=("a", "b")
            ),
        ),
    ]
    cube = init_device_mesh("cpu", (2, 2, 2), mesh_dim_names=("x", "y", "z"))
    meshes += [("cube", cube), ("flatten_yz", cube["y", "z"]._flatten("yz"))]
    line = init_device_mesh("cpu", (8,), mesh_dim_names=("v",))
    meshes.append(("unflatten_2x4", line._unflatten(0, (2, 4), ("u0", "u1"))))
    permuted = DeviceMesh("cpu", torch.tensor(_PERMUTED_MESH), mesh_dim_names=("p", "q"), **kwargs)
    meshes += [
        ("permuted", permuted),
        ("permuted_flatten", permuted._flatten("pq")),
        (
            "reversed_1d",
            DeviceMesh(
                "cpu", torch.tensor(list(range(7, -1, -1))), mesh_dim_names=("r",), **kwargs
            ),
        ),
    ]
    return meshes


class TestDeviceMeshRegistryMatchesTorchGroups:
    """Build real DeviceMeshes in a fake 8-rank world, one rank at a time.

    For each mesh dim, the registry must hold the same groups on every rank, and these
    groups must be exactly the groups that torch creates on the 8 ranks.
    """

    @pytest.mark.parametrize(
        "preserve_rank_order",
        [
            pytest.param(None, id="default"),
            pytest.param(False, id="preserve_false", marks=_NEEDS_PRESERVE),
            pytest.param(True, id="preserve_true", marks=_NEEDS_PRESERVE),
        ],
    )
    def test_registry_equals_torch_groups(self, preserve_rank_order):
        from torch.distributed.device_mesh import DeviceMesh

        if dist.is_initialized():
            pytest.skip("needs its own fake process-group world")
        try:
            from torch.testing._internal.distributed.fake_pg import FakeStore
        except ImportError:
            pytest.skip("torch has no fake process group")

        real = {}  # (label, dim) -> {rank: ranks of the group that torch created}
        registered = {}  # (label, dim) -> {rank: groups in the registry}
        with (
            patch.object(
                DeviceMesh,
                "_init_process_groups",
                staticmethod(mesh_registry._patched_init_process_groups),
            ),
            patch.object(mesh_registry.logger, "warning") as mock_warning,
        ):
            for rank in range(_WORLD_SIZE):
                mesh_registry.clear_mesh_registry()
                dist.init_process_group(
                    "fake", rank=rank, world_size=_WORLD_SIZE, store=FakeStore()
                )
                try:
                    for label, mesh in _build_meshes(preserve_rank_order):
                        for dim in mesh.mesh_dim_names:
                            group = mesh.get_group(dim)
                            key = (label, dim)
                            real.setdefault(key, {})[rank] = dist.get_process_group_ranks(group)
                            groups = mesh_registry.get_all_replica_groups(group.group_name)
                            registered.setdefault(key, {})[rank] = groups
                finally:
                    dist.destroy_process_group()
                    mesh_registry.clear_mesh_registry()
        mock_warning.assert_not_called()

        for key, per_rank in registered.items():
            rank0_groups = per_rank[0]
            assert all(groups == rank0_groups for groups in per_rank.values()), key
            torch_groups = {tuple(ranks) for ranks in real[key].values()}
            assert sorted(map(tuple, rank0_groups)) == sorted(torch_groups), key
            if not preserve_rank_order:
                # The default table is sorted, as the old wrapper registered it.
                assert rank0_groups == sorted(rank0_groups), key
            for rank, ranks in real[key].items():
                assert rank in ranks and ranks in rank0_groups, (key, rank)
        # The permuted mesh must show the order: torch keeps it only with preserve_rank_order.
        assert real[("permuted", "q")][0] == ([1, 0] if preserve_rank_order else [0, 1])


class TestRawNewGroupCapture:
    """Test raw new_group capture without requiring Neuron hardware."""

    @pytest.fixture(autouse=True)
    def reset_registry(self):
        mesh_registry.clear_mesh_registry()
        yield
        mesh_registry.clear_mesh_registry()

    @patch.object(mesh_registry, "_original_new_group")
    @patch.object(mesh_registry.dist, "get_world_size", return_value=4)
    def test_registers_complete_partition(self, mock_world_size, mock_new_group):
        pg01 = _process_group("pg_01")
        pg23 = _process_group("pg_23")
        mock_new_group.side_effect = [pg01, pg23]

        mesh_registry._patched_new_group(ranks=[0, 1])
        mesh_registry._patched_new_group(ranks=[2, 3])

        expected = [[0, 1], [2, 3]]
        assert mesh_registry.get_all_replica_groups("pg_01") == expected
        assert mesh_registry.get_all_replica_groups("pg_23") == expected

    @patch.object(mesh_registry, "_original_new_group")
    @patch.object(mesh_registry.dist, "get_world_size", return_value=4)
    def test_nonmember_call_still_completes_partition(self, mock_world_size, mock_new_group):
        pg01 = _process_group("pg_01")
        mock_new_group.side_effect = [pg01, mesh_registry.dist.GroupMember.NON_GROUP_MEMBER]

        mesh_registry._patched_new_group(ranks=[0, 1])
        mesh_registry._patched_new_group(ranks=[2, 3])

        assert mesh_registry.get_all_replica_groups("pg_01") == [[0, 1], [2, 3]]

    @patch.object(mesh_registry, "_original_new_group")
    @patch.object(mesh_registry.dist, "get_world_size", return_value=4)
    def test_lone_group_completes_siblings(self, mock_world_size, mock_new_group):
        pg23 = _process_group("pg_23")
        mock_new_group.return_value = pg23
        mesh_registry._patched_new_group(ranks=[2, 3])

        with (
            patch.object(
                mesh_registry.dist.distributed_c10d,
                "_resolve_process_group",
                return_value=pg23,
            ),
            patch.object(mesh_registry.dist, "is_initialized", return_value=True),
            patch.object(mesh_registry.dist, "get_process_group_ranks", return_value=[2, 3]),
        ):
            result = mesh_registry.get_all_replica_groups("pg_23")

        assert result == [[2, 3], [0, 1]]

    @patch.object(mesh_registry, "_original_new_group")
    @patch.object(mesh_registry.dist, "get_world_size", return_value=4)
    def test_incomplete_partition_does_not_poison_later_partition(
        self, mock_world_size, mock_new_group
    ):
        pg_invalid = _process_group("pg_invalid")
        pg01 = _process_group("pg_01")
        pg_overlap = _process_group("pg_overlap")
        pg23 = _process_group("pg_23")
        mock_new_group.side_effect = [pg_invalid, pg_overlap, pg01, pg23]

        mesh_registry._patched_new_group(ranks=[0, 1])
        mesh_registry._patched_new_group(ranks=[1, 2])
        mesh_registry._patched_new_group(ranks=[0, 1])
        mesh_registry._patched_new_group(ranks=[2, 3])

        assert mesh_registry.get_all_replica_groups("pg_01") == [[0, 1], [2, 3]]
        with (
            patch.object(
                mesh_registry.dist.distributed_c10d,
                "_resolve_process_group",
                return_value=pg_invalid,
            ),
            patch.object(mesh_registry.dist, "is_initialized", return_value=True),
            patch.object(mesh_registry.dist, "get_process_group_ranks", return_value=[1, 2]),
        ):
            result = mesh_registry.get_all_replica_groups("pg_invalid")

        assert result == [[1, 2], [0, 3]]

    @pytest.mark.parametrize("member_cell", ["a", "b"])
    def test_interleaved_device_and_cpu_partitions(self, member_cell):
        """vLLM's device/CPU group order closes both independent partitions."""
        nonmember = mesh_registry.dist.GroupMember.NON_GROUP_MEMBER
        if member_cell == "a":
            process_groups = [
                _process_group("device_a"),
                _process_group("cpu_a"),
                nonmember,
                nonmember,
            ]
            local_names = ["device_a", "cpu_a"]
        else:
            process_groups = [
                nonmember,
                nonmember,
                _process_group("device_b"),
                _process_group("cpu_b"),
            ]
            local_names = ["device_b", "cpu_b"]

        with (
            patch.object(mesh_registry, "_original_new_group", side_effect=process_groups),
            patch.object(mesh_registry.dist, "get_world_size", return_value=4),
        ):
            mesh_registry._patched_new_group([0, 1])
            mesh_registry._patched_new_group([0, 1], backend="gloo")
            mesh_registry._patched_new_group([2, 3])
            mesh_registry._patched_new_group([2, 3], backend="gloo")

        expected = [[0, 1], [2, 3]]
        for local_name in local_names:
            assert mesh_registry.get_all_replica_groups(local_name) == expected
        assert mesh_registry._RAW_PENDING == []

    @patch.object(mesh_registry, "_original_new_group")
    @patch.object(mesh_registry.dist, "get_world_size", return_value=4)
    def test_use_local_synchronization_member_only_sequence_completes_siblings(
        self, mock_world_size, mock_new_group
    ):
        """With use_local_synchronization=True a rank only calls new_group for the
        groups it belongs to, so the partition never tiles the world and lookup
        completes the group with sibling groups, as the eager backend does."""
        pg01 = _process_group("pg_01")
        mock_new_group.return_value = pg01

        mesh_registry._patched_new_group(ranks=[0, 1], use_local_synchronization=True)

        # The flag reaches torch unchanged.
        assert mock_new_group.call_args.kwargs["use_local_synchronization"] is True

        with (
            patch.object(
                mesh_registry.dist.distributed_c10d,
                "_resolve_process_group",
                return_value=pg01,
            ),
            patch.object(mesh_registry.dist, "is_initialized", return_value=True),
            patch.object(mesh_registry.dist, "get_process_group_ranks", return_value=[0, 1]),
        ):
            result = mesh_registry.get_all_replica_groups("pg_01")

        assert result == [[0, 1], [2, 3]]

    def test_registry_lookup_returns_defensive_copy(self):
        mesh_registry._register_replica_groups("pg", [[0, 1], [2, 3]])

        result = mesh_registry.get_all_replica_groups("pg")
        result[0].append(99)

        assert mesh_registry.get_all_replica_groups("pg") == [[0, 1], [2, 3]]


def _new_group_positional_args(**overrides):
    """Build a positional arg tuple from torch's ``new_group`` signature.

    Derived rather than hand-written so a torch parameter reorder changes the
    positions under test instead of leaving a stale hardcoded tuple that keeps
    passing while production reads the wrong argument.

    Reads the unpatched function: importing torch_neuronx rebinds
    ``dist.new_group`` to a ``*args, **kwargs`` wrapper whose signature exposes
    no parameter names.
    """
    parameters = inspect.signature(mesh_registry._original_new_group).parameters
    names = list(parameters)
    last = max(names.index(name) for name in overrides)
    return tuple(overrides.get(name, parameters[name].default) for name in names[: last + 1])


class TestCompleteReplicaGroups:
    """The rule must match CreateGlobalReplicaGroups in csrc/distributed/DistributedUtils.h."""

    @pytest.mark.parametrize(
        "local_ranks, world_size, expected",
        [
            ([0, 1], 4, [[0, 1], [2, 3]]),
            ([2, 3], 4, [[2, 3], [0, 1]]),
            ([0, 2], 4, [[0, 2], [1, 3]]),
            ([1, 2], 4, [[1, 2], [0, 3]]),
            ([0], 4, [[0], [1], [2], [3]]),
            ([0, 1, 2, 3], 4, [[0, 1, 2, 3]]),
            ([5, 6], 8, [[5, 6], [0, 1], [2, 3], [4, 7]]),
        ],
    )
    def test_local_group_first_then_others_in_order(self, local_ranks, world_size, expected):
        result = mesh_registry._complete_replica_groups("pg", local_ranks, world_size)

        assert result == expected
        assert sorted(rank for group in result for rank in group) == list(range(world_size))

    def test_world_not_divisible_by_group_size_raises(self):
        with pytest.raises(RuntimeError, match="world size 4 is not divisible by group size 3"):
            mesh_registry._complete_replica_groups("pg", [0, 1, 2], 4)


class TestNormalizeNewGroupRanks:
    """Directly exercise ``_normalize_new_group_ranks`` argument extraction."""

    def test_sort_ranks_resolves_by_name_not_position(self):
        """``sort_ranks`` binds by parameter name, wherever torch places it."""
        args = _new_group_positional_args(ranks=[3, 1, 2], sort_ranks=True)
        result = mesh_registry._normalize_new_group_ranks(args, {}, world_size=4)
        assert result == (1, 2, 3)

    def test_sort_ranks_false_positional_preserves_order(self):
        """``sort_ranks=False`` (positional) keeps the caller's rank order."""
        args = _new_group_positional_args(ranks=[3, 1, 2], sort_ranks=False)
        result = mesh_registry._normalize_new_group_ranks(args, {}, world_size=4)
        assert result == (3, 1, 2)

    def test_positional_sort_ranks_matches_keyword_form(self):
        """The positional and keyword spellings of one call agree.

        A position-based read would diverge from the keyword read as soon as
        torch inserts a parameter ahead of ``sort_ranks``.
        """
        positional = mesh_registry._normalize_new_group_ranks(
            _new_group_positional_args(ranks=[3, 1, 2], sort_ranks=False), {}, world_size=4
        )
        keyword = mesh_registry._normalize_new_group_ranks(
            (), {"ranks": [3, 1, 2], "sort_ranks": False}, world_size=4
        )
        assert positional == keyword == (3, 1, 2)

    def test_sort_ranks_false_keyword_preserves_order(self):
        """``sort_ranks=False`` (keyword) keeps the caller's rank order."""
        result = mesh_registry._normalize_new_group_ranks(
            (), {"ranks": [3, 1, 2], "sort_ranks": False}, world_size=4
        )
        assert result == (3, 1, 2)

    def test_ranks_none_defaults_to_world(self):
        """``ranks=None`` normalizes to the whole world."""
        result = mesh_registry._normalize_new_group_ranks((), {}, world_size=4)
        assert result == (0, 1, 2, 3)


class TestRegisterReplicaGroupsConflict:
    """Cover the conflict-raise in ``_register_replica_groups`` and its callers."""

    @pytest.fixture(autouse=True)
    def reset_registry(self):
        mesh_registry.clear_mesh_registry()
        yield
        mesh_registry.clear_mesh_registry()

    def test_conflicting_registration_raises(self):
        """Re-registering a name with different groups raises RuntimeError."""
        mesh_registry._register_replica_groups("pg", [[0, 1], [2, 3]])
        with pytest.raises(RuntimeError, match="already registered with different"):
            mesh_registry._register_replica_groups("pg", [[0, 2], [1, 3]])

    def test_identical_reregistration_is_idempotent(self):
        """Re-registering the same groups is a no-op, not a raise."""
        mesh_registry._register_replica_groups("pg", [[0, 1], [2, 3]])
        mesh_registry._register_replica_groups("pg", [[0, 1], [2, 3]])
        assert mesh_registry.get_all_replica_groups("pg") == [[0, 1], [2, 3]]

    @patch.object(mesh_registry, "_original_new_group")
    @patch.object(mesh_registry.dist, "get_world_size", return_value=4)
    def test_capture_swallows_conflict_and_keeps_first(self, mock_world_size, mock_new_group):
        """A conflicting capture is swallowed by ``_patched_new_group``; the
        first-registered table survives and the second name goes unregistered."""
        pg01 = _process_group("shared_name")
        pg23 = _process_group("shared_name")
        mock_new_group.side_effect = [pg01, pg23]

        # First partition [[0,1],[2,3]] registers "shared_name" -> that table.
        mesh_registry._patched_new_group(ranks=[0, 1])
        mesh_registry._patched_new_group(ranks=[2, 3])
        assert mesh_registry.get_all_replica_groups("shared_name") == [[0, 1], [2, 3]]

        # A second, differently-shaped partition reusing the same name conflicts;
        # the raise is swallowed and the original table is preserved (not corrupted).
        pg02 = _process_group("shared_name")
        pg13 = _process_group("shared_name")
        mock_new_group.side_effect = [pg02, pg13]
        mesh_registry._patched_new_group(ranks=[0, 2])
        mesh_registry._patched_new_group(ranks=[1, 3])

        assert mesh_registry.get_all_replica_groups("shared_name") == [[0, 1], [2, 3]]


class TestCollectiveLegalization:
    """Test CollectiveLegalization pass"""

    def create_mock_fx_node(self, op_name, args):
        """Helper to create a mock FX node"""
        node = MagicMock(spec=Node)
        node.op = "call_function"
        node.target = op_name
        node.args = args
        return node

    def create_mock_graph_module(self, nodes):
        """Helper to create a mock GraphModule with given nodes"""
        gm = MagicMock(spec=GraphModule)
        gm.graph = MagicMock()
        gm.graph.nodes = nodes
        gm.recompile = MagicMock()
        return gm

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_all_reduce_legalization(self, mock_get_ranks):
        """Test all_reduce operation legalization"""
        mock_get_ranks.return_value = [[0, 1, 2, 3]]

        # Create mock node for all_reduce operation
        node = self.create_mock_fx_node(
            "_c10d_functional.all_reduce.default", ("tensor", "'sum'", "'test_group'")
        )

        gm = self.create_mock_graph_module([node])

        # Apply legalization
        pass_instance = CollectiveLegalization()
        result = pass_instance(gm)

        # Verify the group argument was transformed
        assert node.args[2] == "[[0, 1, 2, 3]]"
        gm.recompile.assert_called_once()
        assert result.modified is True

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_all_gather_legalization(self, mock_get_ranks):
        """Test all_gather_into_tensor operation legalization"""
        mock_get_ranks.return_value = [[0, 2, 4, 6]]

        # Create mock node for all_gather_into_tensor operation
        node = self.create_mock_fx_node(
            "_c10d_functional.all_gather_into_tensor.default",
            ("input_tensor", "output_tensor", "test_group_2"),
        )

        gm = self.create_mock_graph_module([node])

        # Apply legalization
        pass_instance = CollectiveLegalization()
        pass_instance(gm)

        # Verify the group argument was transformed (group_index=2 for all_gather)
        assert node.args[2] == "[[0, 2, 4, 6]]"

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_reduce_scatter_legalization(self, mock_get_ranks):
        """Test reduce_scatter_tensor operation legalization"""
        mock_get_ranks.return_value = [[1, 3, 5, 7]]

        # Create mock node for reduce_scatter_tensor operation
        node = self.create_mock_fx_node(
            "_c10d_functional.reduce_scatter_tensor.default",
            ("input_tensor", "'sum'", "scatter_list", "scatter_group"),
        )

        gm = self.create_mock_graph_module([node])

        # Apply legalization
        pass_instance = CollectiveLegalization()
        pass_instance(gm)

        # Verify the group argument was transformed (group_index=3 for reduce_scatter)
        assert node.args[3] == "[[1, 3, 5, 7]]"

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_all_to_all_legalization(self, mock_get_ranks):
        """Test all_to_all_single operation legalization"""
        mock_get_ranks.return_value = [[0, 1]]

        # Create mock node for all_to_all_single operation
        node = self.create_mock_fx_node(
            "_c10d_functional.all_to_all_single.default",
            ("output", "input", "output_split_sizes", "all_to_all_group"),
        )

        gm = self.create_mock_graph_module([node])

        # Apply legalization
        pass_instance = CollectiveLegalization()
        pass_instance(gm)

        # Verify the group argument was transformed (group_index=3 for all_to_all)
        assert node.args[3] == "[[0, 1]]"

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_broadcast_legalization(self, mock_get_ranks):
        """broadcast legalizes its group arg like any other collective; src is untouched."""
        mock_get_ranks.return_value = [[0, 1], [2, 3]]

        # broadcast(tensor, src, group): group is at index 2, src at index 1
        node = self.create_mock_fx_node(
            "_c10d_functional.broadcast.default", ("tensor", 1, "broadcast_group")
        )

        gm = self.create_mock_graph_module([node])

        pass_instance = CollectiveLegalization()
        result = pass_instance(gm)

        assert node.args[1] == 1  # src unchanged
        assert node.args[2] == "[[0, 1], [2, 3]]"
        gm.recompile.assert_called_once()
        assert result.modified is True

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_shard_dim_alltoall_legalization(self, mock_get_ranks):
        """Test shard_dim_alltoall operation legalization"""
        mock_get_ranks.return_value = [[0, 1]]

        node = self.create_mock_fx_node(
            "_dtensor.shard_dim_alltoall.default",
            ("input_tensor", "gather_dim", "shard_dim", "shard_dim_alltoall_group"),
        )

        gm = self.create_mock_graph_module([node])

        pass_instance = CollectiveLegalization()
        pass_instance(gm)

        assert node.args[3] == "[[0, 1]]"

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_multiple_collective_ops_legalization(self, mock_get_ranks):
        """Test legalization of multiple collective operations"""
        # Mock different return values for different calls
        mock_get_ranks.side_effect = [[[0, 1, 2, 3]], [[0, 1]], [[2, 3]]]

        # Create multiple collective operation nodes
        all_reduce_node = self.create_mock_fx_node(
            "_c10d_functional.all_reduce.default", ("tensor1", "'sum'", "group1")
        )
        all_gather_node = self.create_mock_fx_node(
            "_c10d_functional.all_gather_into_tensor.default", ("tensor2", "output2", "group2")
        )
        reduce_scatter_node = self.create_mock_fx_node(
            "_c10d_functional.reduce_scatter_tensor.default",
            ("tensor3", "'sum'", "scatter_list", "group3"),
        )

        gm = self.create_mock_graph_module([all_reduce_node, all_gather_node, reduce_scatter_node])

        # Apply legalization
        pass_instance = CollectiveLegalization()
        pass_instance(gm)

        # Verify all operations were transformed
        assert all_reduce_node.args[2] == "[[0, 1, 2, 3]]"
        assert all_gather_node.args[2] == "[[0, 1]]"
        assert reduce_scatter_node.args[3] == "[[2, 3]]"

    def test_non_collective_ops_ignored(self):
        """Test that non-collective operations are ignored"""
        # Create mock nodes for non-collective operations
        regular_node = self.create_mock_fx_node("aten.add.default", ("tensor1", "tensor2"))

        function_node = MagicMock()
        function_node.op = "call_method"  # Different op type
        function_node.target = "add"

        gm = self.create_mock_graph_module([regular_node, function_node])

        # Store original args
        original_args = regular_node.args

        # Apply legalization
        pass_instance = CollectiveLegalization()
        result = pass_instance(gm)

        # Verify non-collective nodes weren't modified
        assert regular_node.args == original_args
        assert result.modified is False

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_unknown_collective_op_ignored(self, mock_get_ranks):
        """Test that unknown collective operations are ignored"""
        # Create mock node for unknown collective operation
        node = self.create_mock_fx_node(
            "_c10d_functional.unknown_collective.default", ("tensor", "group")
        )

        gm = self.create_mock_graph_module([node])
        original_args = node.args

        # Apply legalization
        pass_instance = CollectiveLegalization()
        result = pass_instance(gm)

        # Verify unknown operation wasn't modified
        assert node.args == original_args
        mock_get_ranks.assert_not_called()
        assert result.modified is False

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_args_modification_preserves_other_args(self, mock_get_ranks):
        """Test that only the group argument is modified, others preserved"""
        mock_get_ranks.return_value = [[0, 1]]

        # Create node with multiple arguments
        original_args = ("input_tensor", "'sum'", "original_group", "extra_arg")
        node = self.create_mock_fx_node("_c10d_functional.all_reduce.default", original_args)

        gm = self.create_mock_graph_module([node])

        # Apply legalization
        pass_instance = CollectiveLegalization()
        pass_instance(gm)

        # Verify only group argument (index 2) was modified
        assert node.args[0] == "input_tensor"  # Unchanged
        assert node.args[1] == "'sum'"  # Unchanged
        assert node.args[2] == "[[0, 1]]"  # Changed
        assert node.args[3] == "extra_arg"  # Unchanged

    @patch("torch.distributed.is_initialized", return_value=True)
    @patch("torch.distributed.get_world_size", return_value=4)
    @patch.object(collective_legalization, "get_all_replica_groups")
    def test_legalized_group_is_kept(self, mock_get_all, mock_world_size, mock_is_initialized):
        """A second run keeps the replica groups. A replica group list is not a group
        name, so a lookup would fail and fall back to the world group."""
        mock_get_all.side_effect = lambda name: {"tp": [[0, 1], [2, 3]]}[name]
        node = self.create_mock_fx_node(
            "_c10d_functional.all_reduce.default", ("tensor", "'sum'", "tp")
        )
        gm = self.create_mock_graph_module([node])

        assert CollectiveLegalization()(gm).modified
        assert not CollectiveLegalization()(gm).modified
        assert node.args[2] == "[[0, 1], [2, 3]]"
        mock_get_all.assert_called_once_with("tp")


class TestCollectiveTransformsIntegration:
    """Integration tests for collective transforms functionality"""

    def create_mock_fx_node(self, op_name, args):
        """Helper to create a mock FX node"""
        node = MagicMock()
        node.op = "call_function"
        node.target = op_name
        node.args = args
        return node

    def create_mock_graph_module(self, nodes):
        """Helper to create a mock GraphModule with given nodes"""
        gm = MagicMock(spec=GraphModule)
        gm.graph = MagicMock()
        gm.graph.nodes = nodes
        gm.recompile = MagicMock()
        return gm

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_end_to_end_transformation(self, mock_get_ranks):
        """Test complete transformation workflow"""

        # Set up mock to return different ranks for different groups
        def mock_ranks_side_effect(group_name):
            group_mapping = {
                "group_0": [[0, 1, 2, 3]],
                "group_1": [[0, 1]],
                "group_2": [[2, 3]],
            }
            return group_mapping.get(group_name, [[0]])

        mock_get_ranks.side_effect = mock_ranks_side_effect

        # Create a realistic scenario with multiple collective operations
        all_reduce_node = self.create_mock_fx_node(
            "_c10d_functional.all_reduce.default", ("gradients", "'sum'", "group_0")
        )

        all_gather_node = self.create_mock_fx_node(
            "_c10d_functional.all_gather_into_tensor.default",
            ("local_tensor", "gathered_tensor", "group_1"),
        )

        reduce_scatter_node = self.create_mock_fx_node(
            "_c10d_functional.reduce_scatter_tensor.default",
            ("input", "'sum'", "scatter_list", "group_2"),
        )

        # Add some non-collective operations
        regular_node = self.create_mock_fx_node("aten.relu.default", ("input_tensor",))

        gm = self.create_mock_graph_module(
            [regular_node, all_reduce_node, all_gather_node, reduce_scatter_node]
        )

        # Apply transformation
        pass_instance = CollectiveLegalization()
        result = pass_instance(gm)

        # Verify transformations
        assert all_reduce_node.args[2] == "[[0, 1, 2, 3]]"
        assert all_gather_node.args[2] == "[[0, 1]]"
        assert reduce_scatter_node.args[3] == "[[2, 3]]"

        # Verify non-collective operation unchanged
        assert regular_node.args == ("input_tensor",)

        # Verify graph was recompiled
        gm.recompile.assert_called_once()
        assert result.modified is True


class TestCollectiveOpsMapping:
    """Test the collective operations to group index mapping"""

    @patch.object(collective_legalization, "_get_process_group_ranks")
    def test_all_supported_ops_are_legalized(self, mock_get_ranks):
        """Test that all expected collective operations are handled"""
        mock_get_ranks.return_value = [[0, 1]]

        # Test each supported op
        supported_ops = [
            ("_c10d_functional.all_reduce.default", 2),
            ("_c10d_functional.all_reduce_coalesced.default", 2),
            ("_c10d_functional.all_gather_into_tensor.default", 2),
            ("_c10d_functional.all_gather_into_tensor_coalesced.default", 2),
            ("_c10d_functional.reduce_scatter_tensor.default", 3),
            ("_c10d_functional.reduce_scatter_tensor_coalesced.default", 3),
            ("_c10d_functional.all_to_all_single.default", 3),
            ("_dtensor.shard_dim_alltoall.default", 3),
            ("_c10d_functional.broadcast.default", 2),
        ]

        for op_name, group_index in supported_ops:
            args = ["arg"] * (group_index + 1)
            args[group_index] = "test_group"

            node = MagicMock()
            node.op = "call_function"
            node.target = op_name
            node.args = tuple(args)

            gm = MagicMock(spec=GraphModule)
            gm.graph.nodes = [node]

            pass_instance = CollectiveLegalization()
            result = pass_instance(gm)

            assert node.args[group_index] == "[[0, 1]]", f"Failed for {op_name}"
            assert result.modified is True


class TestBroadcastLowering:
    """End-to-end FX -> StableHLO lowering of broadcast.

    Confirms the group arg controls the emitted replica_groups: an
    un-legalized name falls back to the whole world, while a legalized
    subgroup lowers to that subgroup.
    """

    def _broadcast_stablehlo(self, group_str, src, world_size=4):
        import torch.distributed._functional_collectives
        from torch.fx.experimental.proxy_tensor import make_fx

        from torch_neuronx.neuron_dynamo_backend.fx.fx_transform import (
            convert_fx_to_stablehlo,
        )

        def fn(x):
            y = torch.ops._c10d_functional.broadcast.default(x, src, group_str)
            return torch.ops._c10d_functional.wait_tensor.default(y)

        example = torch.randn(8, dtype=torch.float32)
        gm = make_fx(fn, tracing_mode="fake")(example)

        with patch.dict(os.environ, {"WORLD_SIZE": str(world_size)}):
            stablehlo, _, _ = convert_fx_to_stablehlo(gm, [example])
        return stablehlo.operation.get_asm()

    def test_unlegalized_group_raises(self):
        """A raw group name has no brackets, so lowering fails instead of using the world."""
        with pytest.raises(Exception, match="Collective has no replica groups"):
            self._broadcast_stablehlo("1", src=2, world_size=4)

    def test_legalized_subgroup_lowers_to_subgroup(self):
        """The legalized replica_groups string is what reaches the HLO."""
        asm = self._broadcast_stablehlo("[[2, 3]]", src=2, world_size=4)
        assert "stablehlo.collective_broadcast" in asm
        assert "replica_groups = dense<[[2, 3]]>" in asm
