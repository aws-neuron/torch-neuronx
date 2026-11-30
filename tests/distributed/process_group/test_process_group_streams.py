"""Run the process-group stream contracts with two HostCC ranks."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.neuron_test_utils import get_core_start_index

pytestmark = pytest.mark.skipif(
    os.environ.get("TORCH_NEURONX_ENABLE_HOST_CC") != "1",
    reason="Selected by the internal HostCC suite",
)


@pytest.mark.parametrize(
    "test_case",
    [
        "TestNonDefaultStream::test_allreduce_non_default_stream",
        "TestNonDefaultStream::test_broadcast_non_default_stream",
        "TestNonDefaultStream::test_multiple_streams_concurrent",
        "TestBarrier::test_barrier_on_non_default_stream",
    ],
)
def test_process_group_streams(test_case):
    # torchrun supplies ranks; pytest workers alone do not create a process group.
    core_start = get_core_start_index()
    subprocess.run(
        [
            "timeout",
            "--kill-after=30",
            "300",
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-q",
            "--tb=short",
            f"{Path(__file__).with_name('test_process_group_neuron.py')}::{test_case}",
        ],
        env={
            **os.environ,
            "NEURON_RT_VISIBLE_CORES": f"{core_start}-{core_start + 1}",
            "NEURON_RT_NUM_CORES": "1",
        },
        check=True,
    )
