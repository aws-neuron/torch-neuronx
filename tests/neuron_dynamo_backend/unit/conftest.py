"""Shared fixtures for the compile-only unit tests.

PTN no longer maps a compile target to NRT's funtime instance (it owns no
fake-instance code); the compile-only *driver* must set
NEURON_RT_FAKE_INSTANCE_TYPE (and the platform/LNC overrides) so nrt_init runs
device-free. This autouse fixture is that driver for the unit suite — it applies
the same env a production caller (lite/vLLM) would set.
"""

import os

import pytest

from tests.neuron_dynamo_backend.compile_only_utils import compile_only_platform_env


@pytest.fixture(scope="session")
def _compile_debug_dir(tmp_path_factory):
    """One pytest-managed directory for the compilation artifacts of the suite."""
    return tmp_path_factory.mktemp("neuron_debug")


@pytest.fixture(autouse=True)
def _compile_only_platform_env(_compile_debug_dir):
    """Set the compile-only platform env (target/LNC + funtime fake instance)
    for the duration of each test, restoring prior values after.

    The env preserves compilation artifacts, so it also points
    TORCH_NEURONX_DEBUG_DIR at a pytest-managed directory: the artifacts of
    the suite do not stay in the shared default directory. A test that sets
    TORCH_NEURONX_DEBUG_DIR itself still wins.
    """
    env = {"TORCH_NEURONX_DEBUG_DIR": str(_compile_debug_dir), **compile_only_platform_env()}
    prev = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
