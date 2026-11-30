"""Shared fixtures for the flex_attention component tests."""

from unittest.mock import patch

import pytest
import torch

from torch_neuronx.python_ops.nki_kernels import _flex_document_route as route


@pytest.fixture
def disable_flex_attention_device_check():
    with patch("torch.nn.attention.flex_attention._validate_device", lambda *args, **kwargs: None):
        yield


@pytest.fixture(autouse=True)
def _compiled_flex_graphs(request):
    """Keep compiled flex_attention graphs on the lowering passes, except in ``eager_graphs`` tests.

    The backend runs a graph of one flex_attention call on the eager kernels. These tests check
    the passes, so they keep such graphs on them.
    """
    if "eager_graphs" in request.fixturenames:
        yield
        return
    with patch.object(route, "eager_graph", lambda gm: None):
        yield


@pytest.fixture
def eager_graphs():
    """Let the backend run a compiled graph of one flex_attention call on the eager kernels."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()
