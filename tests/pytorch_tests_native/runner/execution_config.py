"""Execution flags and artifact names for the shared test runner."""

import re

EXECUTION_CONFIG_FLAGS = {"streams": ("1", "0"), "hostcc": ("1", "1")}
OVERLAP_SUFFIX = "-collective-overlap"
CACHE_ENV_DIRS = {
    "TORCH_NEURONX_HLO_CACHE_DIR": "hlo",
    "TORCH_NEURONX_NEFF_CACHE_DIR": "neff",
    "TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR": "local",
    "NKI_TRACE_CACHE_URL": "nki",
    "NKI_COMPILE_CACHE_URL": "nki-compile",
    "NEURON_COMPILE_CACHE_URL": "compiler",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
}


def matrix_label(node: dict) -> str:
    label = node.get("report_label", node["items"][0].replace("/", "-").replace(".py", ""))
    if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError(f"Invalid report label: {label!r}")
    mode = node.get("execution_config")
    if mode is not None and mode not in EXECUTION_CONFIG_FLAGS:
        raise ValueError(f"Unknown execution configuration: {mode}")
    if node.get("shard_id") is not None:
        label += f"-shard{node['shard_id']}"
    return label + (OVERLAP_SUFFIX if mode == "hostcc" else "")
