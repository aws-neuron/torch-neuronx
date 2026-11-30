#!/usr/bin/env python3
"""
Neuron Metrics Python API

Provides a high-level Python interface for accessing Neuron metrics.

Usage:
    import torch_neuronx.metrics as met

    # Get all metrics report
    print(met.report())

    # Clear all metrics
    met.clear_all()

    # Get specific counter value
    value = met.get_counter_value("CompilationCache.InMemoryHits")

    # Disable metrics collection (for performance-critical code)
    met.set_enabled(False)

    # Check if metrics are enabled
    if met.is_enabled():
        print("Metrics are being collected")

Environment Variables:
    TORCH_NEURONX_METRICS_ENABLED: Set to "1", "true", or "yes" to enable metrics
                                   collection at startup. Default: disabled.
"""

from typing import Any

from torch_neuronx import _C

# =============================================================================
# Runtime metrics control
# =============================================================================


def is_enabled() -> bool:
    """Check whether metrics collection is enabled process-wide.

    Returns:
        bool: ``True`` when metrics are being collected.
    """
    return _C._neuron_metrics_enabled()


def set_enabled(enabled: bool) -> None:
    """Enable or disable framework metrics and concat collection.

    Use set_concatenation_metrics_enabled afterward to override concat collection.
    Profiling remains a separate switch.

    Args:
        enabled (bool): Whether to collect metrics.

    Note:
        Disabled metric-recording calls are no-ops with minimal overhead.
    """
    _C._neuron_set_metrics_enabled(enabled)
    _C._set_concatenation_metrics_enabled(enabled)


# =============================================================================
# Core metric functions - directly call C++ bindings
# =============================================================================


def get_counter_names() -> list[str]:
    """Return framework and concat counter names.

    Returns:
        list[str]: Registered counter names, including counters cleared to zero.
    """
    return _C._neuron_counter_names()


def get_counter_value(name: str) -> int | None:
    """Return the value of a named counter.

    Args:
        name (str): Counter name to query.

    Returns:
        int or None: Counter value, or ``None`` when the counter does not exist.
    """
    return _C._neuron_counter_value(name)


def get_metric_names() -> list[str]:
    """Return sampled-metric names registered in the process-wide arena.

    Returns:
        list[str]: Registered metric names, including metrics whose samples were cleared.
    """
    return _C._neuron_metric_names()


def get_metric_data(name: str) -> dict[str, Any] | None:
    """Return detailed data for a sampled metric.

    Args:
        name (str): Metric name to query.

    Returns:
        dict or None: Dictionary with exactly ``accumulator`` (sum across all samples
            since the last clear), ``total_samples`` (count across all such samples),
            ``repr`` (formatted accumulator), and ``samples`` (bounded circular history
            in chronological order). Each retained sample has exactly ``timestamp_ns``
            and ``value``. Raw accumulator and value units are nanoseconds for time
            metrics, bytes for byte metrics, and metric-defined for generic metrics.
            Timestamps use a steady clock, not wall time, and are not comparable across
            processes. Returns ``None`` when the metric is not registered.
    """
    return _C._neuron_metric_data(name)


def report() -> str:
    """Generate a report of positive counters and sampled metrics with data.

    Returns:
        str: Formatted metrics report.
    """
    return _C._neuron_metrics_report()


def report_filtered(
    counter_names: list[str] | None = None, metric_names: list[str] | None = None
) -> str:
    """Generate a report for selected counters and sampled metrics.

    Args:
        counter_names (list[str], optional): Exact counter names to include. Defaults to
            ``None``, which selects no counters.
        metric_names (list[str], optional): Exact metric names to include. Defaults to
            ``None``, which selects no sampled metrics.

    Returns:
        str: Formatted report containing selected metrics with samples and selected
            counters with positive values.
    """
    return _C._neuron_metrics_report_filtered(counter_names or [], metric_names or [])


def clear_counters() -> None:
    """Clear framework counters, concat counters, and the completed-group size histogram."""
    _C._neuron_clear_counters()
    _C._clear_concatenation_counters()


def clear_metrics() -> None:
    """Clear all sampled metric data from the process-wide metrics arena."""
    _C._neuron_clear_metrics()


def clear_all() -> None:
    """Clear counters, sampled metrics, and group records. Synchronize first."""
    clear_counters()
    clear_metrics()
    _C._clear_concatenation_diagnostics()


def set_concatenation_metrics_enabled(
    enabled: bool, *, max_records: int = _C._CONCAT_RECORD_LIMIT
) -> None:
    """Enable or disable concat collection. Synchronize before a change.

    Collect numeric counters, a completed-group size histogram, and bounded records.
    Records describe groups, fallback visits, and cached group definitions.
    Defaults to TORCH_NEURONX_METRICS_ENABLED. Override with
    TORCH_NEURONX_CONCATENATION_METRICS_ENABLED=0 or 1, or this function.
    This switch does not enable framework metrics or timing collection.
    """
    _C._set_concatenation_metrics_enabled(enabled, max_records)


def get_concatenation_metrics() -> dict[str, Any]:
    """Return the enable flag, counters, completed-group size histogram, and dropped definitions.

    Histogram bins 1 through 64 contain exact sizes. The >64 bin contains larger groups.
    Synchronize first for a consistent completed-work snapshot.
    """
    return _C._get_concatenation_metrics()


def get_concatenation_group_metrics() -> dict[str, Any]:
    """Return group records, buffer fallback records, and the dropped record count.

    Synchronize first to observe completed work. This function does not synchronize.
    Each group ID identifies one instance. The operation count includes repeated operations.
    Buffer fallback records describe visits, which can include the same operations again.
    Reason codes become strings during this call. Existing diagnostics provide operation names.
    """
    return _C._get_concatenation_group_metrics()


def set_concatenation_profiling_enabled(
    enabled: bool,
    *,
    max_samples: int = _C._CONCAT_SAMPLE_LIMIT,
    max_types: int = _C._CONCAT_PROFILE_TYPE_LIMIT,
) -> None:
    """Set bounded concat timing collection. Synchronize before a change.

    This switch is independent of concat collection and framework metrics.
    Per-type histories retain the most recent max_samples entries for at most max_types types.
    Global timing and size histories retain at most 1024 entries each.
    Sample limit changes retain the newest samples. A smaller type limit keeps names
    in lexical order and adds removed invocations to dropped_types.
    """
    _C._set_concatenation_profiling_enabled(enabled, max_samples, max_types)


def get_concatenation_profiling_status() -> dict[str, int]:
    """Return profile limits, the retained type count, and the dropped type-event count."""
    return _C._get_concatenation_profiling_status()


# =============================================================================
# Structured metrics access
# =============================================================================


def get_metrics_dict(prefix: str | None = None) -> dict[str, Any]:
    """Return counters and sampled metrics as a structured dictionary.

    Args:
        prefix (str, optional): Name substring to include. Defaults to ``None`` for all names.

    Returns:
        dict[str, Any]: Counter integers and metric dictionaries containing ``accumulator``,
            ``total_samples``, and ``formatted`` fields.
    """
    result = {}
    for name in _C._neuron_counter_names():
        if prefix is None or prefix in name:
            result[name] = _C._neuron_counter_value(name)
    for name in get_metric_names():
        if prefix is None or prefix in name:
            data = get_metric_data(name)
            if data:
                result[name] = {
                    "accumulator": data["accumulator"],
                    "total_samples": data["total_samples"],
                    "formatted": data["repr"],
                }
    return result
