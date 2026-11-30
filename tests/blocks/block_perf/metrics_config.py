"""Apply explicit benchmark options and retain environment defaults."""


def configure_metrics(framework=None, concat=None, profile=None):
    import torch_neuronx.metrics as met

    if framework is not None:
        met.set_enabled(framework)
    if concat is not None:
        met.set_concatenation_metrics_enabled(concat)
    if profile is not None:
        met.set_concatenation_profiling_enabled(profile)
    return (
        met.is_enabled()
        or met.get_concatenation_metrics()["enabled"]
        or met.get_concatenation_profiling_status()["enabled"]
    )
