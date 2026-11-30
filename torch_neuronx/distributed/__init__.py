from . import backend, tensor


def __getattr__(name):
    if name == "TokenSwitchNeuron":
        from . import token_switch

        return getattr(token_switch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
