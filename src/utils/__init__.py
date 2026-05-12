__all__ = ["ThresholdGenerator"]


def __getattr__(name):
    if name == "ThresholdGenerator":
        from .threshold_generator import ThresholdGenerator
        return ThresholdGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
