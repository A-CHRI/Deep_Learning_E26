"""Evaluation metrics and command-line evaluation."""

__all__ = ["StyleTransferEvaluator"]


def __getattr__(name):
    if name == "StyleTransferEvaluator":
        from .evaluator import StyleTransferEvaluator

        return StyleTransferEvaluator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
