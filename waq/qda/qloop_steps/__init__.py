"""This task's custom steps, registered with QDA's plugin hook."""


def register() -> None:
    """Add the steps `recipe.yaml` may name beside the built-ins."""
    from qda_quant.step import REGISTRY

    REGISTRY.register("gptq_row_scale", "qloop_steps.steps:GPTQRowScale")
