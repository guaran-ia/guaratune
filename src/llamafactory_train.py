"""Launch LlamaFactory with compatibility for Transformers 5 checkpoint wrappers."""

from __future__ import annotations

import sys

from functools import WRAPPER_ASSIGNMENTS, partial, wraps
from typing import Any, Callable


def resolve_checkpoint_module(func: Callable[..., Any], module_type: type) -> Any | None:
    """Find the model layer captured by a bound method or partial callable."""
    if isinstance(func, partial):
        module = getattr(func.func, '__self__', None)
        if module is None:
            module = next(
                (argument for argument in func.args if isinstance(argument, module_type)),
                None,
            )
    else:
        module = getattr(func, '__self__', None)

    return module if isinstance(module, module_type) else None


def patch_gradient_checkpointing() -> None:
    """Patch LlamaFactory's layer lookup for Transformers 5 partial forwards."""
    import torch

    from llamafactory.model.model_utils import checkpointing

    def compatible_factory(gradient_checkpointing_func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(
            gradient_checkpointing_func,
            assigned=WRAPPER_ASSIGNMENTS + ('__self__',),
        )
        def custom_gradient_checkpointing_func(
            func: Callable[..., Any], *args: Any, **kwargs: Any
        ) -> Any:
            module = resolve_checkpoint_module(func, torch.nn.Module)
            if module is None:
                # Unknown callable shapes should still use checkpointing; the
                # ordinary path is correct, though it may checkpoint frozen layers.
                return gradient_checkpointing_func(func, *args, **kwargs)

            has_grad = any(parameter.requires_grad for parameter in module.parameters())
            if has_grad:
                # LlamaFactory's custom wrapper uses reentrant checkpointing by
                # default and requires a floating-point input with gradients.
                for argument in args:
                    if torch.is_tensor(argument) and torch.is_floating_point(argument):
                        argument.requires_grad_(True)
                        break
                return gradient_checkpointing_func(func, *args, **kwargs)

            return func(*args, **kwargs)

        return custom_gradient_checkpointing_func

    checkpointing.get_custom_gradient_checkpointing_func = compatible_factory


def main() -> None:
    """Install the compatibility patch and forward arguments to LlamaFactory."""
    patch_gradient_checkpointing()
    from llamafactory.cli import main as llamafactory_main

    sys.argv[0] = 'llamafactory-cli'
    llamafactory_main()


if __name__ == '__main__':
    main()
