"""PyTorch feature checks for optional kernels and TorchScript dependencies."""

from __future__ import annotations

import sys
from importlib import import_module
from typing import Any

import torch


def require_tensor_list_schema() -> None:
    """Avoid partially registering Warp operators on unsupported PyTorch builds."""

    def tensor_list(x: torch.Tensor) -> list[torch.Tensor]:
        return [x]

    # PyTorch 2.5 and 2.6 only accept typing.List in custom operator schemas.
    try:
        torch.library.infer_schema(tensor_list, mutates_args=())
    except (AttributeError, ValueError) as exc:
        raise ImportError("These Warp operators require tensor list support in torch.library.") from exc


# PyG 2.8 (pyg-team/pytorch_geometric#10979) and TorchSim 0.6 decorate
# these objects at import time. They also work as ordinary Python objects.
_EAGER_OBJECTS = {
    "torch_geometric.nn.pool.select.base.SelectOutput",
    "torch_geometric.nn.pool.connect.base.ConnectOutput",
    "torch_sim.neighbors.utils.normalize_inputs",
    "torch_sim.math.torch_divmod",
}


def _keep_eager(obj: Any) -> Any:
    """Never silently substitute eager execution for an actual export."""
    if f"{obj.__module__}.{getattr(obj, '__name__', '')}" not in _EAGER_OBJECTS:
        raise AttributeError("torch.jit.script is unavailable in this PyTorch build")
    return obj


def prepare_import(module: str) -> None:
    """Load an affected dependency before its first use on builds without TorchScript."""
    if hasattr(torch.jit, "script") or module in sys.modules:
        return

    # PyTorch 2.16 removed this decorator. Limit the workaround to the import,
    # including when the optional dependency is absent or its import fails.
    jit = vars(torch.jit)
    jit["script"] = _keep_eager
    try:
        import_module(module)
    finally:
        del jit["script"]
