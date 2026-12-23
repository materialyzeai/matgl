"""Check that dependency imports leave PyTorch's public API unchanged."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.nn.pool.select.base import SelectOutput

from matgl import _compat


def test_tensor_list_schema_unsupported(monkeypatch):
    """Detect incompatible type annotations before any custom operators are registered."""

    def infer_schema(fn, *, mutates_args):
        x = torch.tensor(1)
        assert fn(x) == [x]
        assert not mutates_args
        raise ValueError("Return has unsupported type list[torch.Tensor]")

    monkeypatch.setattr(torch.library, "infer_schema", infer_schema, raising=False)
    with pytest.raises(ImportError, match="tensor list support"):
        _compat.require_tensor_list_schema()


def test_import_keeps_native_torchscript(monkeypatch):
    compiler = object()
    monkeypatch.setattr(torch.jit, "script", compiler, raising=False)
    monkeypatch.setattr(_compat, "import_module", lambda name: pytest.fail("Unexpected import"))
    _compat.prepare_import("example")
    assert torch.jit.script is compiler


@pytest.mark.parametrize("unrelated", [False, True])
def test_temporary_decorator_is_scoped_to_known_objects(monkeypatch, unrelated):
    monkeypatch.delattr(torch.jit, "script", raising=False)

    def import_dependency(name):
        assert torch.jit.script(SelectOutput) is SelectOutput
        if unrelated:
            torch.jit.script(torch.nn.Linear(2, 2))

    monkeypatch.setattr(_compat, "import_module", import_dependency)
    if unrelated:
        with pytest.raises(AttributeError, match="unavailable"):
            _compat.prepare_import("example")
    else:
        _compat.prepare_import("example")
    assert not hasattr(torch.jit, "script")
