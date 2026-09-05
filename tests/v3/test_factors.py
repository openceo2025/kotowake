from __future__ import annotations

import importlib
from dataclasses import FrozenInstanceError

import pytest

from kotowake.v3.core.factors import FactorMode, FactorOrigin
from kotowake.v3.core.types import SourceId, SymbolId


def test_factor_modes_are_fixed_and_factor_origin_is_frozen() -> None:
    origin = FactorOrigin(SourceId("source.one"), FactorMode.OBSERVATIONAL, "group.one")

    assert {mode.name for mode in FactorMode} == {
        "DEDUCTIVE",
        "OBSERVATIONAL",
        "PROBABILISTIC",
        "ABDUCTIVE",
    }
    with pytest.raises(FrozenInstanceError):
        origin.dependence_group = "group.two"  # type: ignore[misc]


@pytest.mark.parametrize("group", ["", " ", " group", "group ", "\tgroup", None])
def test_factor_origin_rejects_blank_untrimmed_or_non_string_dependence_group(group: object) -> None:
    expected = TypeError if not isinstance(group, str) else ValueError

    with pytest.raises(expected):
        FactorOrigin(SourceId("source.one"), FactorMode.DEDUCTIVE, group)  # type: ignore[arg-type]


def test_factor_origin_rejects_wrong_source_or_mode_wrapper() -> None:
    with pytest.raises(TypeError):
        FactorOrigin(SymbolId("source.one"), FactorMode.DEDUCTIVE, "group.one")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FactorOrigin(SourceId("source.one"), "deductive", "group.one")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "module_name",
    [
        "kotowake.v3",
        "kotowake.v3.core",
        "kotowake.v3.core.types",
        "kotowake.v3.core.evidence",
        "kotowake.v3.core.factors",
    ],
)
def test_m0_modules_import_without_optional_runtime_dependencies(module_name: str) -> None:
    module = importlib.import_module(module_name)

    assert module is not None
