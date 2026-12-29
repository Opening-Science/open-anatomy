"""Tests for blender.py's guard, which every script that reads a mesh relies on."""

from __future__ import annotations

import re

import pytest

import blender


def test_the_guard_passes_its_own_cases() -> None:
    assert blender.guard_check() == []


@pytest.mark.parametrize("folder", ["data/vitronic", "data/Vitronic", "DATA/VITRONIC"])
def test_the_folder_of_real_scans_is_refused_in_any_case(folder: str) -> None:
    assert blender.personal_paths([f"{folder}/scan.glb"]) == [f"{folder}/scan.glb"]


def test_the_guards_own_cases_catch_a_guard_that_minds_the_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(blender, "PERSONAL", re.compile(blender.PERSONAL.pattern))
    assert len(blender.guard_check()) == 2
