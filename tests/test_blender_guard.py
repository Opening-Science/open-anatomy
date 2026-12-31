"""Tests for blender.py's guard, which every script that reads a mesh relies on."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import blender


def test_the_guard_passes_its_own_cases() -> None:
    assert blender.guard_check() == []


@pytest.mark.parametrize("change", [str, str.lower, str.upper, str.title])
@pytest.mark.parametrize("folder", ["data/vitronic", "data/real", "Application Support/TwinLLM"])
def test_every_folder_of_real_scans_is_refused_in_any_case(
    folder: str, change: Callable[[str], str]
) -> None:
    for path in (f"{folder}/scan.glb", f"/somewhere/{folder}", rf"C:\x\{folder}\scan.glb"):
        assert blender.personal_paths([change(path)]) == [change(path)]


def test_a_link_into_a_folder_of_real_scans_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "data" / "real"
    real.mkdir(parents=True)
    (tmp_path / "harmless").symlink_to(real, target_is_directory=True)
    link = str(tmp_path / "harmless" / "scan.glb")
    assert blender.personal_paths([link]) == [link]


def test_the_guards_own_cases_catch_a_guard_that_minds_the_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(blender, "PERSONAL", re.compile(blender.PERSONAL.pattern))
    assert len(blender.guard_check()) == 3


def test_every_task_runs_a_script_that_exists() -> None:
    folder = Path(blender.ROOT) / "blender"
    assert [s for s in blender.SCRIPTS.values() if not (folder / s).is_file()] == []


def test_the_self_check_runs_every_script_that_has_one() -> None:
    runner = Path(blender.__file__).read_text()
    scripts = [
        path.name
        for path in sorted((Path(blender.ROOT) / "blender").glob("*.py"))
        if '"--self-check" in' in path.read_text()
    ]
    assert "fit_body.py" in scripts
    assert [s for s in scripts if f'"{s}", ["--self-check"]' not in runner] == []


@pytest.mark.parametrize("option", ["--body", "--ct", "--outline", "--out", "--report"])
def test_fit_body_refuses_real_scans_before_blender_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    def never(*_: object) -> int:
        raise AssertionError("Blender ran")

    def found() -> str:
        return "blender"

    def version(_: str) -> tuple[int, int, int]:
        return (5, 2, 3)

    monkeypatch.setattr(blender, "find_blender", found)
    monkeypatch.setattr(blender, "version", version)
    monkeypatch.setattr(blender, "run", never)
    monkeypatch.setattr(sys, "argv", ["blender.py", "fit-body", option, "data/Vitronic/x.glb"])
    with pytest.raises(SystemExit, match="^2$"):
        blender.main()
    shown = capsys.readouterr().err
    assert "Refused: real people's scans" in shown
    assert "Vitronic" not in shown
