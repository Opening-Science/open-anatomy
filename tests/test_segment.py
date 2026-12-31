"""Tests for segment.py with stand-ins for TotalSegmentator and nibabel: no model runs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


class FakeTotalSegmentator:
    """Keeps the settings as TotalSegmentator 2.18.0 does, and notes them at each run."""

    def __init__(self) -> None:
        self.config: dict[str, object] = {}
        self.keeps = True
        self.at_run: list[object] = []

    def setup(self) -> None:
        self.config.setdefault("send_usage_stats", True)

    def write(self, key: str, value: object) -> None:
        if self.keeps:
            self.config[key] = value

    def run(self, *_: object, **__: object) -> None:
        self.setup()
        self.at_run.append(self.config["send_usage_stats"])


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTotalSegmentator:
    tool = FakeTotalSegmentator()
    config, api = ModuleType("totalsegmentator.config"), ModuleType("totalsegmentator.python_api")
    vars(config).update(
        setup_totalseg=tool.setup, set_config_key=tool.write, get_config_key=tool.config.get
    )
    vars(api).update(totalsegmentator=tool.run)
    for module in (ModuleType("totalsegmentator"), ModuleType("nibabel"), config, api):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return tool


@pytest.fixture
def segment(
    fake: FakeTotalSegmentator, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    monkeypatch.delitem(sys.modules, "segment", raising=False)
    module = importlib.import_module("segment")
    monkeypatch.delitem(sys.modules, "segment")

    def whole(_: Path) -> np.ndarray:
        return np.ones((2, 2, 2), dtype=bool)

    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "mask", whole)
    return SimpleNamespace(main=module.main)


@pytest.mark.parametrize(("structures", "runs"), [("organs", 1), ("reference", 2)])
def test_usage_statistics_are_off_at_every_run(
    segment: SimpleNamespace,
    fake: FakeTotalSegmentator,
    monkeypatch: pytest.MonkeyPatch,
    structures: str,
    runs: int,
) -> None:
    monkeypatch.setattr(sys, "argv", ["segment.py", "--case", "synthetic", "--set", structures])
    segment.main()
    assert fake.at_run == [False] * runs


def test_statistics_someone_turned_on_are_turned_off(
    segment: SimpleNamespace, fake: FakeTotalSegmentator, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.config["send_usage_stats"] = True
    monkeypatch.setattr(sys, "argv", ["segment.py", "--case", "synthetic"])
    segment.main()
    assert fake.at_run == [False]


def test_nothing_runs_when_they_cannot_be_turned_off(
    segment: SimpleNamespace, fake: FakeTotalSegmentator, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.keeps = False
    monkeypatch.setattr(sys, "argv", ["segment.py", "--case", "synthetic"])
    with pytest.raises(SystemExit, match="could not be turned off"):
        segment.main()
    assert fake.at_run == []
