"""Every script that is given a path refuses the folders where real people's scans are kept.

Each script runs as its command line does, in a copy of the repository, with
stand-ins for Blender and the libraries that are not installed. The refusal comes
before anything is read or written, so the stand-ins do no work.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import blender

ROOT = Path(blender.ROOT)
STAND_INS = (
    "anny/__init__", "anny/paths", "bmesh", "mathutils/__init__", "mathutils/bvhtree",
    "mathutils/kdtree", "nibabel", "roma", "torch", "totalsegmentator/__init__",
    "totalsegmentator/config", "totalsegmentator/python_api", "vtk", "vtkmodules/__init__",
    "vtkmodules/util/__init__", "vtkmodules/util/numpy_support",
)  # fmt: skip
STAND_IN = """from unittest.mock import MagicMock
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return MagicMock()
"""
# {real} is a folder of real scans; ../../{real} is a case name that climbs out into it.
COMMANDS = {
    "scripts/segment.py": ["--case ../../{real}/x"],
    "scripts/mesh.py": [
        "--synthetic --case ../../{real}/x",
        "--synthetic --case x --seg-dir {real}/x",
        "--synthetic --case x --out-dir {real}/x",
        "--synthetic --case ../../{real}/x --seg-dir a --out-dir data/work/x",
    ],
    "scripts/fetch.py": ["--case ../../{real}/x"],
    "scripts/bake_anny.py": ["male {real}/x.glb"],
    "scripts/body_measures.py": ["{real}/x.glb", "x.glb --out {real}/x.json"],
    "scripts/scan_damage.py": ["--in {real}/x.glb --out x", "--in x.glb --out {real}/x"],
    "scripts/scan_sheet.py": ["--clean x --damaged {real}/x.glb --body x --out x.png"],
    "scripts/shape_change.py": ["--before {real}/x.glb --after x.glb"],
    "scripts/size_body.py": ["--case ../../{real}/x --sex male"],
    "scripts/smooth_organs.py": [
        "--case ../../{real}/x",
        "--case x --seg-dir {real}/x",
        "--case x --out {real}/x.glb",
    ],
    "scripts/surface_check.py": ["x.glb {real}/x.glb"],
    "scripts/render.py": ["-- --in {real}/x.glb --out x.png", "-- --in x.glb --out {real}/x.png"],
    "blender/assemble.py": ["-- --body x.glb --ct {real}/x.glb"],
    "blender/cleanup_mesh.py": ["-- --in {real}/x.glb --out-dir x", "-- --out-dir={real}/x"],
    "blender/fit_atlas.py": ["-- --atlas x.glb --body {real}/x.glb"],
    "blender/fit_body.py": ["-- --outline {real}/x.glb"],
}
# They take a body's name or none at all, and leave the paths to the scripts above.
NO_PATHS = {"bake_check.py", "licence_check.py", "reference.py"}


@pytest.fixture(scope="module")
def copy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("copy")
    for folder in ("scripts", "blender"):
        shutil.copytree(ROOT / folder, root / folder)
    shutil.copy(ROOT / "sources.json", root)
    for name in STAND_INS:
        path = root / "stand-ins" / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STAND_IN)
    version = "from types import SimpleNamespace\napp = SimpleNamespace(version=(5, 2, 3))\n"
    (root / "stand-ins" / "bpy.py").write_text(STAND_IN + version)
    return root


def start(root: Path, script: str, arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Runs a script of the copy, with no programs to call and no way to the internet."""
    nowhere = {f"{kind}_proxy": "http://127.0.0.1:9" for kind in ("http", "https", "all")}
    env = {**os.environ, **nowhere, "PATH": "", "PYTHONPATH": str(root / "stand-ins")}
    return subprocess.run(
        [sys.executable, script, *arguments],
        cwd=root, env=env, capture_output=True, text=True, timeout=60,
    )  # fmt: skip


def refused(done: subprocess.CompletedProcess[str]) -> bool:
    return done.returncode == 2 and "Refused: real people's scans" in done.stderr


@pytest.mark.parametrize(
    ("script", "command"), [(script, c) for script, all_ in COMMANDS.items() for c in all_]
)
def test_a_folder_of_real_scans_is_refused(copy: Path, script: str, command: str) -> None:
    real = "data/Real/p"
    done = start(copy, script, [part.replace("{real}", real) for part in command.split()])
    assert refused(done), done.stderr
    assert "data/Real" not in done.stderr, "a folder there can carry a name"
    assert not (copy / "data").exists()


@pytest.mark.parametrize("folder", blender.REAL_SCANS)
def test_every_folder_of_real_scans_is_refused(copy: Path, folder: str) -> None:
    assert refused(start(copy, "scripts/segment.py", ["--case", f"../../{folder}/x"]))
    assert refused(start(copy, "blender/fit_body.py", ["--", "--ct", f"{folder}/x.glb"]))


@pytest.mark.parametrize(
    ("script", "arguments", "link"),
    [
        ("scripts/segment.py", ["--case", "s1086"], "data/cases/s1086/ct.nii.gz"),
        ("scripts/mesh.py", ["--case", "s1086"], "data/work/s1086/seg/liver.nii.gz"),
        ("scripts/imaging.py", [], "data/cases/s0903/ct.nii.gz"),
        ("scripts/imaging.py", [], "data/work/s0903"),
        ("scripts/imaging.py", [], "data/work/s0903/seg/liver.nii.gz"),
    ],
)
def test_a_link_to_a_real_scan_is_refused(
    copy: Path, script: str, arguments: list[str], link: str
) -> None:
    try:
        path = copy / link
        path.parent.mkdir(parents=True)
        path.symlink_to(copy / "data" / "real" / "p" / "scan")
        assert refused(start(copy, script, arguments))
    finally:
        shutil.rmtree(copy / "data")


def test_other_paths_are_let_through(copy: Path) -> None:
    done = start(copy, "blender/fit_body.py", ["--", "--ct", "data/work/x.glb"])
    assert "needs --body" in done.stderr
    assert not refused(done)


def test_a_new_script_with_arguments_needs_the_guard() -> None:
    guards = ("refuse_real_scans(", "script_args()")
    unguarded = {
        path.name
        for folder in ("scripts", "blender")
        for path in (ROOT / folder).glob("*.py")
        if any(word in path.read_text() for word in ("add_argument(", "script_args()", "sys.argv"))
        and not any(guard in path.read_text() for guard in guards)
    }
    assert unguarded == NO_PATHS
