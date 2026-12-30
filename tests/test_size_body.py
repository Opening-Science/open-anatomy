"""Tests for size_body.py on synthetic masks and bodies, and for bake_anny.py's size options."""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import importlib
import json
import math
import struct
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import size_body
from size_body import BoolArray, FloatArray, IntArray, Size, around, joint_places, search, surface

BODIES = Path(__file__).resolve().parent.parent / "data" / "bodies"

# The synthetic scan: 3 mm voxels, x to the left and right of 0, z from the floor of the scan.
VOXEL = 3.0
SHAPE = (130, 80, 224)
AFFINE = np.diag([VOXEL, VOXEL, VOXEL, 1.0])
AFFINE[:3, 3] = [-195.0, -120.0, 0.0]
HIP, SHOULDER = 120.0, 590.0
GRID = np.indices(SHAPE).transpose(1, 2, 3, 0) @ AFFINE[:3, :3].T + AFFINE[:3, 3]


def ball(x: float, z: float, radius: float = 24.0) -> BoolArray:
    return np.linalg.norm(GRID - [x, 0.0, z], axis=-1) <= radius


def shaft(x: float, low: float, high: float) -> BoolArray:
    beside = np.hypot(GRID[..., 0] - x, GRID[..., 1]) <= 11
    return beside & (GRID[..., 2] >= low) & (GRID[..., 2] <= high)


def scan(hip: float = HIP, shoulder: float = SHOULDER) -> dict[str, BoolArray]:
    """The masks of a trunk 300 mm wide and 200 mm deep. The femurs leave the scan
    below, as in a scan of the trunk."""
    masks = {"body_trunc": np.hypot(GRID[..., 0] / 150, GRID[..., 1] / 100) <= 1}
    for side, sign in (("left", -1), ("right", 1)):
        masks[f"femur_{side}"] = ball(sign * 90, hip) | shaft(sign * 150, 0, hip)
        masks[f"humerus_{side}"] = ball(sign * 160, shoulder) | shaft(sign * 160, 350, shoulder)
    return masks


@pytest.fixture
def seg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The masks' folder of a case, read without nibabel."""
    folder = tmp_path / "data" / "work" / "synthetic" / "seg"
    put(folder, scan(), monkeypatch)
    monkeypatch.setattr(size_body, "ROOT", tmp_path)
    return folder


def put(folder: Path, masks: dict[str, BoolArray], monkeypatch: pytest.MonkeyPatch) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in masks:
        (folder / f"{name}.nii.gz").touch()

    def read(path: Path) -> tuple[BoolArray, FloatArray]:
        return masks[path.name.removesuffix(".nii.gz")], AFFINE

    monkeypatch.setattr(size_body, "read_mask", read)


def test_surface_is_the_outer_layer_and_marks_the_edge_of_the_scan() -> None:
    mask = np.zeros((6, 7, 8), bool)
    mask[1:4, 2:5, 5:8] = True  # a cube of 27 voxels that touches the scan's top
    found = surface(mask, AFFINE)
    assert len(found.points) == 26
    centre = AFFINE[:3, :3] @ [2, 3, 6] + AFFINE[:3, 3]
    assert not (np.linalg.norm(found.points - centre, axis=1) < 1e-9).any()
    assert found.edge.sum() == 9
    np.testing.assert_allclose(found.points[found.edge][:, 2], 7 * VOXEL)


def test_surface_of_a_mask_that_fills_the_scan_does_not_wrap_around() -> None:
    assert len(surface(np.ones((5, 5, 5), bool), AFFINE).points) == 5**3 - 3**3


def test_ct_measures_are_those_of_the_synthetic_body(seg: Path) -> None:
    got = size_body.measure_ct(seg)
    assert got.rise == pytest.approx(SHOULDER - HIP, abs=2)
    assert got.width == pytest.approx(300, abs=6)
    assert got.depth == pytest.approx(200, abs=6)


@pytest.mark.parametrize(
    ("hip", "shoulder", "bone"), [(12.0, SHOULDER, "femur_left"), (HIP, 658.0, "humerus_left")]
)
def test_a_joint_head_cut_by_the_scan_is_refused(
    seg: Path, monkeypatch: pytest.MonkeyPatch, hip: float, shoulder: float, bone: str
) -> None:
    put(seg, scan(hip, shoulder), monkeypatch)
    with pytest.raises(ValueError, match=f"cuts the head of {bone}"):
        size_body.measure_ct(seg)


@pytest.mark.parametrize("below", [0, 15, 30, 60, 100])  # mm from the head's centre to the top
@pytest.mark.parametrize("bone", ["femur_left", "humerus_right"])
def test_a_scan_that_ends_at_or_below_a_joint_head_is_refused(
    seg: Path, monkeypatch: pytest.MonkeyPatch, bone: str, below: int
) -> None:
    masks = scan()
    centre = SHOULDER if "humerus" in bone else HIP
    kept = masks[bone][..., : int((centre - below) / VOXEL)]
    # The rest of the scan is moved up, so that the bone alone ends at its top.
    masks[bone] = np.concatenate([np.zeros((*SHAPE[:2], SHAPE[2] - kept.shape[2]), bool), kept], 2)
    put(seg, masks, monkeypatch)
    with pytest.raises(ValueError, match=f"cuts the head of {bone}"):
        size_body.measure_ct(seg)


@pytest.mark.parametrize("radius", [19.0, 24.0, 28.0])
def test_whole_heads_of_any_size_are_measured_above_a_cut_shaft(radius: float) -> None:
    for x in (90.0, 160.0):
        bone = surface(ball(x, 300, radius) | shaft(x, 0, 300), AFFINE)
        z = bone.points[:, 2]
        centre = size_body.joint(bone, z >= z.max() - 45, "a bone")
        # A small head's top 45 mm hold some of the shaft, which pulls its centre down.
        np.testing.assert_allclose(centre, [x, 0, 300], atol=4)


def test_one_raised_arm_is_refused(seg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    masks = scan(shoulder=400.0)
    masks["humerus_left"] = ball(-160, 400) | shaft(-160, 400, 640)
    put(seg, masks, monkeypatch)
    with pytest.raises(ValueError, match="shoulders are not level"):
        size_body.measure_ct(seg)


def test_missing_and_empty_masks_are_refused(seg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    put(seg, {**scan(), "humerus_right": np.zeros(SHAPE, bool)}, monkeypatch)
    with pytest.raises(ValueError, match="humerus_right is not in the scan"):
        size_body.measure_ct(seg)
    (seg / "femur_left.nii.gz").unlink()
    with pytest.raises(ValueError, match=r"femur_left\.nii\.gz is missing"):
        size_body.measure_ct(seg)


def test_a_trunk_outline_that_stops_below_the_middle_is_refused(
    seg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    masks = scan()
    masks["body_trunc"] &= GRID[..., 2] < (HIP + SHOULDER) / 2 - 20
    put(seg, masks, monkeypatch)
    with pytest.raises(ValueError, match="only 0 points of the trunk"):
        size_body.measure_ct(seg)


def test_masks_are_read_in_ras_order(tmp_path: Path) -> None:
    nib: Any = pytest.importorskip("nibabel")
    mask = np.zeros((4, 5, 6), np.uint8)
    mask[0, 1, 2] = 1
    affine = np.array([[-2.0, 0, 0, 10], [0, 3, 0, -5], [0, 0, 4, 7], [0, 0, 0, 1]])
    nib.save(nib.Nifti1Image(mask, affine), tmp_path / "m.nii.gz")
    got, ras = size_body.read_mask(tmp_path / "m.nii.gz")
    np.testing.assert_allclose(np.diag(ras), [2, 3, 4, 1])
    np.testing.assert_allclose(surface(got, ras).points, [[10, -2, 15]])


# ANNY's side: a small rigged glTF written by hand.


def tube(x: float, wide: float, deep: float) -> tuple[FloatArray, IntArray]:
    """An upright elliptic tube from 0.8 m to 1.5 m with no vertex in between."""
    turn = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    ring = np.c_[x + wide * np.cos(turn), np.full(400, 0.8), deep * np.sin(turn)]
    here = np.arange(400)
    after = (here + 1) % 400
    sides = np.vstack([np.c_[here, after, here + 400], np.c_[after, after + 400, here + 400]])
    return np.vstack([ring, ring + [0, 0.7, 0]]), sides


def rigged(path: Path) -> None:
    """A trunk 320 mm wide and 220 mm deep that follows the spine, between two arms.
    The hips are 0.9 m up and the shoulders 1.4 m, each a child of the spine at 1 m."""
    names = ["spine", "upperleg01.L", "upperleg01.R", "upperarm01.L", "upperarm01.R"]
    nodes: list[dict[str, Any]] = [
        {"name": "spine", "translation": [0, 1, 0], "children": [1, 2, 3, 4]}
    ]
    for name in names[1:]:
        up = -0.1 if "leg" in name else 0.4
        nodes.append({"name": name, "translation": [0.1 if name[-1] == "L" else -0.1, up, 0]})
    tubes = [tube(0, 0.16, 0.11), tube(0.5, 0.05, 0.05), tube(-0.5, 0.05, 0.05)]
    points = np.vstack([t[0] for t in tubes])
    triangles = np.vstack([t[1] + 800 * k for k, t in enumerate(tubes)])
    count = len(points)
    joints, weights = np.zeros((count, 4), np.uint8), np.zeros((count, 4), np.uint8)
    joints[:, 0] = np.repeat([0, 3, 4], 800)
    weights[:, 0] = 255
    parts = [
        points.astype("<f4").tobytes(), joints.tobytes(), weights.tobytes(),
        triangles.astype("<u2").tobytes(),
    ]  # fmt: skip
    offsets = np.cumsum([0, *map(len, parts)]).tolist()
    gltf = {
        "asset": {"version": "2.0"},
        "nodes": nodes,
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}, "indices": 3}
        ]}],
        "skins": [{"joints": list(range(len(names)))}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5121, "count": count, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5121, "count": count, "type": "VEC4",
             "normalized": True},
            {"bufferView": 3, "componentType": 5123, "count": triangles.size, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": at, "byteLength": len(part)}
            for at, part in zip(offsets, parts, strict=False)
        ],
        "buffers": [{"byteLength": offsets[-1]}],
    }  # fmt: skip
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    blob = b"".join(parts)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob))
        + struct.pack("<I4s", len(text), b"JSON") + text
        + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    )  # fmt: skip


def test_anny_is_measured_at_the_trunk_and_not_across_its_arms(tmp_path: Path) -> None:
    rigged(tmp_path / "body.glb")
    got = size_body.measure_anny(tmp_path / "body.glb")
    assert (got.rise, got.width, got.depth) == pytest.approx((500, 320, 220), abs=0.1)


def test_joint_places_compose_turns_scales_and_shifts() -> None:
    quarter = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    places = joint_places({
        "nodes": [
            {"name": "root", "translation": [0, 1, 0], "rotation": quarter, "children": [1]},
            {"name": "mid", "translation": [1, 0, 0], "scale": [2, 2, 2], "children": [2]},
            {"name": "tip", "translation": [1, 0, 0]},
        ]
    })  # fmt: skip
    np.testing.assert_allclose(places["mid"], [0, 2, 0], atol=1e-12)
    np.testing.assert_allclose(places["tip"], [0, 4, 0], atol=1e-12)


@pytest.mark.parametrize(
    ("name", "measures"),
    [("anny-adult-m", (521.5, 311, 217)), ("anny-adult-f", (470.9, 264, 177))],
)
def test_the_pinned_bodies_keep_their_measures(
    name: str, measures: tuple[float, float, float]
) -> None:
    path = BODIES / f"{name}.rigged.glb"
    if not path.exists():
        pytest.skip("bake it first: scripts/bake_anny.py")
    got = size_body.measure_anny(path)
    assert (got.rise, got.width, got.depth) == pytest.approx(measures, abs=2)


# The search


def plain(weight: float, height: float) -> Size:
    return Size(400 + 200 * height, 200 + 150 * weight + 20 * height, 150 + 100 * weight)


def slanted(weight: float, height: float) -> Size:
    """Weight and height do nearly the same, so the best lies far along a narrow valley."""
    both, apart = weight + height, weight - height
    return Size(400 + 100 * both + 4 * apart, 250 + 60 * both - 3 * apart, 200 + 50 * both)


@pytest.mark.parametrize("body", [plain, slanted])
@pytest.mark.parametrize("size", [(0.35, 0.65), (0.05, 0.95), (0.8, 0.45), (0.0, 1.0)])
def test_search_finds_the_size_a_target_was_made_with(body: Any, size: tuple[float, float]) -> None:
    results = search(body(*size), body)
    assert results[0][1:3] == size
    assert results[0][0] == pytest.approx(0, abs=1e-12)
    assert [r[0] for r in results] == sorted(r[0] for r in results)
    assert len({r[1:3] for r in results}) == len(results)  # no size is baked twice


def test_neighbours_stay_within_annys_range() -> None:
    assert around(0.5) == [0.4, 0.45, 0.5, 0.55, 0.6]
    assert around(1.0) == [0.9, 0.95, 1.0]
    assert around(0.05) == [0.0, 0.05, 0.1, 0.15]


# The command line, with bodies that are measured but never baked


@pytest.fixture
def unbaked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float, float]]:
    asked: list[tuple[str, float, float]] = []

    def bake(sex: str, weight: float, height: float) -> Path:
        asked.append((sex, weight, height))
        return Path(f"{weight}_{height}")

    def measure(path: Path) -> Size:
        weight, height = map(float, path.name.split("_"))
        return Size(270 + 400 * height, 120 + 300 * weight, 20 + 300 * weight)

    monkeypatch.setattr(size_body, "bake", bake)
    monkeypatch.setattr(size_body, "measure_anny", measure)
    return asked


@pytest.mark.usefixtures("seg")
def test_command_line_prints_the_choice_as_json(
    unbaked: list[tuple[str, float, float]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert size_body.main(["--case", "synthetic", "--sex", "female"]) == 0
    out = capsys.readouterr().out
    result = json.loads(out.splitlines()[-1])
    assert (result["weight"], result["height"]) == (0.6, 0.5)
    assert result["ct"]["rise"] == pytest.approx(470, abs=2)
    assert result["atLimit"] == [] and "warning" not in out
    assert {sex for sex, _, _ in unbaked} == {"female"}


@pytest.mark.usefixtures("unbaked")
def test_a_best_size_at_annys_limit_is_reported(
    seg: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    put(seg, scan(shoulder=370.0), monkeypatch)
    assert size_body.main(["--case", "synthetic", "--sex", "male"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out.splitlines()[-1])["atLimit"] == ["height"]
    assert "height is at ANNY's limit" in out


@pytest.mark.usefixtures("seg")
@pytest.mark.parametrize(
    ("case", "code", "said"),
    [("../Vitronic/p1", 2, "Refused"), ("nobody", 1, "run segment.py")],
)
def test_command_line_stops_before_any_bake(
    unbaked: list[tuple[str, float, float]], capsys: pytest.CaptureFixture[str],
    case: str, code: int, said: str,
) -> None:  # fmt: skip
    assert size_body.main(["--case", case, "--sex", "male"]) == code
    assert said in capsys.readouterr().err
    assert unbaked == []


def test_a_body_is_baked_once_and_an_interrupted_bake_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(size_body, "ROOT", tmp_path)
    runs: list[list[str]] = []
    fails = [True]

    def run(command: list[str], check: bool) -> None:
        runs.append(command)
        Path(command[6]).write_bytes(b"half" if fails[0] else b"whole")
        if fails[0]:
            raise KeyboardInterrupt

    monkeypatch.setattr(size_body.subprocess, "run", run)
    with pytest.raises(KeyboardInterrupt):
        size_body.bake("male", 0.3, 0.55)
    fails[0] = False
    path = size_body.bake("male", 0.3, 0.55)
    assert path == size_body.bake("male", 0.3, 0.55)
    assert path.read_bytes() == b"whole" and len(runs) == 2
    assert runs[1][5] == "male" and runs[1][7:] == ["--weight", "0.3", "--height", "0.55"]


# bake_anny.py's options, without ANNY or torch


@pytest.fixture
def bake_anny(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    for name in ("anny", "anny.paths", "roma", "torch"):
        module = ModuleType(name)
        module.__dict__.update(Tensor=object, get_anny_cache_path=lambda: tmp_path / "cache")
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "bake_anny", raising=False)
    module = importlib.import_module("bake_anny")
    monkeypatch.delitem(sys.modules, "bake_anny")
    return module


@pytest.mark.parametrize(
    ("options", "size"),
    [
        ([], {}),
        (["--weight", "0.95", "--height", "0"], {"weight": 0.95, "height": 0.0}),
        (["--height", "1.0"], {"height": 1.0}),
    ],
)
def test_bake_passes_the_size_on(
    bake_anny: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    options: list[str], size: dict[str, float],
) -> None:  # fmt: skip
    asked: list[tuple[str, dict[str, float]]] = []

    def bake(sex: str, size: dict[str, float]) -> bytes:
        asked.append((sex, size))
        return b"body"

    monkeypatch.setattr(bake_anny, "bake", bake)
    out = str(tmp_path / "body.glb")
    # sources.json's made_by lines put the file last, size_body.py puts it first.
    for args in (["male", *options, out], ["male", out, *options]):
        monkeypatch.setattr(sys, "argv", ["bake_anny.py", *args])
        assert bake_anny.main() == 0
    assert asked == [("male", size)] * 2
    assert Path(out).read_bytes() == b"body"


@pytest.mark.parametrize(
    "options", [["--weight", "1.1"], ["--height", "-0.1"], ["--weight", "nan"], ["--weight"]]
)
def test_bake_refuses_a_size_outside_annys_range(
    bake_anny: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    out = tmp_path / "body.glb"
    monkeypatch.setattr(sys, "argv", ["bake_anny.py", "male", str(out), *options])
    with pytest.raises(SystemExit) as stopped:
        bake_anny.main()
    assert stopped.value.code == 2 and not out.exists()
