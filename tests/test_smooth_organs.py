"""Tests for smooth_organs.py on synthetic masks; mesh.py's libraries have stand-ins."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import smooth_organs as so

AFFINE = np.diag([1.5, 1.5, 1.5, 1.0])
SIZE = 60


def ball(radius: float = 12.0, middle: tuple[float, float, float] = (29, 29, 29)) -> so.BoolArray:
    grid = np.stack(np.meshgrid(*[np.arange(SIZE)] * 3, indexing="ij"), -1)
    return np.linalg.norm(grid - np.array(middle), axis=-1) <= radius


def slope() -> so.BoolArray:
    """A block whose top rises by one voxel in ten: it lies almost flat to the voxels."""
    x, y, z = np.meshgrid(*[np.arange(SIZE)] * 3, indexing="ij")
    return (x > 9) & (x < 50) & (y > 9) & (y < 50) & (z > 9) & (z < 25 + x / 10)


def test_the_surface_is_closed_faces_outward_and_holds_the_masks_volume() -> None:
    mask = ball()
    shape = so.smooth_shape(mask, AFFINE, "ball")
    assert so.is_closed(shape.triangles)
    assert shape.volume_ml() == pytest.approx(mask.sum() * 1.5**3 / 1000, rel=so.MAX_VOLUME_ERROR)
    from_middle = shape.vertices - 29 * 1.5
    assert (np.einsum("ij,ij->i", shape.normals(), from_middle) > 0).all()
    assert np.linalg.norm(from_middle, axis=1) == pytest.approx(12 * 1.5, abs=0.5)


def test_the_steps_of_an_almost_flat_side_are_softened() -> None:
    shape = so.smooth_shape(slope(), AFFINE, "slope")
    x, y, z = (shape.vertices / 1.5).T
    top = (x > 18) & (x < 41) & (y > 18) & (y < 41) & (z > 20)
    along, up = x[top] - x[top].mean(), z[top] - z[top].mean()
    rise = float((along * up).sum() / (along * along).sum())
    assert rise == pytest.approx(0.1, abs=0.01)
    # The voxels themselves lie up to about half a voxel off the slope.
    assert np.abs(up - rise * along).max() < 0.25


def test_a_grid_that_joins_two_sheets_is_moved_until_the_surface_is_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tried: list[bool] = []

    def closed_at_the_third(_: so.IntArray) -> bool:
        tried.append(len(tried) == 2)
        return tried[-1]

    monkeypatch.setattr(so, "is_closed", closed_at_the_third)
    so.smooth_shape(ball(), AFFINE, "ball")
    assert tried == [False, False, True]
    monkeypatch.setattr(so, "is_closed", lambda _: False)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    with pytest.raises(ValueError, match="no closed surface"):
        so.smooth_shape(ball(), AFFINE, "ball")


def test_a_hole_and_a_seam_are_not_closed() -> None:
    triangles = so.smooth_shape(ball(), AFFINE, "ball").triangles
    assert not so.is_closed(triangles[1:])
    assert not so.is_closed(np.vstack([triangles, triangles]))
    turned = triangles.copy()
    turned[0] = turned[0, ::-1]
    assert not so.is_closed(turned)


def test_an_organ_that_is_not_whole_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        so.smooth_shape(np.zeros((9, 9, 9), bool), AFFINE, "x")
    with pytest.raises(ValueError, match="the scan cuts it"):
        so.smooth_shape(ball(middle=(29, 29, 5)), AFFINE, "x")
    with pytest.raises(ValueError, match="outside its largest piece"):
        so.smooth_shape(ball(8, (15, 15, 15)) | ball(8, (42, 42, 42)), AFFINE, "x")


def test_a_stray_voxel_is_left_out() -> None:
    mask = ball()
    mask[3, 3, 3] = True
    assert so.smooth_shape(mask, AFFINE, "x").vertices.min() > 10


def test_a_thin_bridge_that_the_smoothing_cuts_is_refused() -> None:
    mask = ball(8, (15, 29, 29)) | ball(8, (43, 29, 29))
    mask[15:44, 29, 29] = True
    with pytest.raises(ValueError, match="no closed surface in one piece"):
        so.smooth_shape(mask, AFFINE, "x")


def test_a_speck_that_the_smoothing_cuts_off_is_left_out() -> None:
    mask = ball(14, (20, 29, 29)) | ball(4, (45, 29, 29))
    mask[20:46, 29, 29] = True
    shape = so.smooth_shape(mask, AFFINE, "x")
    assert 0 < shape.dropped < so.MAX_DROPPED_SHARE
    assert shape.vertices[:, 0].max() < 38 * 1.5  # the speck starts at voxel 41
    assert so.is_closed(shape.triangles)
    assert shape.volume_ml() == pytest.approx(mask.sum() * 1.5**3 / 1000, rel=so.MAX_VOLUME_ERROR)


@pytest.mark.parametrize("thick", [1, 2])
def test_a_thin_sheet_keeps_its_volume(thick: int) -> None:
    mask = np.zeros((SIZE, SIZE, SIZE), bool)
    mask[15:45, 15:45, 29 : 29 + thick] = True
    shape = so.smooth_shape(mask, AFFINE, "x")
    assert shape.volume_ml() == pytest.approx(mask.sum() * 1.5**3 / 1000, rel=so.MAX_VOLUME_ERROR)


def test_a_rod_too_thin_to_keep_is_refused_by_name() -> None:
    mask = np.zeros((SIZE, SIZE, SIZE), bool)
    mask[29, 29, 15:45] = True
    with pytest.raises(ValueError, match="rod: no closed surface in one piece"):
        so.smooth_shape(mask, AFFINE, "rod")


def test_a_hollow_organ_is_one_piece() -> None:
    shape = so.smooth_shape(ball(16) & ~ball(8), AFFINE, "x")
    assert shape.dropped == 0
    from_middle = np.linalg.norm(shape.vertices - 29 * 1.5, axis=1)
    assert from_middle.min() < 14 and from_middle.max() > 22


def test_the_report_sees_a_tip_that_the_smoothing_takes_away() -> None:
    plain, spiked = ball(), ball()
    spiked[29, 29, 41:50] = True  # one voxel thin, nine long
    usual, most = so.distances(so.smooth_shape(plain, AFFINE, "x"), plain, AFFINE)
    assert usual < 1.5 and most < 2
    assert so.distances(so.smooth_shape(spiked, AFFINE, "x"), spiked, AFFINE)[1] > 8


def test_command_line_writes_a_credited_file_and_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("nibabel", "vtk", "vtkmodules", "vtkmodules.util"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    support: Any = ModuleType("vtkmodules.util.numpy_support")
    support.numpy_to_vtk = support.vtk_to_numpy = None
    monkeypatch.setitem(sys.modules, support.__name__, support)
    monkeypatch.delitem(sys.modules, "mesh", raising=False)

    def read(path: Path) -> tuple[so.BoolArray, so.FloatArray]:
        # RAS: the person's right is +x, so the left kidney has the smaller x here.
        mask = ball(6, (15 if "left" in path.name else 44, 29, 29))
        mask[29, 55, 55] = "left" in path.name  # a stray voxel, far away
        return mask, AFFINE

    monkeypatch.setattr(so, "read_mask", read)
    out = tmp_path / "kidneys.glb"
    so.main(["--case", "s0859", "--organs", "kidney_left", "kidney_right", "--out", str(out)])
    data = out.read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + length])
    assert [node["extras"]["name"] for node in gltf["nodes"]] == ["left kidney", "right kidney"]
    left, right = (gltf["accessors"][m["primitives"][0]["attributes"]["POSITION"]]
                   for m in gltf["meshes"])  # fmt: skip
    assert left["min"][0] > 0 > right["max"][0]  # +X is the body's left, in metres
    assert left["max"][0] == pytest.approx((29 / 2 + 6) * 0.0015, abs=0.001)
    assert "s0859" in gltf["asset"]["copyright"] and "CC-BY-4.0" in gltf["asset"]["copyright"]
    report = json.loads(out.with_suffix(".json").read_text())
    assert [organ["name"] for organ in report["organs"]] == ["left kidney", "right kidney"]
    assert report["organs"][0]["volume_ml"] == pytest.approx(
        report["organs"][0]["mask_ml"], abs=0.1
    )
    assert [o["dropped_share"] > 0 for o in report["organs"]] == [True, False]
    assert all(o["border_mm_most"] < 2 for o in report["organs"])
