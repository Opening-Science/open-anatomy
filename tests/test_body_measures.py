"""Tests for body_measures.py on synthetic bodies made of boxes: no scan is read."""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

import body_measures as bm
from blender import REAL_SCANS
from shape_change import Body

BOX = [
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
]  # fmt: skip


def box(low: tuple[float, float, float], high: tuple[float, float, float]) -> Body:
    """A closed box of twelve triangles, in mm."""
    ends = (low, high)
    points = [[ends[i][0], ends[j][1], ends[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    return np.array(points, dtype=np.float64), np.array(BOX, dtype=np.int64)


def standing(
    gap: float = 40.0,
    stature: float = 1700.0,
    width: float = 340.0,
    arms: tuple[int, ...] = (1, -1),
) -> Body:
    """A trunk with a 60 mm arm hanging `gap` mm clear of it on each side."""
    half = width / 2
    parts = [box((-half, 0.0, -100.0), (half, stature, 100.0))]
    for side in arms:
        x = sorted((side * (half + gap), side * (half + gap + 60.0)))
        parts.append(box((x[0], 700.0, -30.0), (x[1], 1300.0, 30.0)))
    offsets = [8 * k for k in range(len(parts))]
    corners = [t + o for (_, t), o in zip(parts, offsets, strict=True)]
    return np.vstack([p for p, _ in parts]), np.vstack(corners)


def write_glb(path: Path, body: Body) -> Path:
    """A plain GLB with one mesh, positions in metres."""
    points = (body[0] / 1000).astype(np.float32).tobytes()
    indices = body[1].astype(np.uint32).tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(body[0]), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": body[1].size, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(points)},
            {"buffer": 0, "byteOffset": len(points), "byteLength": len(indices)},
        ],
        "buffers": [{"byteLength": len(points) + len(indices)}],
    }
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    blob = points + indices
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob))
        + struct.pack("<II", len(text), 0x4E4F534A)
        + text
        + struct.pack("<II", len(blob), 0x004E4942)
        + blob
    )
    return path


def test_a_cut_reaches_across_each_box() -> None:
    cut = bm.level_cut(standing(), 1000.0)
    assert cut.min() == pytest.approx(-270.0)
    assert cut.max() == pytest.approx(270.0)
    assert bm.level_cut(standing(), 1800.0).shape == (0, 2)


def test_a_cut_through_corners_is_not_lost() -> None:
    # Every corner of the lower box's top lies exactly in the plane.
    lower, upper = box((-50, 0, -50), (50, 100, 50)), box((-50, 100, -50), (50, 200, 50))
    body = np.vstack([lower[0], upper[0]]), np.vstack([lower[1], upper[1] + 8])
    cut = bm.level_cut(body, 100.0)
    assert (cut.min(), cut.max()) == (pytest.approx(-50.0), pytest.approx(50.0))


@pytest.mark.parametrize("arms", [(1, -1), (1,), ()])
def test_arms_that_hang_clear_are_left_out(arms: tuple[int, ...]) -> None:
    got = bm.measure(standing(arms=arms))
    assert got["stature"] == pytest.approx(1700.0)
    assert got["hipBreadth"] == pytest.approx(340.0)


def test_an_arm_that_touches_is_counted_in() -> None:
    assert bm.measure(standing(gap=0.0))["hipBreadth"] == pytest.approx(340.0 + 2 * 60.0)


def test_a_body_that_is_not_standing_in_metres_is_refused() -> None:
    points, triangles = standing()
    for wrong in (points[:, [1, 0, 2]], points * 1000, points / 1000):
        with pytest.raises(ValueError, match="standing body"):
            bm.measure((wrong, triangles))


@pytest.mark.parametrize("other", [170.0, 130.0])
def test_a_body_whose_legs_part_at_the_cut_is_refused(other: float) -> None:
    # Two legs 12 mm apart up to 54 % of stature, the trunk above them.
    parts = [
        box((-170.0, 0.0, -80.0), (-6.0, 918.0, 80.0)),
        box((6.0, 0.0, -80.0), (other, 918.0, 80.0)),
        box((-170.0, 918.0, -100.0), (170.0, 1700.0, 100.0)),
    ]
    body = (
        np.vstack([p for p, _ in parts]),
        np.vstack([t + 8 * k for k, (_, t) in enumerate(parts)]),
    )
    with pytest.raises(ValueError, match="legs are apart"):
        bm.measure(body)


def test_a_body_with_nothing_at_the_hips_is_refused() -> None:
    lower, upper = box((-50, 0, -50), (50, 100, 50)), box((-50, 1600, -50), (50, 1700, 50))
    with pytest.raises(ValueError, match="hip height"):
        bm.measure((np.vstack([lower[0], upper[0]]), np.vstack([lower[1], upper[1] + 8])))


def test_repeats_close_together_pass_and_others_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = str(write_glb(tmp_path / "a.glb", standing()))
    near = str(write_glb(tmp_path / "b.glb", standing(stature=1705.0)))
    far = str(write_glb(tmp_path / "c.glb", standing(width=352.0)))
    out = tmp_path / "out.json"
    assert bm.main([first, near, "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["spreadMm"] == {"stature": 5.0, "hipBreadth": 0.0}
    assert report["bodies"][1] == {"file": "b.glb", "mm": {"stature": 1705.0, "hipBreadth": 340.0}}
    assert bm.main([first, near, far]) == 1
    assert "OVER hipBreadth: spread 12.0 mm" in capsys.readouterr().out


def test_one_body_has_no_spread(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out.json"
    assert bm.main([str(write_glb(tmp_path / "a.glb", standing())), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["spreadMm"] is None
    assert "spread" not in capsys.readouterr().out


def test_an_unreadable_file_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "bad.glb").write_bytes(b"no")
    assert bm.main([str(tmp_path / "bad.glb")]) == 2
    assert "cannot be measured" in capsys.readouterr().err


@pytest.mark.parametrize("folder", REAL_SCANS)
def test_real_scans_are_neither_read_nor_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], folder: str
) -> None:
    good = str(write_glb(tmp_path / "a.glb", standing()))
    real = tmp_path / folder
    real.mkdir(parents=True)
    scan = write_glb(real / "scan.glb", standing())
    for args in ([str(scan)], [good, str(scan)], [good, "--out", str(real / "out.json")]):
        with pytest.raises(SystemExit, match="^2$"):
            bm.main(args)
        shown = capsys.readouterr()
        assert "Refused: real people's scans" in shown.err
        assert shown.out == ""
    assert not (real / "out.json").exists()
