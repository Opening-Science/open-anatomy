"""Tests for scan_sheet.py on a capsule figure: the head is never drawn, a
clean body shows no inside and no gaps, and a hole shows red."""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

import scan_sheet
from scan_damage import Mesh, Settings, damage, read_mesh, write_glb
from scan_sheet import (
    BAND,
    BELOW,
    FORWARD,
    FRONT,
    HOLE,
    LABEL,
    LEGEND,
    NAMES,
    NECK_AT,
    NOTE,
    PAPER,
    UP,
    Image,
    body_box,
    from_below,
    hand_boxes,
    hands,
    neck_height,
    read_rig,
    render,
    sheet,
    whole_body,
    write_text,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_scan_damage import capsule, figure, rigged_glb  # noqa: E402

SIZE = (200, 300)
NECK = NECK_AT * 1.72  # the figure stands on the floor


def headless(body: Mesh) -> Mesh:
    """The figure without its head, which is the only part wholly above 1.51 m."""
    return Mesh(body.points, body.triangles[(body.points[body.triangles][:, :, 1] < 1.51).all(1)])


def test_a_head_never_reaches_the_sheet() -> None:
    # With and without its head, the same eight pictures: in the damaged ones too.
    body, damaged = figure(), damage(figure(), 7, Settings(resample=False))[0]
    whole = sheet(body, damaged, body_height=200, lower_height=100)
    box = body_box(body, NECK)
    for mesh in (body, damaged):
        for view in (FRONT, scan_sheet.BACK):
            assert np.array_equal(
                whole_body(mesh, box, view, SIZE), whole_body(headless(mesh), box, view, SIZE)
            )
        assert np.array_equal(from_below(mesh, box, SIZE), from_below(headless(mesh), box, SIZE))
    assert (whole != PAPER).any()


def test_a_body_that_lost_its_soles_is_cut_no_higher() -> None:
    body = figure()
    corners = body.points[body.triangles]
    footless = Mesh(body.points, body.triangles[(corners[:, :, 1] > 0.3).all(1)])
    used = np.unique(footless.triangles)
    footless = Mesh(body.points[used], np.searchsorted(used, footless.triangles))
    assert footless.points[:, 1].min() > 0.3
    keep = scan_sheet.below_neck(footless, NECK)
    assert footless.points[footless.triangles[keep]][:, :, 1].max() <= NECK
    drawn = sheet(body, footless, body_height=200, lower_height=100)
    assert drawn.shape == sheet(body, body, body_height=200, lower_height=100).shape


@pytest.mark.parametrize("change", ["moved down", "smaller"])
def test_a_body_whose_face_could_come_below_the_cut_is_refused(change: str) -> None:
    body = figure()
    points = body.points - [0, 0.2, 0] if change == "moved down" else body.points * 0.8
    with pytest.raises(ValueError, match="not the clean one in the same place"):
        sheet(body, Mesh(points, body.triangles))


def test_neck_comes_from_the_rig_or_from_the_height(tmp_path: Path) -> None:
    body = figure()
    assert neck_height(None, body) == pytest.approx(NECK, abs=1e-6)
    joint_of = np.where(body.points[:, 1] > 1.5, 1, 0).astype(np.int64)
    rigged_glb(tmp_path / "rig.glb", body, ["spine01", "neck01"], joint_of)
    lowest = body.points[joint_of == 1, 1].min()
    assert neck_height(read_rig(tmp_path / "rig.glb"), body) == pytest.approx(lowest, abs=1e-6)
    write_glb(tmp_path / "plain.glb", body)
    assert read_rig(tmp_path / "plain.glb") is None


def red(image: Image) -> npt.NDArray[np.bool_]:
    """Where an RGB picture shows the inside of the body."""
    return (image == np.array(HOLE, dtype=np.uint8)).all(2)


def test_sheet_has_eight_named_panels_and_says_the_head_is_blanked() -> None:
    body = figure()
    damaged = damage(body, 7, Settings(resample=False))[0]
    image = sheet(body, damaged, body_height=200, lower_height=100)
    head = np.full((34, image.shape[1], 3), PAPER, dtype=np.uint8)
    write_text(head, NOTE, 6, 2)
    write_text(head, LEGEND, 6, 18)
    assert "NO FACE IS RENDERED" in NOTE and np.array_equal(image[:18], head[:18])
    width = (image.shape[1] - 3 * 4) // 4
    for k, name in enumerate(NAMES):
        top = 34 if k < 4 else 34 + LABEL + 200 + 6
        left = (k % 4) * (width + 4)
        label = np.full((LABEL, width, 3), BAND, dtype=np.uint8)
        write_text(label, name, 6, 4)
        assert np.array_equal(image[top : top + LABEL, left : left + width], label), name
    clean_panels = image[34 + LABEL :, : 2 * width + 4]
    damaged_panels = image[34 + LABEL :, 2 * width + 8 :]
    assert not red(clean_panels).any()
    assert not np.array_equal(clean_panels[:, :width], damaged_panels[:, :width])


def test_the_top_row_stops_at_the_neck_and_is_cropped_to_the_body() -> None:
    body = figure()
    low, high = body_box(body, NECK)
    assert high[1] - low[1] == pytest.approx(NECK + scan_sheet.MARGIN_M)
    x = body.points[:, 0]
    assert high[0] - low[0] == pytest.approx(x.max() - x.min() + 2 * scan_sheet.MARGIN_M)
    width = int(np.ceil(200 * (high[0] - low[0]) / (high[1] - low[1])))
    image = whole_body(body, (low, high), FRONT, (width, 200))
    drawn = (image != PAPER).any(2)
    rows, columns = np.flatnonzero(drawn.any(1)), np.flatnonzero(drawn.any(0))
    room = scan_sheet.MARGIN_M * 200 / (high[1] - low[1])  # the margin in pixels
    assert rows.min() <= 1 and rows.max() >= 200 - room - 2  # neck to feet fill the panel
    assert columns.min() <= room + 2 and columns.max() >= width - room - 3  # and arm to arm


def test_a_clean_body_shows_no_inside_and_no_gaps() -> None:
    # Each pixel inside the outline shows the outside of the body: no speck of
    # the far side, and no paper, comes through between the points.
    body = capsule(0.0, 0.0, 0.3, 1.0, 0.2, around=48)
    keep = np.ones(len(body.triangles), dtype=bool)
    image = render(body, keep, FRONT, UP, (0.0, 0.65, 0.5, 1.0), (100, 200))
    assert not red(image).any()
    middle = image[30:170, 30:70]  # well inside the outline
    assert (middle != PAPER).any(2).all() and not red(middle).any()
    figure_body = figure()
    box = body_box(figure_body, NECK)
    for picture in (whole_body(figure_body, box, FRONT, (120, 200)),
                    whole_body(figure_body, box, scan_sheet.BACK, (120, 200)),
                    from_below(figure_body, box, (120, 80))):  # fmt: skip
        assert not red(picture).any()


def test_a_hole_shows_the_inside_in_red() -> None:
    body = capsule(0.0, 0.0, 0.3, 1.0, 0.2, around=48)
    corners = body.points[body.triangles]
    front_gone = ~(
        (corners[:, :, 2] > 0.15).all(1) & (np.abs(corners[:, :, 1] - 0.65) < 0.1).all(1)
    )
    image = render(body, front_gone, FRONT, UP, (0.0, 0.65, 0.5, 1.0), (100, 200))
    assert red(image[95:106, 45:56]).all()  # through the hole, the inside of the back
    whole = render(body, np.ones(len(body.triangles), dtype=bool), FRONT, UP,
                   (0.0, 0.65, 0.5, 1.0), (100, 200))  # fmt: skip
    assert not red(whole).any()


def test_from_below_shows_the_soles_with_the_front_at_the_top() -> None:
    body = figure()
    box = body_box(body, NECK)
    image = from_below(body, box, (120, 80))
    assert (image != PAPER).any()
    # The view is up from the floor, so +Z (the front) is up the picture.
    low, high = box
    tip = render(body, np.ones(len(body.triangles), dtype=bool), BELOW, FORWARD,
                 ((low[0] + high[0]) / 2, float(high[2]), float(high[0] - low[0]), 0.02),
                 (120, 4))  # fmt: skip
    assert (tip == PAPER).all()  # nothing beyond the front edge


def test_hands_come_from_the_rig_or_from_the_ends_of_the_arms(tmp_path: Path) -> None:
    body = figure()
    boxes = hand_boxes(None, body)
    assert len(boxes) == 2 and boxes[0][0][0] < 0 < boxes[1][0][0]
    for low, high in boxes:  # each the lowest part of an arm
        assert low[1] == pytest.approx(0.85 - 0.04 - scan_sheet.PAD_M, abs=0.005)
        assert high[1] - low[1] == pytest.approx(scan_sheet.HAND_M + 2 * scan_sheet.PAD_M, abs=0.01)
    names = ["spine01", "wrist.L", "wrist.R"]
    joint_of = np.where(body.points[:, 1] > 0.95, 0, np.where(body.points[:, 0] > 0.1, 1,
                        np.where(body.points[:, 0] < -0.1, 2, 0))).astype(np.int64)  # fmt: skip
    rigged_glb(tmp_path / "rig.glb", body, names, joint_of)
    rigged = hand_boxes(read_rig(tmp_path / "rig.glb"), body)
    assert len(rigged) == 2 and rigged[0][1][0] < 0 < rigged[1][0][0]
    image = hands(body, rigged, NECK, (120, 80))
    assert (image[:, :60] != PAPER).any() and (image[:, 60:] != PAPER).any()


def test_every_letter_of_the_sheet_is_in_the_font() -> None:
    for text in (NOTE, LEGEND, *NAMES):
        assert set(text) <= set(scan_sheet.FONT)
    assert all(len(rows.split()) == 7 and all(len(r) == 5 for r in rows.split())
               for rows in scan_sheet.FONT.values())  # fmt: skip


def test_command_line_writes_a_colour_png(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scan_sheet, "BODY_HEIGHT", 200)  # a small sheet, to be quick
    monkeypatch.setattr(scan_sheet, "LOWER_HEIGHT", 100)
    body = figure()
    write_glb(tmp_path / "clean.glb", body)
    write_glb(tmp_path / "damaged.glb", damage(body, 7, Settings(resample=False))[0])
    out = tmp_path / "sheets" / "sheet.png"
    pair = ["--clean", str(tmp_path / "clean.glb"), "--damaged", str(tmp_path / "damaged.glb")]
    assert scan_sheet.main([*pair, "--out", str(out)]) == 0
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    expected = sheet(
        read_mesh(tmp_path / "clean.glb"),
        read_mesh(tmp_path / "damaged.glb"),
        body_height=200,
        lower_height=100,
    )
    assert (height, width) == expected.shape[:2]
    assert data[24:26] == b"\x08\x02"  # eight bits, RGB
    at = data.index(b"IDAT")
    rows = zlib.decompress(data[at + 4 : at + 4 + int.from_bytes(data[at - 4 : at], "big")])
    assert rows == b"".join(b"\0" + row.tobytes() for row in expected)


@pytest.mark.parametrize("which", ["--clean", "--damaged", "--body", "--out"])
def test_command_line_refuses_the_folder_of_real_scans(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], which: str
) -> None:
    write_glb(tmp_path / "body.glb", figure())
    paths = dict.fromkeys(["--clean", "--damaged", "--body"], str(tmp_path / "body.glb"))
    paths["--out"] = str(tmp_path / "sheet.png")
    paths[which] = str(tmp_path / "data" / "Vitronic" / "x")
    assert scan_sheet.main([part for pair in paths.items() for part in pair]) == 2
    assert "Refusing real people's scans" in capsys.readouterr().err
    assert not (tmp_path / "sheet.png").exists()


@pytest.mark.parametrize(
    ("body", "said"),
    [("plain", "--body has no rig"), ("tall", "not as tall"), ("text", "cannot be drawn")],
)
def test_a_body_that_cannot_place_the_neck_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], body: str, said: str
) -> None:
    clean = figure()
    write_glb(tmp_path / "clean.glb", clean)
    write_glb(tmp_path / "plain.glb", clean)
    tall = Mesh(clean.points * 1.1, clean.triangles)
    everywhere = np.zeros(len(tall.points), dtype=np.int64)
    rigged_glb(tmp_path / "tall.glb", tall, ["neck01"], everywhere)
    (tmp_path / "text.glb").write_text("not a body")
    pair = ["--clean", str(tmp_path / "clean.glb"), "--damaged", str(tmp_path / "clean.glb")]
    out = tmp_path / "sheet.png"
    assert scan_sheet.main([*pair, "--body", str(tmp_path / f"{body}.glb"), "--out", str(out)]) == 2
    assert said in capsys.readouterr().err
    assert not out.exists()


# The same on an ANNY body, which is synthetic
#
# The ANNY bodies are baked locally into data/bodies and are not in git, so
# this test is skipped where there is none (CI has none). Run it locally after
# any change to the sheet or the damage model.

ANNY_BODY = Path(__file__).resolve().parent.parent / "data" / "bodies" / "anny-adult-f.rigged.glb"


@pytest.mark.skipif(not ANNY_BODY.exists(), reason=f"no baked ANNY body at {ANNY_BODY}")
def test_an_anny_body_is_clean_until_damaged_and_its_holes_show_red() -> None:
    damaged, clean, _, _ = damage(read_mesh(ANNY_BODY), 7)
    rig = read_rig(ANNY_BODY)
    neck = float(clean.points[:, 1].min()) + neck_height(rig, clean)
    box = body_box(clean, neck)
    low, high = box
    size = (int(np.ceil(400 * (high[0] - low[0]) / (high[1] - low[1]))), 400)
    for view in (FRONT, scan_sheet.BACK):
        assert not red(whole_body(clean, box, view, size)).any()
    assert not red(from_below(clean, box, (size[0], 200))).any()
    # The armpits show from the front and the soles from below.
    assert red(whole_body(damaged, box, FRONT, size)).sum() > 50
    assert red(from_below(damaged, box, (size[0], 200))).sum() > 200
    assert len(hand_boxes(rig, clean)) == 2
