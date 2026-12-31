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
    NOTE,
    PAPER,
    UP,
    Image,
    Rig,
    body_box,
    from_below,
    hands,
    read_rig,
    render,
    sheet,
    whole_body,
    write_text,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_scan_damage import capsule, figure, rigged_glb  # noqa: E402

SIZE = (200, 300)


def rig_of(body: Mesh, names: tuple[str, ...] = ("spine01", "wrist.L", "wrist.R", "neck01")) -> Rig:
    """A rig for the figure: hands at the ends of the arms, the neck from 1.41 m up."""
    x, y = body.points[:, 0], body.points[:, 1]
    hand = (np.abs(x) > 0.16) & (y < 0.95)
    follows = np.select([y > 1.41, hand & (x > 0), hand], [3, 1, 2], 0).astype(np.int64)
    head = np.array([n.startswith(scan_sheet.HEAD_JOINTS) for n in names])
    return Rig(body.points, body.triangles, list(names), head, follows)


NECK = rig_of(figure()).cut()


def headless(body: Mesh) -> Mesh:
    """The figure without its head, which is the only part wholly above 1.51 m."""
    return Mesh(body.points, body.triangles[(body.points[body.triangles][:, :, 1] < 1.51).all(1)])


def small_sheet(clean: Mesh, damaged: Mesh, rig: Rig) -> Image:
    return sheet(clean, damaged, rig, body_height=200, lower_height=100)


@pytest.fixture(scope="module")
def damaged() -> Mesh:
    """The figure as the scanner would give it."""
    return damage(figure(), 7, Settings(resample=False))[0]


def test_a_head_never_reaches_the_sheet(damaged: Mesh) -> None:
    # With and without its head, the figure gives the same pictures.
    body = figure()
    box = body_box(body, NECK)
    for mesh in (body, damaged):
        for view in (FRONT, scan_sheet.BACK):
            assert np.array_equal(
                whole_body(mesh, box, view, SIZE), whole_body(headless(mesh), box, view, SIZE)
            )
        assert np.array_equal(from_below(mesh, box, SIZE), from_below(headless(mesh), box, SIZE))


def test_a_body_that_lost_its_soles_is_cut_no_higher() -> None:
    body = figure()
    corners = body.points[body.triangles]
    footless = body.triangles[(corners[:, :, 1] > 0.3).all(1)]
    used = np.unique(footless)
    left = Mesh(body.points[used], np.searchsorted(used, footless))
    assert scan_sheet.check_no_face(body, left, rig_of(body)) == NECK
    drawn = left.triangles[scan_sheet.below_neck(left, NECK)]
    assert left.points[drawn][:, :, 1].max() <= NECK


def lowered_with(extra: list[float]) -> Mesh:
    """The figure 25 cm lower, with one loose vertex more."""
    body = figure()
    return Mesh(np.vstack([body.points - [0, 0.25, 0], [extra]]), body.triangles)


def turned(body: Mesh) -> Mesh:
    """Upside down in the same box."""
    points = body.points * [1, -1, -1]
    points[:, 1] += np.ptp(points[:, 1])
    return Mesh(points, body.triangles)


def short_necked(body: Mesh) -> Mesh:
    """As tall as before, with a small child's proportions: the neck at 72%."""
    y, top = body.points[:, 1], float(body.points[:, 1].max())
    points = body.points.copy()
    low, share = y < NECK, 0.72 * top / NECK
    points[:, 1] = np.where(low, y * share, top - (top - y) * 0.28 * top / (top - NECK))
    return Mesh(points, body.triangles)


BODY = figure()
OTHER_DAMAGED = {
    "moved down": lowered_with([0.0, 0.0, 0.0]),
    "moved down, a vertex at the old top": lowered_with([0.0, 1.72, 0.0]),
    "moved down, a vertex without a place": lowered_with([np.nan] * 3),
    "smaller": Mesh(BODY.points * 0.8, BODY.triangles),
    "upside down": turned(BODY),
    "a lower neck": short_necked(BODY),
}


@pytest.mark.parametrize("name", OTHER_DAMAGED)
def test_a_damaged_body_that_could_show_a_face_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="same place|without a place"):
        sheet(BODY, OTHER_DAMAGED[name], rig_of(BODY))


@pytest.mark.parametrize("name", OTHER_DAMAGED)
def test_a_pair_that_is_not_the_rigged_body_is_refused(name: str) -> None:
    other = OTHER_DAMAGED[name]
    with pytest.raises(ValueError, match="same place|without a place"):
        sheet(other, other, rig_of(BODY))


def test_a_rig_that_shows_no_neck_is_refused() -> None:
    headless_rig = rig_of(BODY, ("spine01", "wrist.L", "wrist.R", "spine02"))
    with pytest.raises(ValueError, match="no vertex that follows a head or neck joint"):
        sheet(BODY, BODY, headless_rig)
    lost = rig_of(BODY)
    lost.points = lost.points.copy()
    lost.points[0] = np.nan
    with pytest.raises(ValueError, match="--body has a vertex without a place"):
        sheet(BODY, BODY, lost)


@pytest.mark.parametrize("pose", ["arms up", "lying"])
def test_the_cut_follows_the_neck_in_any_pose(pose: str) -> None:
    # A share of the height would show the head: the arms reach above it, or it lies low.
    rig = rig_of(BODY)
    points = BODY.points.copy()
    if pose == "arms up":
        arm = np.abs(points[:, 0]) > 0.16
        arm &= points[:, 1] > 0.8
        points[arm, 1] = 2.88 - points[arm, 1]
    else:
        points = points[:, [0, 2, 1]] * [1, 1, -1]
    posed = Mesh(points, BODY.triangles)
    rig.points = points
    keep = scan_sheet.below_neck(posed, scan_sheet.check_no_face(posed, posed, rig))
    head = BODY.points[BODY.triangles][:, :, 1].min(1) > 1.51
    assert keep.any() and not (keep & head).any()


def test_a_rig_is_read_with_the_joints_below_its_head(tmp_path: Path) -> None:
    body = figure()
    joint_of = np.where(body.points[:, 1] > 1.6, 2, np.where(body.points[:, 1] > 1.5, 1, 0))
    path = tmp_path / "rig.glb"
    rigged_glb(path, body, ["spine01", "head", "jaw"], joint_of.astype(np.int64))
    rig = read_rig(path)
    assert rig.above.tolist() == [False, True, False]
    assert rig.cut() == pytest.approx(body.points[joint_of == 1, 1].min(), abs=1e-6)
    assert np.array_equal(rig.triangles, body.triangles)
    # The same file with the jaw hung below the head.
    data = path.read_bytes()
    old, new = (
        b'{"name": "head"}, {"name": "jaw"}',
        b'{"name":"head","children":[3]},{"name":"jaw"}',
    )
    size = int.from_bytes(data[12:16], "little")
    text = data[20 : 20 + size].rstrip()
    assert text.count(old) == 1
    text = text.replace(old, new)
    text += b" " * (-len(text) % 4)
    total = len(data) - size + len(text)
    path.write_bytes(
        data[:8] + total.to_bytes(4, "little") + len(text).to_bytes(4, "little")
        + data[16:20] + text + data[20 + size :]
    )  # fmt: skip
    assert read_rig(path).above.tolist() == [False, True, True]


def red(image: Image) -> npt.NDArray[np.bool_]:
    """Where an RGB picture shows the inside of the body."""
    return (image == np.array(HOLE, dtype=np.uint8)).all(2)


def test_sheet_has_eight_named_panels_and_says_the_head_is_blanked(damaged: Mesh) -> None:
    body = figure()
    image = small_sheet(body, damaged, rig_of(body))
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


def test_the_hands_are_the_rig_s_and_both_are_drawn() -> None:
    boxes = rig_of(BODY).hands()
    assert len(boxes) == 2 and boxes[0][1][0] < 0 < boxes[1][0][0]
    for low, high in boxes:
        assert low[1] == pytest.approx(0.81 - scan_sheet.PAD_M) and high[1] < 0.95 + 0.02
    image = hands(BODY, boxes, NECK, (120, 80))
    assert (image[:, :60] != PAPER).any() and (image[:, 60:] != PAPER).any()
    with pytest.raises(ValueError, match="hand"):
        rig_of(BODY, ("spine01", "wrist.L", "spine02", "neck01")).hands()


def test_every_letter_of_the_sheet_is_in_the_font() -> None:
    for text in (NOTE, LEGEND, *NAMES):
        assert set(text) <= set(scan_sheet.FONT)
    assert all(len(rows.split()) == 7 and all(len(r) == 5 for r in rows.split())
               for rows in scan_sheet.FONT.values())  # fmt: skip


def write_rig(path: Path, body: Mesh) -> None:
    rig = rig_of(body)
    rigged_glb(path, body, rig.names, rig.strongest)


def test_command_line_writes_a_colour_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: Mesh
) -> None:
    monkeypatch.setattr(scan_sheet, "BODY_HEIGHT", 200)  # a small sheet, to be quick
    monkeypatch.setattr(scan_sheet, "LOWER_HEIGHT", 100)
    body = figure()
    write_glb(tmp_path / "clean.glb", body)
    write_glb(tmp_path / "damaged.glb", damaged)
    out = tmp_path / "sheets" / "sheet.png"
    write_rig(tmp_path / "rig.glb", body)
    pair = ["--clean", str(tmp_path / "clean.glb"), "--damaged", str(tmp_path / "damaged.glb")]
    assert scan_sheet.main([*pair, "--body", str(tmp_path / "rig.glb"), "--out", str(out)]) == 0
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    expected = small_sheet(
        read_mesh(tmp_path / "clean.glb"),
        read_mesh(tmp_path / "damaged.glb"),
        read_rig(tmp_path / "rig.glb"),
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
    with pytest.raises(SystemExit, match="^2$"):
        scan_sheet.main([part for pair in paths.items() for part in pair])
    assert "Refused: real people's scans" in capsys.readouterr().err
    assert not (tmp_path / "sheet.png").exists()


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ("plain", "--body has no rig"),
        ("tall", "not --body in the same place"),
        ("text", "cannot be drawn"),
    ],
)
def test_a_body_that_cannot_place_the_neck_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], body: str, said: str
) -> None:
    clean = figure()
    write_glb(tmp_path / "clean.glb", clean)
    write_glb(tmp_path / "plain.glb", clean)
    tall = Mesh(clean.points * 1.1, clean.triangles)
    write_rig(tmp_path / "tall.glb", tall)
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
    box = body_box(clean, scan_sheet.check_no_face(clean, damaged, rig))
    low, high = box
    size = (int(np.ceil(400 * (high[0] - low[0]) / (high[1] - low[1]))), 400)
    for view in (FRONT, scan_sheet.BACK):
        assert not red(whole_body(clean, box, view, size)).any()
    assert not red(from_below(clean, box, (size[0], 200))).any()
    # The armpits show from the front and the soles from below.
    assert red(whole_body(damaged, box, FRONT, size)).sum() > 50
    assert red(from_below(damaged, box, (size[0], 200))).sum() > 200
    assert len(rig.hands()) == 2
