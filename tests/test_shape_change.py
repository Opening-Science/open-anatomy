"""Tests for shape_change.py on synthetic bodies made of tubes: no scan is read."""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

import shape_change as sc
from shape_change import Body, Points, closest_on_triangles, distance_to_surface, regions

STATURE = 1700.0


@pytest.fixture(autouse=True)
def fewer_points(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tubes are plain shapes: a tenth of the points measures them as well."""
    monkeypatch.setattr(sc, "SAMPLES", 20_000)


def tube(cx: float, rx: float, rz: float, y0: float, y1: float, around: int, rings: int) -> Body:
    """A closed elliptic tube standing along +Y, in mm, with fan caps."""
    theta = 2 * math.pi * np.arange(around) / around
    ring = np.stack([cx + rx * np.cos(theta), np.zeros(around), rz * np.sin(theta)], 1)
    side = [ring + [0.0, y, 0.0] for y in np.linspace(y0, y1, rings)]
    points = np.vstack([*side, [[cx, y0, 0.0], [cx, y1, 0.0]]])
    triangles: list[list[int]] = []
    for r in range(rings - 1):
        for k in range(around):
            a, b = r * around + k, r * around + (k + 1) % around
            triangles += [[a, b, b + around], [a, b + around, a + around]]
    bottom, top, last = rings * around, rings * around + 1, (rings - 1) * around
    for k in range(around):
        triangles += [[bottom, (k + 1) % around, k], [top, last + k, last + (k + 1) % around]]
    return points, np.array(triangles, dtype=np.int64)


def join(*bodies: Body) -> Body:
    offsets = np.cumsum([0, *(len(p) for p, _ in bodies[:-1])])
    corners = [t + o for (_, t), o in zip(bodies, offsets, strict=True)]
    return np.vstack([p for p, _ in bodies]), np.vstack(corners)


def standing_body(grow: float = 0.0, arms: tuple[int, ...] = (1, -1)) -> Body:
    """A trunk 300 mm wide and 200 mm deep, 1700 mm tall, with an arm of 60 mm
    hanging 40 mm clear of it on each side. `grow` widens every tube."""
    trunk = tube(0.0, 150.0 + grow, 100.0 + grow, 0.0, STATURE, 96, 35)
    hanging = [tube(s * 220.0, 30.0 + grow, 30.0 + grow, 700.0, 1300.0, 24, 13) for s in arms]
    return join(trunk, *hanging)


def brute_force(points: Points, body: Body) -> Points:
    """The distance to every triangle in turn."""
    best = np.full(len(points), np.inf)
    for tri in body[0][body[1]]:
        a, b, c = (np.broadcast_to(corner, points.shape) for corner in tri)
        q = closest_on_triangles(points, a, b, c)
        best = np.minimum(best, np.linalg.norm(points - q, axis=1))
    return best


def test_regions_split_the_body() -> None:
    points, _ = standing_body()
    masks = regions(points)
    h = points[:, 1] / STATURE
    arm = np.abs(points[:, 0]) > 160
    np.testing.assert_array_equal(masks["head"], h > sc.HEAD_ABOVE)
    np.testing.assert_array_equal(masks["feet"], h < sc.FEET_BELOW)
    np.testing.assert_array_equal(masks["hands"], arm & (h > 0.3) & (h < 0.5))
    np.testing.assert_array_equal(masks["trunk"], ~(masks["head"] | masks["feet"] | masks["hands"]))
    # The head tube is 100 mm deep each way about z = 0, and +Z is the front.
    front = points[:, 2] > sc.FACE_FRONT * 100.0
    np.testing.assert_array_equal(masks["face"], masks["head"] & (h < sc.FACE_BELOW) & front)
    assert all(mask.any() for mask in masks.values())


def test_a_body_that_is_not_standing_in_metres_is_refused() -> None:
    points, _ = standing_body()
    for wrong in (points[:, [1, 0, 2]], points * 1000, points / 1000):
        with pytest.raises(ValueError, match="standing body"):
            regions(wrong)


@pytest.mark.parametrize(
    ("point", "closest"),
    [
        ((0.2, 0.2, 5.0), (0.2, 0.2, 0.0)),  # over the face
        ((-1.0, -1.0, 0.0), (0.0, 0.0, 0.0)),  # beyond corner a
        ((2.0, -1.0, 1.0), (1.0, 0.0, 0.0)),  # beyond corner b
        ((-1.0, 2.0, -1.0), (0.0, 1.0, 0.0)),  # beyond corner c
        ((0.5, -1.0, 0.0), (0.5, 0.0, 0.0)),  # beside edge ab
        ((-1.0, 0.5, 0.0), (0.0, 0.5, 0.0)),  # beside edge ac
        ((1.0, 1.0, 0.0), (0.5, 0.5, 0.0)),  # beside edge bc
    ],
)
def test_the_closest_point_in_each_part_of_the_plane(
    point: tuple[float, float, float], closest: tuple[float, float, float]
) -> None:
    a, b, c = (np.array([p]) for p in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    np.testing.assert_allclose(
        closest_on_triangles(np.array([point]), a, b, c)[0], closest, atol=1e-12
    )


def test_the_closest_point_beats_dense_sampling() -> None:
    rng = np.random.default_rng(1)
    a, b, c = (rng.normal(size=(100, 3)) for _ in range(3))
    p = rng.normal(size=(100, 3)) * 2
    got = np.linalg.norm(closest_on_triangles(p, a, b, c) - p, axis=1)
    s, t = (g.ravel() for g in np.meshgrid(np.linspace(0, 1, 81), np.linspace(0, 1, 81)))
    s, t = s[s + t <= 1], t[s + t <= 1]
    for i in range(100):
        samples = a[i] + s[:, None] * (b[i] - a[i]) + t[:, None] * (c[i] - a[i])
        sampled = math.sqrt(float(((samples - p[i]) ** 2).sum(1).min()))
        assert sampled - 0.1 < got[i] <= sampled + 1e-9


def test_distance_is_exact_when_a_large_triangle_lies_behind_many_small_ones() -> None:
    # The nearest triangle is one large one whose centroid is far away; many
    # small ones further off have centroids nearer to the points.
    large = np.array([[-900.0, 0.0, -900.0], [2000.0, 0.0, -900.0], [-900.0, 0.0, 2000.0]])
    x, z = (g.ravel() for g in np.meshgrid(np.arange(-20.0, 20.0, 4), np.arange(-20.0, 20.0, 4)))
    corner = np.stack([x, np.full(len(x), 30.0), z], 1)
    small = np.stack([corner, corner + [2.0, 0.0, 0.0], corner + [0.0, 0.0, 2.0]], 1)
    points = np.vstack([large, small.reshape(-1, 3)])
    body = points, np.arange(len(points)).reshape(-1, 3)
    asked = np.random.default_rng(5).uniform([-15, 5, -15], [15, 12, 15], size=(50, 3))
    np.testing.assert_allclose(distance_to_surface(asked, body), asked[:, 1], atol=1e-9)


def test_the_closest_point_on_three_corners_in_a_line_is_on_an_edge() -> None:
    rng = np.random.default_rng(4)
    start, way = rng.normal(size=(500, 3)), rng.normal(size=(500, 3))
    t = rng.normal(size=(500, 3))
    a, b, c = (start + way * t[:, [k]] for k in range(3))
    p = rng.normal(size=(500, 3)) * 2
    # The line's part between the outermost corners is the whole triangle.
    share = ((p - start) * way).sum(1) / (way * way).sum(1)
    on = start + way * np.clip(share, t.min(1), t.max(1))[:, None]
    np.testing.assert_allclose(closest_on_triangles(p, a, b, c), on, atol=1e-6)


def test_points_are_spread_by_area_not_by_triangle() -> None:
    # Two squares side by side, equal in area, one in 2 triangles and one in 200.
    def square(x: float, cells: int) -> Body:
        g = np.linspace(0.0, 100.0, cells + 1)
        u, v = (k.ravel() for k in np.meshgrid(g, g, indexing="ij"))
        corner = np.arange((cells + 1) ** 2).reshape(cells + 1, -1)
        a, b = corner[:-1, :-1].ravel(), corner[1:, :-1].ravel()
        c, d = corner[1:, 1:].ravel(), corner[:-1, 1:].ravel()
        triangles = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        return np.stack([u + x, v, np.zeros(len(u))], 1), triangles

    points = sc.spread(join(square(0.0, 1), square(200.0, 10)), 10_000)
    left = points[points[:, 0] < 150]
    assert len(left) == pytest.approx(5_000, abs=1)
    quarters = np.histogram2d(left[:, 0], left[:, 1], bins=2, range=[[0, 100], [0, 100]])[0]
    np.testing.assert_allclose(quarters, 1_250, rtol=0.05)


def test_a_hole_filled_between_its_rim_vertices_is_seen() -> None:
    points, triangles = standing_body()
    centre = points[triangles].mean(1)
    hole = (
        (np.abs(centre[:, 0]) < 130)
        & (np.abs(centre[:, 1] - 1150) < 180)
        & (centre[:, 2] > 0)
        & (np.arange(len(triangles)) < 96 * 34 * 2)  # the trunk's side, not an arm
    )
    cut = triangles[hole]
    ends = np.concatenate([cut[:, [0, 1]], cut[:, [1, 2]], cut[:, [2, 0]]])
    known = {(int(a), int(b)) for a, b in ends}
    follow = {a: b for a, b in known if (b, a) not in known}
    rim = [min(follow)]
    while follow[rim[-1]] != rim[0]:
        rim.append(follow[rim[-1]])
    assert len(rim) == len(follow)  # one hole, one rim
    fan = np.array([[rim[0], a, b] for a, b in zip(rim[1:-1], rim[2:], strict=True)])
    filled = points, np.vstack([triangles[~hole], fan])
    trunk = sc.shape_change((points, triangles), filled)["trunk"]
    assert trunk["movedMaxMm"] is not None and trunk["movedMeanMm"] is not None
    assert trunk["movedMaxMm"] > 30
    assert trunk["movedMeanMm"] > 1
    assert not trunk["within"]


def test_distance_equals_brute_force() -> None:
    rng = np.random.default_rng(2)
    points = rng.normal(size=(300, 3)) * 100
    corners = rng.integers(0, 300, size=(400, 3))  # slivers and collapsed triangles too
    body = points, corners
    asked = rng.normal(size=(200, 3)) * 150
    np.testing.assert_allclose(distance_to_surface(asked, body), brute_force(asked, body))


def test_no_change_is_within_every_limit() -> None:
    body = standing_body()
    for name, change in sc.shape_change(body, body).items():
        assert change["within"], name
        assert (change["movedP95Mm"], change["lostP95Mm"]) == (0.0, 0.0)


def test_a_small_change_passes_and_a_large_one_does_not() -> None:
    before = standing_body()
    small = sc.shape_change(before, standing_body(grow=0.4))
    assert all(change["within"] for change in small.values())
    large = sc.shape_change(before, standing_body(grow=4.0))
    assert not large["head"]["within"]
    assert not large["trunk"]["within"]
    assert large["trunk"]["movedP95Mm"] == pytest.approx(4.0, abs=0.1)


def test_a_missing_arm_is_lost_although_nothing_moved() -> None:
    hands = sc.shape_change(standing_body(), standing_body(arms=(1,)))["hands"]
    assert hands["movedP95Mm"] == 0.0
    assert hands["lostP95Mm"] is not None
    assert hands["lostP95Mm"] > 40
    assert not hands["within"]


def test_both_arms_missing_is_lost_too() -> None:
    hands = sc.shape_change(standing_body(), standing_body(arms=()))["hands"]
    assert hands["lostP95Mm"] is not None
    assert hands["lostP95Mm"] > 40
    assert not hands["within"]


def test_a_region_that_cannot_be_found_fails() -> None:
    # Too slim for anything to lie HAND_CLEAR_MM outside the hips.
    pole = tube(0.0, 60.0, 60.0, 0.0, STATURE, 48, 35)
    hands = sc.shape_change(pole, pole)["hands"]
    assert hands["movedMeanMm"] is None
    assert not hands["within"]


def test_a_moved_face_fails_although_the_head_passes() -> None:
    points, triangles = standing_body()
    moved = points.copy()
    moved[regions(points)["face"], 2] += 2.0
    change = sc.shape_change((points, triangles), (moved, triangles))
    assert [name for name, c in change.items() if not c["within"]] == ["face"]


def glb(path: Path, body: Body) -> Path:
    """A plain GLB with one mesh, positions in metres."""
    p, t = (body[0] / 1000).astype("<f4").tobytes(), body[1].astype("<u4").tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(p) + len(t)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(p)},
            {"buffer": 0, "byteOffset": len(p), "byteLength": len(t)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(body[0]), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": body[1].size, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    head = json.dumps(gltf).encode()
    head += b" " * (-len(head) % 4)
    body_bytes = struct.pack("<II", len(head), 0x4E4F534A) + head
    body_bytes += struct.pack("<II", len(p) + len(t), 0x004E4942) + p + t
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body_bytes)) + body_bytes)
    return path


def test_files_are_compared_and_the_figures_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = str(glb(tmp_path / "before.glb", standing_body()))
    after = str(glb(tmp_path / "after.glb", standing_body(grow=4.0)))
    out = tmp_path / "change.json"
    assert sc.main(["--before", before, "--after", before]) == 0
    assert sc.main(["--before", before, "--after", after, "--out", str(out)]) == 1
    assert "OVER trunk: moved" in capsys.readouterr().out
    written = json.loads(out.read_text())
    assert written["regions"]["trunk"]["within"] is False
    assert written["limitsMm"]["face"] == [0.5, 1.0]


def test_what_cannot_be_compared_is_refused(tmp_path: Path) -> None:
    good = str(glb(tmp_path / "good.glb", standing_body()))
    flat = str(glb(tmp_path / "flat.glb", tube(0.0, 900.0, 900.0, 0.0, 600.0, 24, 3)))
    assert sc.main(["--before", good, "--after", flat]) == 2
    assert sc.main(["--before", good, "--after", str(tmp_path / "none.glb")]) == 2


def test_real_scans_are_refused(tmp_path: Path) -> None:
    good = str(glb(tmp_path / "good.glb", standing_body()))
    folder = tmp_path / "data" / "vitronic"
    folder.mkdir(parents=True)
    real = str(glb(folder / "scan.glb", standing_body()))
    with pytest.raises(SystemExit, match="^2$"):
        sc.main(["--before", real, "--after", good])
    with pytest.raises(SystemExit, match="^2$"):
        sc.main(["--before", good, "--after", good, "--out", str(folder / "x.json")])
