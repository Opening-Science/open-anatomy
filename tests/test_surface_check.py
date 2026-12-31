"""Tests for surface_check.py on small synthetic surfaces: no scan is read."""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from surface_check import Points, Triangles, UnreadableError, inspect, main, meshes

CORNERS = np.array(
    [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)], dtype=np.float64
)
# A cube, every triangle wound outward.
FACES = np.array(
    [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ],
    dtype=np.int64,
)  # fmt: skip


def split(points: Points, triangles: Triangles) -> tuple[Points, Triangles]:
    """The same surface with every triangle on vertices of its own, as if each edge
    were a texture seam."""
    return points[triangles].reshape(-1, 3), np.arange(triangles.size).reshape(-1, 3)


def glb(path: Path, points: Points, triangles: Triangles, **extra: Any) -> Path:
    """A plain GLB with one mesh, written without the code under test."""
    p, t = points.astype("<f4").tobytes(), triangles.astype("<u4").tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(p) + len(t)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(p)},
            {"buffer": 0, "byteOffset": len(p), "byteLength": len(t)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(points), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": triangles.size, "type": "SCALAR"},
        ],
        "meshes": [{"name": "cube", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        **extra,
    }
    head = json.dumps(gltf).encode()
    head += b" " * (-len(head) % 4)
    body = struct.pack("<II", len(head), 0x4E4F534A) + head
    body += struct.pack("<II", len(p) + len(t), 0x004E4942) + p + t
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    return path


def test_a_closed_cube_is_sound() -> None:
    s = inspect(CORNERS, FACES)
    assert (s.pieces, s.open_edges, s.faulty_edges, s.flipped_edges) == (1, 0, 0, 0)
    assert s.problems(closed=True) == []


def test_seams_are_joined_and_are_not_holes() -> None:
    points, triangles = split(CORNERS, FACES)
    s = inspect(points, triangles)
    assert s.copies == 36 - 8
    assert (s.pieces, s.open_edges) == (1, 0)


def test_minus_zero_is_the_same_place_as_zero() -> None:
    points, triangles = split(CORNERS, FACES)
    points[:3][points[:3] == 0] = -0.0
    assert inspect(points, triangles).open_edges == 0


def test_vertices_that_are_only_near_stay_apart() -> None:
    # A second cube a hundredth of a millimetre above the first, in metres.
    # Joining by distance would sew the two together.
    above = CORNERS + [0.0, 1.0 + 1e-5, 0.0]
    s = inspect(np.vstack([CORNERS, above]), np.vstack([FACES, FACES + 8]))
    assert (s.pieces, s.open_edges, s.faulty_edges) == (2, 0, 0)


def test_two_cubes_sewn_along_an_edge_have_a_faulty_edge() -> None:
    beside = CORNERS + [1.0, 1.0, 0.0]
    s = inspect(np.vstack([CORNERS, beside]), np.vstack([FACES, FACES + 8]))
    assert (s.pieces, s.faulty_edges) == (1, 1)
    assert s.problems(closed=False) == ["1 faulty edges"]


def test_a_missing_triangle_leaves_three_open_edges() -> None:
    s = inspect(CORNERS, FACES[1:])
    assert s.open_edges == 3
    assert s.problems(closed=False) == []
    assert s.problems(closed=True) == ["3 open edges"]


def test_a_triangle_wound_the_other_way_is_found() -> None:
    faces = FACES.copy()
    faces[0] = faces[0][::-1]
    s = inspect(CORNERS, faces)
    assert (s.flipped_edges, s.open_edges) == (3, 0)


def test_a_collapsed_triangle_is_counted_and_left_out() -> None:
    s = inspect(CORNERS, np.vstack([FACES, [[0, 0, 1]]]))
    assert (s.collapsed, s.faulty_edges, s.open_edges) == (1, 0, 0)


def test_a_long_strip_is_one_piece() -> None:
    # Labels have to travel the whole length, in an order that does not help.
    n = 400
    x = np.random.default_rng(3).permutation(n)
    points = np.stack([x // 2, x % 2, np.zeros(n)], 1).astype(np.float64)
    at = np.argsort(x)
    strip = np.stack([at[:-2], at[1:-1], at[2:]], 1)
    assert inspect(points, strip).pieces == 1


def test_a_glb_is_read_and_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    whole = glb(tmp_path / "whole.glb", *split(CORNERS, FACES))
    torn = glb(tmp_path / "torn.glb", CORNERS, FACES[1:])
    name, points, triangles = meshes(whole)[0]
    assert (name, points.shape, triangles.shape) == ("cube", (36, 3), (12, 3))
    assert main([str(whole), "--closed"]) == 0
    assert main([str(torn)]) == 0
    assert main([str(whole), str(torn), "--closed"]) == 1
    assert "torn.glb cube: 11 triangles, 0 copies joined, 1 pieces, 3 open edges: FAIL" in (
        capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "name", ["EXT_meshopt_compression", "KHR_meshopt_compression", "KHR_draco_mesh_compression"]
)
def test_a_compressed_glb_is_refused(tmp_path: Path, name: str) -> None:
    path = glb(tmp_path / "c.glb", CORNERS, FACES, extensionsUsed=[name])
    with pytest.raises(UnreadableError, match=name):
        meshes(path)
    assert main([str(path)]) == 2


@pytest.mark.parametrize("own", [True, False])
def test_data_in_another_file_is_refused(tmp_path: Path, own: bool) -> None:
    # Either the vertices lie in a second buffer, or the first one is a file.
    size = CORNERS.size * 4
    views = [
        {"buffer": 1 if own else 0, "byteLength": size},
        {"buffer": 0, "byteOffset": size, "byteLength": FACES.size * 4},
    ]
    outside = {"byteLength": size, "uri": "elsewhere.bin"}
    buffers = [{"byteLength": size + FACES.size * 4}, outside] if own else [outside]
    path = glb(tmp_path / "b.glb", CORNERS, FACES, bufferViews=views, buffers=buffers)
    with pytest.raises(UnreadableError, match="outside the GLB"):
        meshes(path)
    assert main([str(path)]) == 2


def test_a_corner_that_names_no_vertex_is_unreadable_not_unsound(tmp_path: Path) -> None:
    faces = FACES.copy()
    faces[3, 1] = len(CORNERS)
    assert main([str(glb(tmp_path / "n.glb", CORNERS, faces))]) == 2


def test_what_is_not_a_glb_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.glb"
    path.write_bytes(b"not a model at all, only text")
    assert main([str(path)]) == 2


def test_a_cut_off_glb_is_refused(tmp_path: Path) -> None:
    path = glb(tmp_path / "x.glb", CORNERS, FACES)
    path.write_bytes(path.read_bytes()[:-40])
    assert main([str(path)]) == 2


def test_real_scans_are_refused(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "vitronic"
    folder.mkdir(parents=True)
    scan = str(glb(folder / "scan.glb", CORNERS, FACES))
    with pytest.raises(SystemExit, match="^2$"):
        main([scan])
