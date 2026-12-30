"""
Checks that every mesh in a GLB is a sound surface, and tells a texture seam
from a hole.

  python scripts/surface_check.py <glb> [<glb> ...] [--closed]

A GLB stores a vertex once per texture coordinate or normal, so along a seam
the same place appears twice and the raw triangles look torn open there. This
joins vertices at exactly the same place before it counts, and never vertices
that are only near each other: joining by distance can sew two layers of a
surface together, or join a seam vertex to its neighbour instead of its copy
and leave the seam open.

Per mesh it prints the triangles, the copies joined and, after joining:
- pieces: parts not connected through a shared vertex;
- open edges: edges with one triangle, the rim of a hole;
- faulty edges: edges with three or more triangles, where the surface branches;
- flipped edges: two triangles that disagree on which side is out;
- collapsed triangles: two corners at the same place; they are left out of the
  counts above.

Flipped edges only show triangles that disagree with each other, so a surface
that is wholly inside out passes.

It exits with status 1 when a mesh has faulty, flipped or collapsed parts, and
with --closed also when it has open edges, and with 2 when a file cannot be
read. It reads plain GLBs only: one that is compressed (meshopt, Draco) or keeps
its data in another file is refused rather than misread. Paths in a
folder where real people's scans are kept (REAL_SCANS in blender.py) are refused.
"""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from blender import personal_paths

Points = npt.NDArray[np.float64]
Triangles = npt.NDArray[np.int64]

COMPRESSED = {
    "EXT_meshopt_compression",
    "KHR_meshopt_compression",
    "KHR_draco_mesh_compression",
}
JSON_CHUNK, BINARY_CHUNK = 0x4E4F534A, 0x004E4942
COMPONENT = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
WIDTH = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
TRIANGLE_LIST = 4


class UnreadableError(ValueError):
    """The file is not a plain GLB of triangles."""


@dataclass(frozen=True)
class Surface:
    """What one mesh's surface looks like once its seams are joined."""

    triangles: int
    copies: int
    collapsed: int
    pieces: int
    open_edges: int
    faulty_edges: int
    flipped_edges: int

    def problems(self, closed: bool) -> list[str]:
        found = {
            "faulty edges": self.faulty_edges,
            "flipped edges": self.flipped_edges,
            "collapsed triangles": self.collapsed,
            "open edges": self.open_edges if closed else 0,
        }
        return [f"{count} {name}" for name, count in found.items() if count]


def chunks(data: bytes) -> tuple[dict[str, Any], bytes]:
    """The JSON and the binary chunk of a GLB."""
    if len(data) < 20 or data[:4] != b"glTF":
        raise UnreadableError("not a GLB")
    found: dict[int, bytes] = {}
    at = 12
    while at + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, at)
        found.setdefault(kind, data[at + 8 : at + 8 + length])
        at += 8 + length
    if JSON_CHUNK not in found:
        raise UnreadableError("no JSON chunk")
    return json.loads(found[JSON_CHUNK]), found.get(BINARY_CHUNK, b"")


def values(gltf: dict[str, Any], blob: bytes, index: int) -> npt.NDArray[Any]:
    """An accessor as one row per element, also when its buffer view is interleaved."""
    accessor = gltf["accessors"][index]
    if "sparse" in accessor or "bufferView" not in accessor:
        raise UnreadableError("sparse accessors are not read")
    view = gltf["bufferViews"][accessor["bufferView"]]
    # The GLB's own binary chunk is the first buffer, and only when it has no uri.
    if view["buffer"] != 0 or "uri" in gltf["buffers"][0]:
        raise UnreadableError("data outside the GLB is not read")
    kind, width = COMPONENT[accessor["componentType"]], WIDTH[accessor["type"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    step = view.get("byteStride", kind.itemsize * width)
    return np.ndarray(
        (accessor["count"], width), kind, blob, offset=start, strides=(step, kind.itemsize)
    )


def meshes(path: Path) -> list[tuple[str, Points, Triangles]]:
    """Name, vertices and triangles of every mesh; a mesh's primitives are one surface."""
    gltf, blob = chunks(path.read_bytes())
    if compressed := COMPRESSED & set(gltf.get("extensionsUsed", [])):
        raise UnreadableError(f"compressed with {', '.join(sorted(compressed))}")
    out: list[tuple[str, Points, Triangles]] = []
    for number, mesh in enumerate(gltf.get("meshes", [])):
        points: list[Points] = []
        triangles: list[Triangles] = []
        offset = 0
        for primitive in mesh["primitives"]:
            if primitive.get("mode", TRIANGLE_LIST) != TRIANGLE_LIST:
                raise UnreadableError("only triangle lists are read")
            p = values(gltf, blob, primitive["attributes"]["POSITION"]).astype(np.float64)
            corners = (
                values(gltf, blob, primitive["indices"]).astype(np.int64)
                if "indices" in primitive
                else np.arange(len(p), dtype=np.int64)
            )
            if corners.size and not 0 <= corners.min() <= corners.max() < len(p):
                raise UnreadableError("a triangle names a vertex that is not there")
            points.append(p)
            triangles.append(corners.reshape(-1, 3) + offset)
            offset += len(p)
        name = str(mesh.get("name", f"mesh {number}"))
        out.append((name, np.vstack(points), np.vstack(triangles)))
    if not out:
        raise UnreadableError("no meshes")
    return out


def count_pieces(triangles: Triangles, vertices: int) -> int:
    """Groups of triangles connected through shared vertices."""
    if not len(triangles):
        return 0
    label = np.arange(vertices)
    while True:
        # Every corner takes the smallest label in its triangle, then labels
        # are followed to their own label, until nothing changes.
        smallest = label[triangles].min(1)
        new = label.copy()
        np.minimum.at(new, triangles.ravel(), np.repeat(smallest, 3))
        np.minimum.at(new, label[triangles].ravel(), np.repeat(smallest, 3))
        while not np.array_equal(new, new[new]):
            new = new[new]
        if np.array_equal(new, label):
            return len(np.unique(label[triangles]))
        label = new


def inspect(points: Points, triangles: Triangles) -> Surface:
    """Joins vertices at exactly the same place, then counts what is wrong."""
    # Adding zero turns -0.0 into 0.0, which is the same place.
    places, joined = np.unique(points + 0.0, axis=0, return_inverse=True)
    corners = joined.reshape(-1)[triangles]
    a, b, c = corners.T
    whole = (a != b) & (b != c) & (c != a)
    kept = corners[whole]
    ends = np.concatenate([kept[:, [0, 1]], kept[:, [1, 2]], kept[:, [2, 0]]])
    low, high = ends.min(1), ends.max(1)
    _, edge, uses = np.unique(low * len(places) + high, return_inverse=True, return_counts=True)
    # Two triangles that agree run along their shared edge in opposite directions.
    direction = np.bincount(
        edge.reshape(-1), weights=np.where(ends[:, 0] == low, 1, -1), minlength=len(uses)
    )
    return Surface(
        triangles=len(triangles),
        copies=len(points) - len(places),
        collapsed=int((~whole).sum()),
        pieces=count_pieces(kept, len(places)),
        open_edges=int((uses == 1).sum()),
        faulty_edges=int((uses > 2).sum()),
        flipped_edges=int(((uses == 2) & (direction != 0)).sum()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checks that every mesh is a sound surface.")
    parser.add_argument("glb", type=Path, nargs="+")
    parser.add_argument("--closed", action="store_true", help="fail on open edges too")
    args = parser.parse_args(argv)
    paths: list[Path] = args.glb
    if refused := personal_paths([str(path) for path in paths]):
        print(f"Refusing real people's scans: {', '.join(refused)}", file=sys.stderr)
        return 2
    failed = False
    for path in paths:
        try:
            found = meshes(path)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            # A cut-off or malformed file must not look like an unsound surface.
            print(f"{path.name}: cannot be read: {error}", file=sys.stderr)
            return 2
        for name, points, triangles in found:
            s = inspect(points, triangles)
            problems = s.problems(args.closed)
            failed = failed or bool(problems)
            print(
                f"{path.name} {name}: {s.triangles} triangles, {s.copies} copies joined, "
                f"{s.pieces} pieces, {s.open_edges} open edges: "
                + (f"FAIL, {', '.join(problems)}" if problems else "ok")
            )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
