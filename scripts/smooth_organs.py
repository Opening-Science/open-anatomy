"""
Makes a small, smooth GLB of a few organs from a case's masks, for a page that
shows one organ close up.

  python scripts/smooth_organs.py --case s0859 [--organs liver kidney_left kidney_right]
      [--seg-dir <dir>] [--out <glb>]

A mask is made of blocks, and mesh.py keeps close to them: where an organ's
surface lies almost flat to the blocks, each step shows as a ring. Here the mask
is blurred (a Gaussian of BLUR_MM) before the surface is made, which softens the
steps; where a side is almost flat to the blocks, a faint wave stays. The surface
is drawn where the blurred mask passes one level, and that level is chosen so
that the surface encloses the mask's own volume.

The surface comes from surface nets on an even grid (GRID_MM for a small organ,
GRID_LARGE_MM for one above LARGE_ML), so nothing is decimated and the file stays
small. It must be closed, and the script stops when an organ is empty, cut by the
scan or in pieces, before or after the blur. Specks outside the largest piece, up
to MAX_DROPPED_SHARE, are left out, and the report gives their share. Fine detail goes with the
steps: a thin edge or tip gets shorter. The report says by how much, as the
distance from the mask's border to the surface.

Writes the GLB, with the nodes and the credit mesh.py writes, and a report beside
it. A path in a folder where real people's scans are kept is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from blender import refuse_real_scans
from size_body import read_mask
from structures import ORGANS

# Loaded this way the type check needs no type information for SciPy, which ships none.
ndimage: Any = importlib.import_module("scipy.ndimage")
spatial: Any = importlib.import_module("scipy.spatial")

ROOT = Path(__file__).resolve().parent.parent
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

BLUR_MM = 2.5  # the dataset's blocks are 1.5 mm; less leaves rings, more rounds edges off
GRID_MM = 1.5
GRID_LARGE_MM = 3.0
LARGE_ML = 500.0
MAX_DROPPED_SHARE = 0.02  # as in mesh.py
MAX_VOLUME_ERROR = 0.0005
SHIFTS = np.array([(0, 0, 0), (1, 1, 1), (2, 1, 0), (0, 2, 1), (1, 0, 2), (2, 2, 2)]) / 3
DEFAULT = ("liver", "kidney_left", "kidney_right")
# The eight corners of a grid cell, and its twelve edges as pairs of corners.
CORNERS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8)
         if np.abs(CORNERS[a] - CORNERS[b]).sum() == 1]  # fmt: skip


@dataclass(frozen=True)
class Shape:
    """A closed surface in the scan's RAS millimetres, its triangles facing outward."""

    vertices: FloatArray
    triangles: IntArray
    dropped: float = 0.0  # the share the smoothing cut off, which is left out

    def volume_ml(self) -> float:
        a, b, c = (self.vertices[self.triangles[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6000

    def normals(self) -> FloatArray:
        a, b, c = (self.vertices[self.triangles[:, i]] for i in range(3))
        faces = np.cross(b - a, c - a)
        out = np.zeros_like(self.vertices)
        for i in range(3):
            np.add.at(out, self.triangles[:, i], faces)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def whole_organ(mask: BoolArray, name: str) -> BoolArray:
    """The mask's largest piece; an error if it is empty, cut by the scan or split."""
    if not mask.any():
        raise ValueError(f"{name}: the mask is empty")
    if any(mask.take(end, axis).any() for axis in range(3) for end in (0, -1)):
        raise ValueError(f"{name}: the scan cuts it")
    labels: IntArray = ndimage.label(mask)[0]
    sizes = np.bincount(labels.ravel())[1:]
    if (dropped := 1 - sizes.max() / sizes.sum()) > MAX_DROPPED_SHARE:
        raise ValueError(f"{name}: {dropped:.1%} of it lies outside its largest piece")
    return labels == int(np.argmax(sizes)) + 1


def nets(field: FloatArray, level: float) -> tuple[FloatArray, IntArray]:
    """Surface nets: one vertex in every grid cell the level passes, two triangles for
    every grid edge it crosses. Vertices are in grid steps."""
    inside = field > level
    cells = tuple(n - 1 for n in field.shape)
    corner = [inside[i : i + cells[0], j : j + cells[1], k : k + cells[2]] for i, j, k in CORNERS]
    count = np.sum(corner, axis=0)
    at = np.argwhere((count > 0) & (count < 8))
    number = np.full(cells, -1, np.int64)
    number[tuple(at.T)] = np.arange(len(at))
    value = np.stack([field[tuple((at + c).T)] for c in CORNERS], 1) - level
    total, crossings = np.zeros((len(at), 3)), np.zeros(len(at))
    for a, b in EDGES:
        crosses = (value[:, a] > 0) != (value[:, b] > 0)
        share = value[crosses, a] / (value[crosses, a] - value[crosses, b])
        total[crosses] += CORNERS[a] + share[:, None] * (CORNERS[b] - CORNERS[a])
        crossings[crosses] += 1
    quads: list[IntArray] = []
    for axis in range(3):
        u, v = np.eye(3, dtype=np.int64)[[(axis + 1) % 3, (axis + 2) % 3]]
        start = np.moveaxis(inside, axis, 0)[:-1]
        change = start != np.moveaxis(inside, axis, 0)[1:]
        for out in (True, False):  # the edge leaves the organ, or enters it
            edge = np.argwhere(np.moveaxis(change & (start == out), 0, axis))
            ring = (edge - u - v, edge - v, edge, edge - u)
            quads.append(np.stack([number[tuple(r.T)] for r in (ring if out else ring[::-1])], 1))
    quad = np.vstack(quads)
    return at + total / crossings[:, None], np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])


def is_closed(triangles: IntArray) -> bool:
    """Whether every edge has exactly two triangles, which run along it in opposite ways."""
    pairs = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    one_way, counts = np.unique(pairs, axis=0, return_counts=True)
    back = np.unique(pairs[:, ::-1], axis=0)
    return bool((counts == 1).all()) and np.array_equal(one_way, back)


def one_piece(field: FloatArray, level: float) -> tuple[FloatArray, float]:
    """The field with only its largest part above the level, and the share that was cut off."""
    inside = field > level
    if not inside.any():  # a thin organ's blur stays below a high level
        return field, 0.0
    labels: IntArray = ndimage.label(inside)[0]
    sizes = np.bincount(labels.ravel())[1:]
    rest = inside & (labels != int(np.argmax(sizes)) + 1)
    return np.where(rest, 0.0, field), float(rest.sum() / inside.sum())


def smooth_shape(mask: BoolArray, affine: FloatArray, name: str) -> Shape:
    """The smooth surface of a mask, enclosing the mask's own volume.

    Where two sheets pass through one grid cell, surface nets joins them along an
    edge that then has four triangles. A grid moved a little cuts them elsewhere,
    so the first of SHIFTS that gives a closed surface is taken.
    """
    mask = whole_organ(mask, name)
    voxel = np.linalg.norm(affine[:3, :3], axis=0)
    volume = float(mask.sum() * np.prod(voxel)) / 1000
    grid = GRID_LARGE_MM if volume > LARGE_ML else GRID_MM
    filled = np.argwhere(mask)
    room = np.ceil((4 * BLUR_MM + 2 * grid) / voxel).astype(np.int64)
    low, high = filled.min(0) - room, filled.max(0) + room + 1
    box = np.zeros(high - low, np.float64)
    box[tuple((filled - low).T)] = 1
    blurred: FloatArray = ndimage.gaussian_filter(box, BLUR_MM / voxel, mode="constant")
    step = grid / voxel
    # The volume only shrinks as the level rises, so halving finds the level.
    for shift in SHIFTS:
        start = shift * step
        count = ((np.array(blurred.shape) - 1 - start) / step + 1e-9).astype(np.int64) + 1
        places = np.indices(tuple(count.tolist())) * step[:, None, None, None]
        places += start[:, None, None, None]
        field: FloatArray = ndimage.map_coordinates(blurred, places, order=1)
        least, most = 0.2, 0.8
        for _ in range(14):
            middle = (least + most) / 2
            kept, cut = one_piece(field, middle)
            points, triangles = nets(kept, middle)
            ijk = points * step + start + low
            shape = Shape(ijk @ affine[:3, :3].T + affine[:3, 3], triangles, cut)
            if abs(shape.volume_ml() / volume - 1) < MAX_VOLUME_ERROR:
                if is_closed(triangles) and cut <= MAX_DROPPED_SHARE:
                    return shape
                break
            least, most = (middle, most) if shape.volume_ml() > volume else (least, middle)
    raise ValueError(f"{name}: no closed surface in one piece holds its mask's {volume:.1f} ml")


def distances(shape: Shape, mask: BoolArray, affine: FloatArray) -> tuple[float, float]:
    """How far the mask's border lies from the surface, in mm: 95 of 100 places, and the most.

    The border is the middle of every block face between the organ and what is around it.
    """
    faces: list[FloatArray] = []
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = 0.5
        faces.append(np.argwhere(np.diff(mask.astype(np.int8), axis=axis) != 0) + step)
    border = np.vstack(faces) @ affine[:3, :3].T + affine[:3, 3]
    corners = shape.vertices[shape.triangles]
    # The triangles' middles as well as their corners, so that a wide grid adds little.
    points = np.vstack([shape.vertices, corners.mean(1)])
    away: FloatArray = np.asarray(spatial.KDTree(points).query(border)[0], np.float64)
    return float(np.percentile(away, 95)), float(away.max())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Makes a small, smooth GLB of a few organs.")
    parser.add_argument("--case", required=True)
    known = [s.label for s in ORGANS]
    parser.add_argument("--organs", nargs="+", choices=known, default=list(DEFAULT))
    parser.add_argument("--seg-dir", type=Path, help="default: data/cases/<case>/segmentations")
    parser.add_argument("--out", type=Path, help="default: data/work/<case>/<case>.smooth.glb")
    args = parser.parse_args(argv)
    folder: Path = args.seg_dir or ROOT / "data" / "cases" / args.case / "segmentations"
    out: Path = args.out or ROOT / "data" / "work" / args.case / f"{args.case}.smooth.glb"
    wanted = [s for s in ORGANS if s.label in args.organs]
    refuse_real_scans(out, *(folder / f"{s.label}.nii.gz" for s in wanted))
    mesh: Any = importlib.import_module("mesh")  # it needs vtk, which the tests do without
    attribution = mesh.credit(args.case)

    shapes: list[Shape] = []
    report: list[dict[str, Any]] = []
    for s in wanted:
        try:
            read, affine = read_mask(folder / f"{s.label}.nii.gz")
            mask = whole_organ(read, s.label)
            shape = smooth_shape(mask, affine, s.label)
        except (OSError, ValueError) as error:
            sys.exit(str(error))
        usual, most = distances(shape, mask, affine)
        shapes.append(shape)
        report.append({
            "name": s.name, "triangles": len(shape.triangles),
            "volume_ml": round(shape.volume_ml(), 1),
            "mask_ml": round(float(mask.sum() * abs(np.linalg.det(affine[:3, :3]))) / 1000, 1),
            "dropped_share": round(1 - float(mask.sum() / read.sum()) * (1 - shape.dropped), 4),
            "border_mm_95": round(usual, 2), "border_mm_most": round(most, 2),
        })  # fmt: skip
        print(json.dumps(report[-1]))
    everything = np.vstack([shape.vertices for shape in shapes])
    centre = (everything.min(0) + everything.max(0)) / 2
    parts = [
        {
            "structure": s,
            "vertices": ((shape.vertices - centre) @ mesh.RAS_TO_GLTF.T).astype(np.float32),
            "normals": (shape.normals() @ mesh.RAS_TO_GLTF.T * 1000).astype(np.float32),
            "triangles": shape.triangles.astype(np.uint32),
        }
        for s, shape in zip(wanted, shapes, strict=True)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.write_glb(out, parts, attribution)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    result = {"case": args.case, "file": out.name, "sha256": digest, "blur_mm": BLUR_MM,
              "attribution": attribution["copyright"], "organs": report}  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{out.name}  {out.stat().st_size} bytes  sha256 {digest}")


if __name__ == "__main__":
    main()
