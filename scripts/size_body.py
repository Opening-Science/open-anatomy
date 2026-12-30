"""
Picks the size of the ANNY body that matches a CT case.

  python scripts/size_body.py --case s0903 --sex male

Three measures are taken from segment.py's masks (--set reference) and the same
three from each ANNY body:
- rise: from the hip joints up to the shoulder joints. In the CT these are the
  centres of spheres fitted to the femoral and humeral heads, as assemble.py
  fits them; in ANNY, its upperleg01 and upperarm01 joints.
- width and depth: of the trunk, halfway up that rise.

ANNY is baked at a grid of weights and heights (0 to 1, ANNY's own scale), each
body kept in data/bodies/grid/. The best is the one whose measures differ least
from the CT's, as the sum of squared relative errors. The search then goes on
in steps of 0.05 around the best until no neighbour is better. A best size of 0
or 1 is reported: the CT may be smaller or bigger than ANNY can be.

It needs both arms down and all four joint heads whole. A head that the scan
cuts or leaves out is refused, because the sphere would then be fitted to a
part of it or to the shaft. So are shoulders at very different heights, as with
one arm raised; two raised arms are not recognised. The last line printed is
the result as JSON. Nothing is written to sources.json; bake_anny.py --weight
--height makes the chosen body.
"""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from blender import personal_paths
from surface_check import chunks, values

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

ROOT = Path(__file__).resolve().parent.parent
GRID = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)  # the weights and heights tried first
LIMITS = (0.0, 1.0)  # ANNY's range
STEP = 0.05  # between neighbours in the refinement
HEAD_MM = 45.0  # of a bone's end used for its joint, as assemble.py's HEAD_DEPTH
CUT = 1.1  # a voxel on the scan's edge this many radii from a joint's centre cuts its head
LEVEL_MM = 60.0  # shoulder joints further apart in height than this are not both shoulders
SLAB_MM = 10.0  # either side of the height where the trunk is measured
MIN_BAND_POINTS = 20  # fewer points than this in the slab measure nothing
# ANNY's joints that move an arm or a leg, as assemble.py's LIMB_GROUPS.
LIMBS = ("upperarm", "lowerarm", "wrist", "metacarpal", "finger", "upperleg", "lowerleg",
         "foot", "toe")  # fmt: skip


@dataclass(frozen=True)
class Size:
    """A body's three measures, in millimetres."""

    rise: float
    width: float
    depth: float

    def error(self, target: Size) -> float:
        """The sum of the squared relative differences from target."""
        mine, wanted = asdict(self), asdict(target)
        return float(sum(((mine[k] - wanted[k]) / wanted[k]) ** 2 for k in wanted))


@dataclass(frozen=True)
class Surface:
    """A mask's boundary voxels in RAS millimetres; `edge` marks those on the
    scan's own edge, where the structure may go on outside it."""

    points: FloatArray
    edge: BoolArray


def read_mask(path: Path) -> tuple[BoolArray, FloatArray]:
    """A NIfTI mask in RAS order, and its affine."""
    nib: Any = importlib.import_module("nibabel")  # only the CT side needs it
    image: Any = nib.as_closest_canonical(nib.load(path))
    return np.asarray(image.dataobj) > 0, np.asarray(image.affine, np.float64)


def surface(mask: BoolArray, affine: FloatArray) -> Surface:
    """The voxels of the mask with at least one of their six neighbours outside it."""
    padded = np.pad(mask, 1)
    inner = padded.copy()
    for axis in range(3):
        inner &= np.roll(padded, 1, axis) & np.roll(padded, -1, axis)
    voxels = np.argwhere(padded & ~inner) - 1
    edge = ((voxels == 0) | (voxels == np.array(mask.shape) - 1)).any(1)
    return Surface(voxels @ affine[:3, :3].T + affine[:3, 3], edge)


def joint(bone: Surface, head: BoolArray, name: str) -> FloatArray:
    """The centre of the sphere that fits the bone's head best."""
    cut_off = ValueError(f"the scan cuts the head of {name}: its joint cannot be measured")
    z = bone.points[:, 2]
    if bone.edge[z >= z.max() - 1e-6].any():  # the bone goes on above the scan
        raise cut_off
    points = bone.points[head]
    a = np.hstack([2 * points, np.ones((len(points), 1))])
    x = np.linalg.lstsq(a, (points**2).sum(1), rcond=None)[0]
    centre = x[:3]
    radius = float(np.sqrt(x[3] + centre @ centre))
    if (np.linalg.norm(bone.points[bone.edge] - centre, axis=1) <= CUT * radius).any():
        raise cut_off
    return centre


def across(points: FloatArray, height: float) -> tuple[float, float]:
    """Width (x) and depth (y) of the points near a height, without the outermost 1% on
    each side, where a mask has its stray voxels."""
    band = points[np.abs(points[:, 2] - height) <= SLAB_MM]
    if len(band) < MIN_BAND_POINTS:
        raise ValueError(f"only {len(band)} points of the trunk lie halfway up it")
    low, high = np.percentile(band, 1, 0), np.percentile(band, 99, 0)
    return float(high[0] - low[0]), float(high[1] - low[1])


def cut(points: FloatArray, triangles: IntArray, height: float) -> FloatArray:
    """Where the triangles' sides cross the level y = height. ANNY has few vertices, so
    the ones near a level would not give its outline."""
    ends = points[np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])]
    start, end = ends[:, 0], ends[:, 1]
    crosses = (start[:, 1] < height) != (end[:, 1] < height)
    start, end = start[crosses], end[crosses]
    share = (height - start[:, 1]) / (end[:, 1] - start[:, 1])
    return start + share[:, None] * (end - start)


def measure_ct(seg: Path) -> Size:
    """The measures of the CT whose masks are in the folder seg."""

    def read(name: str) -> Surface:
        path = seg / f"{name}.nii.gz"
        if not path.exists():
            raise ValueError(f"{path} is missing: run segment.py --set reference first")
        found = surface(*read_mask(path))
        if not len(found.points):
            raise ValueError(f"{name} is not in the scan")
        return found

    femurs = {name: read(name) for name in ("femur_left", "femur_right")}
    midline = float(np.mean([f.points[:, 0].mean() for f in femurs.values()]))
    hips: list[float] = []
    for name, bone in femurs.items():
        inward = np.abs(bone.points[:, 0] - midline)
        hips.append(float(joint(bone, inward <= inward.min() + HEAD_MM, name)[2]))
    shoulders: list[float] = []
    for name in ("humerus_left", "humerus_right"):
        bone = read(name)
        z = bone.points[:, 2]
        shoulders.append(float(joint(bone, z >= z.max() - HEAD_MM, name)[2]))
    if abs(shoulders[0] - shoulders[1]) > LEVEL_MM:
        raise ValueError("the shoulders are not level: is an arm raised?")
    hip, shoulder = float(np.mean(hips)), float(np.mean(shoulders))
    if shoulder <= hip:
        raise ValueError("the shoulders are not above the hips")
    width, depth = across(read("body_trunc").points, (hip + shoulder) / 2)
    return Size(shoulder - hip, width, depth)


def joint_places(gltf: dict[str, Any]) -> dict[str, FloatArray]:
    """Where each named node of a glTF scene is."""

    def local(node: dict[str, Any]) -> FloatArray:
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        m = np.eye(4)
        m[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]) * np.array(node.get("scale", (1, 1, 1)))  # fmt: skip
        m[:3, 3] = node.get("translation", (0, 0, 0))
        return m

    nodes: list[dict[str, Any]] = gltf["nodes"]
    parent = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}
    places: dict[str, FloatArray] = {}
    for i, node in enumerate(nodes):
        m, at = local(node), i
        while at in parent:
            at = parent[at]
            m = local(nodes[at]) @ m
        places[str(node.get("name", i))] = m[:3, 3]
    return places


def measure_anny(path: Path) -> Size:
    """The measures of a baked ANNY body (metres, +Y up, +Z front)."""
    gltf, blob = chunks(path.read_bytes())
    places = joint_places(gltf)
    hip, shoulder = (
        1000 * float(np.mean([places[f"{bone}.{side}"][1] for side in "LR"]))
        for bone in ("upperleg01", "upperarm01")
    )
    skin = gltf["meshes"][0]["primitives"][0]
    attributes = skin["attributes"]
    points = values(gltf, blob, attributes["POSITION"]).astype(np.float64) * 1000
    follows = values(gltf, blob, attributes["JOINTS_0"]).astype(np.int64)
    weights = values(gltf, blob, attributes["WEIGHTS_0"]).astype(np.float64)
    names = [str(gltf["nodes"][j].get("name", "")) for j in gltf["skins"][0]["joints"]]
    limb = np.array([n.startswith(LIMBS) for n in names])
    trunk = (weights * limb[follows]).sum(1) < 0.5 * weights.sum(1)
    triangles = values(gltf, blob, skin["indices"]).astype(np.int64).reshape(-1, 3)
    outline = cut(points, triangles[trunk[triangles].all(1)], (hip + shoulder) / 2)
    if not len(outline):
        raise ValueError(f"{path.name} has no trunk halfway between its hips and shoulders")
    width, _, depth = np.ptp(outline, axis=0)
    return Size(shoulder - hip, float(width), float(depth))


def bake(sex: str, weight: float, height: float) -> Path:
    """The ANNY body of that weight and height, baked once and then kept."""
    path = ROOT / "data" / "bodies" / "grid" / f"anny-{sex}-w{weight}-h{height}.rigged.glb"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # so an interrupted bake is never read as a body
        script = ROOT / "scripts" / "bake_anny.py"
        subprocess.run(
            ["uv", "run", "-q", "--script", str(script), sex, str(part),
             "--weight", str(weight), "--height", str(height)], check=True,
        )  # fmt: skip
        os.replace(part, path)
    return path


def around(value: float) -> list[float]:
    """The value and its neighbours one and two steps away, within ANNY's range."""
    low, high = LIMITS
    return sorted({round(min(max(value + k * STEP, low), high), 2) for k in range(-2, 3)})


def search(
    target: Size, body: Callable[[float, float], Size]
) -> list[tuple[float, float, float, Size]]:
    """Every size tried, best first: its error, weight, height and measures."""
    tried: dict[tuple[float, float], tuple[float, float, float, Size]] = {}

    def best(weights: Sequence[float], heights: Sequence[float]) -> tuple[float, float]:
        for w in weights:
            for h in heights:
                if (w, h) not in tried:
                    size = body(w, h)
                    tried[w, h] = (size.error(target), w, h, size)
        return min(tried.values(), key=lambda t: t[:3])[1:3]

    found = best(GRID, GRID)
    while (better := best(around(found[0]), around(found[1]))) != found:
        found = better
    return sorted(tried.values(), key=lambda t: t[:3])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().split("\n\n")[0])
    parser.add_argument("--case", required=True, help="a case that segment.py has segmented")
    parser.add_argument("--sex", choices=("male", "female"), required=True)
    args = parser.parse_args(argv)
    seg = ROOT / "data" / "work" / args.case / "seg"
    if personal_paths([str(seg)]):
        print("Refused: data/vitronic/ holds scans of real people.", file=sys.stderr)
        return 2
    try:
        target = measure_ct(seg)
        print(f"{args.case}: rise {target.rise:.0f} mm, trunk {target.width:.0f} x "
              f"{target.depth:.0f} mm")  # fmt: skip
        results = search(target, lambda w, h: measure_anny(bake(args.sex, w, h)))
    except ValueError as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1
    for error, weight, height, size in results[:5]:
        print(f"  weight {weight} height {height}: rise {size.rise:.0f}, trunk {size.width:.0f} x "
              f"{size.depth:.0f} mm, error {error:.4f}")  # fmt: skip
    _, weight, height, size = results[0]
    limits = [n for n, v in (("weight", weight), ("height", height)) if v in LIMITS]
    for name in limits:
        print(f"warning: {name} is at ANNY's limit; the CT may lie beyond it")
    print(json.dumps({
        "case": args.case, "sex": args.sex, "weight": weight, "height": height,
        "ct": {k: round(v) for k, v in asdict(target).items()},
        "anny": {k: round(v) for k, v in asdict(size).items()}, "atLimit": limits,
    }))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
