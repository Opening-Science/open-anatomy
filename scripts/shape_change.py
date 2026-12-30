"""
Checks, region by region, that a cleanup left a standing body the shape it was.

  python scripts/shape_change.py --before <glb> --after <glb> [--out <json>]

For the trunk, head, hands, feet and the face within the head it gives two
distances in mm, each as a mean, a 95th percentile and a maximum:
- moved: from the cleaned surface to the surface before, which finds what was
  smoothed away, pushed out or filled in;
- lost: from the surface before to the cleaned surface, which finds what is
  gone. The first distance cannot: when a hand is missing, everything that is
  left still lies where it was.

Both are measured from points spread evenly over the surface's area, not from
its vertices: a hole filled with a few large triangles between the vertices of
its rim adds no vertex, and a finely meshed part must not outweigh a coarse one.

The mean and the 95th percentile must stay under the region's limit in
LIMITS_MM. The maximum has no limit but is worth reading: a small filled hole in
a large region may move neither of the others past theirs. It exits with status 1
when a region is over, or cannot be found. The face counts on its own because it
is small: a crumpled face moves the head's numbers too little to fail them.

A filled hole counts as moved, since the surface before had nothing there.

Regions are found by height and by distance from the midline, so both files
must hold one standing body in metres, +Y up and facing +Z, with its arms
hanging clear of the hips; on a body without arms the sides of the hips count as
hands. Node transforms are not applied. Paths in a folder where
real people's scans are kept (REAL_SCANS in blender.py) are refused.
"""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from blender import personal_paths
from surface_check import Points, Triangles, meshes

Mask = npt.NDArray[np.bool_]
Body = tuple[Points, Triangles]

# Per region: the mean and the 95th percentile allowed, mm.
LIMITS_MM = {
    "trunk": (2.0, 5.0),
    "head": (1.0, 3.0),
    "hands": (1.0, 3.0),
    "feet": (1.5, 4.0),
    "face": (0.5, 1.0),
}
# Fractions of stature.
HEAD_ABOVE, FEET_BELOW = 0.87, 0.05
FACE_BELOW = 0.96  # the face lies between the chin and the brow
HANDS = (0.3, 0.5)
HIPS = (0.48, 0.56)
FACE_FRONT = 0.25  # the front of the head: past this share of its half-depth
HAND_CLEAR_MM = 30  # a hand lies this far outside the hips
STATURE_MM = (500.0, 2500.0)
SAMPLES = 200_000  # points per surface: on an adult body about one per 9 mm2
FIRST_NEAR = 8  # triangles looked at first for each point
CHUNK = 20_000


class Change(TypedDict):
    movedMeanMm: float | None
    movedP95Mm: float | None
    movedMaxMm: float | None
    lostMeanMm: float | None
    lostP95Mm: float | None
    lostMaxMm: float | None
    within: bool


def regions(points: Points) -> dict[str, Mask]:
    """Masks over points of a standing body, in mm. The face overlaps the head."""
    size = np.ptp(points, axis=0)
    stature = float(size[1])
    if stature < size.max() or not STATURE_MM[0] <= stature <= STATURE_MM[1]:
        raise ValueError("not one standing body in metres with +Y up")
    h = (points[:, 1] - points[:, 1].min()) / stature
    head, feet = h > HEAD_ABOVE, h < FEET_BELOW
    side = np.abs(points[:, 0] - np.median(points[:, 0]))
    hips = side[(h > HIPS[0]) & (h < HIPS[1])]
    if not len(hips):
        raise ValueError("no surface at hip height")
    outside = side > np.percentile(hips, 60) + HAND_CLEAR_MM
    hands = (h > HANDS[0]) & (h < HANDS[1]) & outside
    z = points[:, 2]
    centre = float(np.median(z[head]))
    front = z > centre + FACE_FRONT * (float(z[head].max()) - centre)
    return {
        "trunk": ~(head | feet | hands),
        "head": head,
        "hands": hands,
        "feet": feet,
        "face": head & (h < FACE_BELOW) & front,
    }


def closest_on_triangles(p: Points, a: Points, b: Points, c: Points) -> Points:
    """Closest points on triangles (a, b, c) to points p, all (n, 3).

    Ericson, Real-Time Collision Detection, section 5.1.5.
    """
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    total = va + vb + vc
    total = np.where(total == 0, 1.0, total)
    out = a + ab * (vb / total)[:, None] + ac * (vc / total)[:, None]  # inside the face

    def along(where: Mask, start: Points, edge: Points, t: Points, whole: Points) -> None:
        share = t[where] / np.where(whole[where] == 0, 1.0, whole[where])
        out[where] = start[where] + edge[where] * share[:, None]

    along((vc <= 0) & (d1 >= 0) & (d3 <= 0), a, ab, d1, d1 - d3)
    along((vb <= 0) & (d2 >= 0) & (d6 <= 0), a, ac, d2, d2 - d6)
    along((va <= 0) & (d4 >= d3) & (d5 >= d6), b, c - b, d4 - d3, (d4 - d3) + (d5 - d6))
    for where, corner in (
        ((d1 <= 0) & (d2 <= 0), a),
        ((d3 >= 0) & (d4 <= d3), b),
        ((d6 >= 0) & (d5 <= d6), c),
    ):
        out[where] = corner[where]

    # Three corners on one line have no inside, and rounding can pick one: the
    # closest point is then on the nearest of the three edges.
    longest = np.maximum((ab * ab).sum(1), (ac * ac).sum(1))
    flat = np.flatnonzero((np.cross(ab, ac) ** 2).sum(1) <= 1e-16 * longest**2)
    best = np.full(len(flat), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        s, edge = start[flat], end[flat] - start[flat]
        length = (edge * edge).sum(1)
        share = ((p[flat] - s) * edge).sum(1) / np.where(length == 0, 1.0, length)
        q = s + edge * np.clip(share, 0.0, 1.0)[:, None]
        away = np.linalg.norm(p[flat] - q, axis=1)
        nearer = away < best
        out[flat[nearer]], best[nearer] = q[nearer], away[nearer]
    return out


def spread(body: Body, count: int) -> Points:
    """Points spread evenly over the surface's area, the same ones every time."""
    a, b, c = (body[0][body[1][:, k]] for k in range(3))
    total = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    if not len(total) or total[-1] == 0:
        raise ValueError("a surface without area")
    # Equal steps through the summed area choose the triangles; two irrational
    # steps place the point inside each.
    step = np.arange(count)
    at: Points = (step + 0.5) / count * total[-1]
    chosen: Triangles = np.searchsorted(total, at, side="right").astype(np.int64)
    root = np.sqrt((step * 0.7548776662466927 + 0.5) % 1)[:, None]
    along = ((step * 0.5698402909980532 + 0.5) % 1)[:, None]
    return a[chosen] * (1 - root) + b[chosen] * (root * (1 - along)) + c[chosen] * (root * along)


def distance_to_surface(points: Points, body: Body) -> Points:
    """Exact distance from each point to the nearest triangle.

    A triangle reaches at most its radius from its centroid, so once the
    centroids still unseen are further away than the best distance plus that
    radius, none of them can be nearer. Triangles are searched in groups of
    like size, so a few large ones do not slow the search for all.
    """
    corners = body[0][body[1]]
    centroids = corners.mean(1)
    radius = np.linalg.norm(corners - centroids[:, None], axis=2).max(1)
    size = np.ceil(np.log2(np.maximum(radius, 1e-3))).astype(int)
    kinds, counts = np.unique(size, return_counts=True)
    best = np.full(len(points), np.inf)
    for kind in kinds[np.argsort(-counts)]:  # the commonest size first: a good start
        group = corners[size == kind]
        reach = float(radius[size == kind].max())
        tree = cKDTree(centroids[size == kind])
        for start in range(0, len(points), CHUNK):
            todo = np.arange(start, min(start + CHUNK, len(points)))
            seen, near = 0, min(FIRST_NEAR, len(group))
            while len(todo):
                far, index = cast(
                    tuple[Points, Triangles], tree.query(points[todo], k=np.arange(1, near + 1))
                )
                for k in range(seen, near):
                    tri = group[index[:, k]]
                    q = closest_on_triangles(points[todo], tri[:, 0], tri[:, 1], tri[:, 2])
                    best[todo] = np.minimum(best[todo], np.linalg.norm(points[todo] - q, axis=1))
                if near == len(group):
                    break
                todo = todo[far[:, -1] - reach < best[todo]]
                seen, near = near, min(near * 4, len(group))
    return best


def shape_change(before: Body, after: Body) -> dict[str, Change]:
    """How far each region moved and how much of it was lost, against its limit."""
    old_points, new_points = spread(before, SAMPLES), spread(after, SAMPLES)
    old, new = regions(old_points), regions(new_points)  # first: it refuses what is no body
    moved = distance_to_surface(new_points, before)
    lost = distance_to_surface(old_points, after)
    out: dict[str, Change] = {}
    for name, (mean_limit, p95_limit) in LIMITS_MM.items():
        figures: list[float | None] = []
        within = True
        for distances in (moved[new[name]], lost[old[name]]):
            if not len(distances):
                # A region that cannot be found cannot be shown to be unchanged.
                figures += [None, None, None]
                within = False
                continue
            mean, p95 = float(distances.mean()), float(np.percentile(distances, 95))
            figures += [round(mean, 3), round(p95, 3), round(float(distances.max()), 3)]
            within = within and mean <= mean_limit and p95 <= p95_limit
        out[name] = {
            "movedMeanMm": figures[0],
            "movedP95Mm": figures[1],
            "movedMaxMm": figures[2],
            "lostMeanMm": figures[3],
            "lostP95Mm": figures[4],
            "lostMaxMm": figures[5],
            "within": within,
        }
    return out


def read_body(path: Path) -> Body:
    """Every mesh of a plain GLB as one surface, in mm, without unused vertices."""
    points: list[Points] = []
    triangles: list[Triangles] = []
    offset = 0
    for _, p, t in meshes(path):
        points.append(p * 1000)
        triangles.append(t + offset)
        offset += len(p)
    corners = np.vstack(triangles)
    used, index = np.unique(corners, return_inverse=True)
    return np.vstack(points)[used], index.reshape(-1, 3)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checks how far a cleanup moved each region.")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="write the figures as JSON")
    args = parser.parse_args(argv)
    paths: list[Path] = [args.before, args.after, *([args.out] if args.out else [])]
    if refused := personal_paths([str(path) for path in paths]):
        print(f"Refusing real people's scans: {', '.join(refused)}", file=sys.stderr)
        return 2
    try:
        change = shape_change(read_body(args.before), read_body(args.after))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"cannot be compared: {error}", file=sys.stderr)
        return 2
    if args.out:
        args.out.write_text(json.dumps({"regions": change, "limitsMm": LIMITS_MM}, indent=2) + "\n")
    for name, c in change.items():
        mean_limit, p95_limit = LIMITS_MM[name]
        print(
            f"{'ok  ' if c['within'] else 'OVER'} {name}: "
            f"moved {c['movedMeanMm']} / {c['movedP95Mm']} mm, most {c['movedMaxMm']}; "
            f"lost {c['lostMeanMm']} / {c['lostP95Mm']} mm, most {c['lostMaxMm']} "
            f"(limit {mean_limit} / {p95_limit})"
        )
    return 0 if all(c["within"] for c in change.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
