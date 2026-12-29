"""
Checks, region by region, that a cleanup left a standing body the shape it was.

  python scripts/shape_change.py --before <glb> --after <glb> [--out <json>]

For the trunk, head, hands, feet and the face within the head it gives two
distances in mm, each as a mean and a 95th percentile:
- moved: from the cleaned surface to the surface before, which finds what was
  smoothed away, pushed out or filled in;
- lost: from the surface before to the cleaned surface, which finds what is
  gone. The first distance cannot: when a hand is missing, everything that is
  left still lies where it was.

Both must stay under the region's limit in LIMITS_MM. It exits with status 1
when a region is over, or cannot be found. The face counts on its own because it
is small: a crumpled face moves the head's numbers too little to fail them.

A filled hole counts as moved, since the surface before had nothing there.

Regions are found by height and by distance from the midline, so both files
must hold one standing body in metres, +Y up and facing +Z, with its arms
hanging clear of the hips. Node transforms are not applied. Paths under a
data/vitronic/ folder, where real people's scans are kept, are refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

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
FIRST_NEAR = 8  # triangles looked at first for each point
CHUNK = 20_000


class Change(TypedDict):
    movedMeanMm: float | None
    movedP95Mm: float | None
    lostMeanMm: float | None
    lostP95Mm: float | None
    within: bool


def regions(points: Points) -> dict[str, Mask]:
    """Masks over a standing body's vertices, in mm. The face overlaps the head."""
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
    return out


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
                far, index = tree.query(points[todo], k=np.arange(1, near + 1))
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
    moved, lost = distance_to_surface(after[0], before), distance_to_surface(before[0], after)
    old, new = regions(before[0]), regions(after[0])
    out: dict[str, Change] = {}
    for name, (mean_limit, p95_limit) in LIMITS_MM.items():
        figures: list[float | None] = []
        within = True
        for distances in (moved[new[name]], lost[old[name]]):
            if not len(distances):
                # A region that cannot be found cannot be shown to be unchanged.
                figures += [None, None]
                within = False
                continue
            mean, p95 = float(distances.mean()), float(np.percentile(distances, 95))
            figures += [round(mean, 3), round(p95, 3)]
            within = within and mean <= mean_limit and p95 <= p95_limit
        out[name] = {
            "movedMeanMm": figures[0],
            "movedP95Mm": figures[1],
            "lostMeanMm": figures[2],
            "lostP95Mm": figures[3],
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
            f"moved {c['movedMeanMm']} / {c['movedP95Mm']} mm, "
            f"lost {c['lostMeanMm']} / {c['lostP95Mm']} mm "
            f"(limit {mean_limit} / {p95_limit})"
        )
    return 0 if all(c["within"] for c in change.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
