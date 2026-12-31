"""
Measures a standing body's stature and hip breadth, and compares repeat scans of
the same body.

  python scripts/body_measures.py <glb> [<glb> ...] [--out <json>]

- Stature: from the lowest to the highest point, so hair and shoes count.
- Hip breadth: the width of the trunk in a level cut at HIP_AT of stature. Arms
  and hands are left out when they hang clear of it, side to side; where one
  touches the hips or is in front of them, it is counted in. There is no chest
  breadth, because the arms often rest against the chest. A body whose legs
  part above the cut is refused, since one thigh would pass for the hips.

With several files it gives each measure's spread, the largest minus the
smallest, which must stay under REPEAT_LIMIT_MM. That shows how well a scan can
be repeated only when the files are separate scans of one body.

It exits with status 1 when a spread is over the limit, and with 2 when a file
cannot be measured. Each file must be a plain GLB holding one standing body in
metres, +Y up; node transforms are not applied. Paths in a folder where real
people's scans are kept (REAL_SCANS in blender.py) are refused.
"""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from blender import personal_paths
from shape_change import STATURE_MM, Body, read_body
from surface_check import Points

MEASURES = ("stature", "hipBreadth")
HIP_AT = 0.52  # fraction of stature
GAP_MM = 5.0  # a gap this wide, side to side, parts an arm from the trunk
THIGH_SHARE = 0.5  # an arm is narrower than this share of the hips, a second thigh is not
REPEAT_LIMIT_MM = 10.0


def level_cut(body: Body, height: float) -> Points:
    """How far each triangle that crosses y = height reaches from side to side:
    its lowest and highest x in the cut, (n, 2)."""
    corners = body[0][body[1]]
    above = corners[:, :, 1] >= height
    corners = corners[above.any(1) & ~above.all(1)]
    reach = np.full((len(corners), 3), np.nan)
    for k in range(3):
        p, q = corners[:, k], corners[:, (k + 1) % 3]
        crosses = (p[:, 1] >= height) != (q[:, 1] >= height)
        p, q = p[crosses], q[crosses]
        share = (height - p[:, 1]) / (q[:, 1] - p[:, 1])
        reach[crosses, k] = p[:, 0] + share * (q[:, 0] - p[:, 0])
    if not len(reach):
        return np.empty((0, 2))
    return np.stack([np.nanmin(reach, axis=1), np.nanmax(reach, axis=1)], 1)


def trunk_breadth(body: Body, height: float) -> float:
    """The width of the part of the cut that holds the body's midline."""
    cut = level_cut(body, height)
    if not len(cut):
        raise ValueError("no surface at hip height")
    cut = cut[np.argsort(cut[:, 0])]
    reached = np.maximum.accumulate(cut[:, 1])
    first = np.flatnonzero(cut[1:, 0] - reached[:-1] > GAP_MM) + 1
    starts = cut[np.concatenate([[0], first]), 0]
    ends = reached[np.concatenate([first - 1, [len(cut) - 1]])]
    middle = float(np.median(body[0][:, 0]))
    away = np.maximum(np.maximum(starts - middle, middle - ends), 0)
    widths = ends - starts
    trunk = int(np.argmin(away))
    if np.delete(widths, trunk).max(initial=0) > THIGH_SHARE * widths[trunk]:
        raise ValueError("the legs are apart at hip height")
    return float(widths[trunk])


def measure(body: Body) -> dict[str, float]:
    """Stature and hip breadth in mm."""
    size = np.ptp(body[0], axis=0)
    stature = float(size[1])
    if stature < size.max() or not STATURE_MM[0] <= stature <= STATURE_MM[1]:
        raise ValueError("not one standing body in metres with +Y up")
    hips = float(body[0][:, 1].min()) + HIP_AT * stature
    return {"stature": stature, "hipBreadth": trunk_breadth(body, hips)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measures stature and hip breadth.")
    parser.add_argument("bodies", type=Path, nargs="+", metavar="glb")
    parser.add_argument("--out", type=Path, help="write the figures as JSON")
    args = parser.parse_args(argv)
    bodies: list[Path] = args.bodies
    paths = [*bodies, *([args.out] if args.out else [])]
    if refused := personal_paths([str(path) for path in paths]):
        print(f"Refusing real people's scans: {', '.join(refused)}", file=sys.stderr)
        return 2
    found: list[dict[str, float]] = []
    for path in bodies:
        try:
            found.append(measure(read_body(path)))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            print(f"{path}: cannot be measured: {error}", file=sys.stderr)
            return 2

    spread = {k: max(f[k] for f in found) - min(f[k] for f in found) for k in MEASURES}
    repeats = len(bodies) > 1
    over = [k for k in MEASURES if spread[k] > REPEAT_LIMIT_MM]
    if args.out:
        report = {
            "bodies": [
                {"file": path.name, "mm": {k: round(v, 1) for k, v in figures.items()}}
                for path, figures in zip(bodies, found, strict=True)
            ],
            "spreadMm": {k: round(v, 1) for k, v in spread.items()} if repeats else None,
            "spreadLimitMm": REPEAT_LIMIT_MM,
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for path, figures in zip(bodies, found, strict=True):
        shown = ", ".join(f"{name} {value:.0f} mm" for name, value in figures.items())
        print(f"{path.name}: {shown}")
    if repeats:
        for name in MEASURES:
            verdict = "OVER" if name in over else "ok  "
            print(f"{verdict} {name}: spread {spread[name]:.1f} mm (limit {REPEAT_LIMIT_MM:g})")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
