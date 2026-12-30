"""
A contact sheet of a synthetic body before and after scripts/scan_damage.py.
The top row is the whole body, clean and damaged, front and back; the second
row is each seen from under the floor (the soles and the crotch) and both
hands close up from outside the body. Where a hole lets the inside of the body
show, it is red, so a hole never reads as a shadow.

  python scripts/scan_sheet.py --clean <clean.glb> --damaged <damaged.glb>
      --body <rigged ANNY glb> --out <png>

No face is ever drawn, synthetic or not: every panel draws only faces wholly
below the base of the neck, and the sheet says so. The cut is the lowest vertex
of --body that follows a head or neck joint. What is drawn is checked, not
trusted: each drawn vertex of the clean body must lie within NEAR_M of the
surface of --body below the cut, and each drawn vertex of the damaged body
within NEAR_M of the clean body's drawn vertices. Anything else is refused, so
all three files must hold one body in one place, as scan_damage.py writes them.

Points are spread over the surface and the nearest one on each pixel is kept.
For synthetic bodies only: a path in a folder where real people's scans are kept
(REAL_SCANS in blender.py) is refused, but a real scan elsewhere is not
recognised.
"""

# numpy's own stubs leave parts of many functions' types unknown.
# pyright: reportUnknownMemberType=false

from __future__ import annotations

import argparse
import struct
import sys
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from blender import personal_paths
from scan_damage import BoolArray, FloatArray, IntArray, Mesh, Record, nearest, read_mesh
from shape_change import distance_to_surface
from surface_check import chunks, values

Image = npt.NDArray[np.uint8]  # height x width x 3, RGB
Vector = tuple[float, float, float]
Box = tuple[FloatArray, FloatArray]  # the lowest and the highest corner
# Across and up of the centre, then the metres shown across and up.
Window = tuple[float, float, float, float]

FRONT: Vector = (0.0, 0.0, 1.0)
BACK: Vector = (0.0, 0.0, -1.0)
BELOW: Vector = (0.0, -1.0, 0.0)
UP: Vector = (0.0, 1.0, 0.0)
FORWARD: Vector = (0.0, 0.0, 1.0)

HEAD_JOINTS = ("head", "neck", "eye")  # ANNY's joints above the base of the neck
HAND_JOINTS = ("wrist", "metacarpal", "finger")  # ANNY's joints of a hand
PAD_M = 0.015  # room around a hand's box
MARGIN_M = 0.03  # room around the body in a panel
NEAR_M = 0.01  # how far a drawn vertex may lie from the body it must belong to; pairs reach 4 mm
BODY_HEIGHT = 640  # pixels from the floor to the neck in the sheet's top row
LOWER_HEIGHT = 300  # pixels of the sheet's second row
LABEL = 22  # pixels of the band that names each panel
POINTS_PER_PIXEL = 4.0  # surface points drawn per pixel of surface area
MAX_POINTS = 4_000_000
PAPER, BAND, INK = 255, 205, 0  # greys: background, the band under a name, text
HOLE = (205, 30, 30)  # the inside of the body, seen through a hole
NOTE = "HEAD BLANKED ABOVE THE NECK: NO FACE IS RENDERED"
LEGEND = "RED: THE INSIDE OF THE BODY, SEEN THROUGH A HOLE"
NAMES = ("CLEAN FRONT", "CLEAN BACK", "DAMAGED FRONT", "DAMAGED BACK",
         "CLEAN FROM BELOW", "DAMAGED FROM BELOW", "CLEAN HANDS", "DAMAGED HANDS")  # fmt: skip
# Capital letters five dots wide and seven high, a row of bits per line.
FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    ":": "00000 00100 00100 00000 00100 00100 00000",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "W": "10001 10001 10001 10101 10101 11011 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    ",": "00000 00000 00000 00000 00100 00100 01000",
}


@dataclass
class Rig:
    """A rigged body's surface, and the joint each of its vertices follows most.
    `above` marks the joints of the head and neck and every joint below them in
    the rig's tree, such as a jaw."""

    points: FloatArray
    triangles: IntArray
    names: list[str]
    above: BoolArray
    strongest: IntArray

    def cut(self) -> float:
        """The height of the lowest vertex that follows the head or the neck."""
        head = self.points[self.above[self.strongest], 1]
        if not len(head):
            raise ValueError("--body has no vertex that follows a head or neck joint")
        return float(head.min())

    def hands(self) -> list[Box]:
        """The box around each hand, from the wrist to the fingertips, ordered
        from -X to +X."""
        boxes: list[Box] = []
        for side in (".L", ".R"):
            hand = np.array([n.startswith(HAND_JOINTS) and n.endswith(side) for n in self.names])
            p = self.points[hand[self.strongest]]
            if not len(p):
                raise ValueError("--body has no vertex that follows a hand's joints")
            boxes.append((p.min(0) - PAD_M, p.max(0) + PAD_M))
        return sorted(boxes, key=lambda b: float(b[0][0]))


def read_rig(path: Path) -> Rig:
    """The skinned surface of a glTF binary and its rig."""
    gltf, blob = chunks(path.read_bytes())
    if not gltf.get("skins"):
        raise ValueError("--body has no rig")
    nodes: list[Record] = gltf["nodes"]
    joints: list[int] = gltf["skins"][0]["joints"]
    names = [str(nodes[j].get("name", "")) for j in joints]
    above = {j for j, name in zip(joints, names, strict=True) if name.startswith(HEAD_JOINTS)}
    waiting = list(above)
    while waiting:
        new = set(nodes[waiting.pop()].get("children", [])) - above
        above |= new
        waiting += new
    points: list[FloatArray] = []
    triangles: list[IntArray] = []
    strongest: list[IntArray] = []
    offset = 0
    for mesh in gltf["meshes"]:
        for prim in mesh["primitives"]:
            attributes = prim["attributes"]
            if "JOINTS_0" not in attributes or "WEIGHTS_0" not in attributes:
                continue
            follows = values(gltf, blob, attributes["JOINTS_0"]).astype(np.int64)
            weights = values(gltf, blob, attributes["WEIGHTS_0"])
            points.append(values(gltf, blob, attributes["POSITION"]).astype(np.float64))
            index = values(gltf, blob, prim["indices"]).astype(np.int64).reshape(-1, 3)
            triangles.append(index + offset)
            strongest.append(follows[np.arange(len(follows)), weights.argmax(1)])
            offset += len(points[-1])
    if not points:
        raise ValueError("--body has no rig")
    return Rig(
        np.vstack(points),
        np.vstack(triangles),
        names,
        np.array([j in above for j in joints]),
        np.concatenate(strongest),
    )


def check_no_face(clean: Mesh, damaged: Mesh, rig: Rig) -> float:
    """The height every panel is cut at, once it is certain that nothing drawn
    below it belongs to a head: raises ValueError when it is not."""
    for name, points in (
        ("--clean", clean.points),
        ("--damaged", damaged.points),
        ("--body", rig.points),
    ):
        if not np.isfinite(points).all():
            raise ValueError(f"{name} has a vertex without a place")
    cut = rig.cut()
    body = rig.triangles[(rig.points[rig.triangles][:, :, 1] <= cut).any(1)]
    drawn = [
        mesh.points[np.unique(mesh.triangles[below_neck(mesh, cut)])] for mesh in (clean, damaged)
    ]
    if not len(body) or not len(drawn[0]):
        raise ValueError("nothing lies below the neck of --body")
    # In mm, as shape_change.py measures.
    if distance_to_surface(drawn[0] * 1000, (rig.points * 1000, body)).max() > NEAR_M * 1000:
        raise ValueError("the clean body is not --body in the same place")
    if len(drawn[1]) and nearest(drawn[1], drawn[0])[0].max() > NEAR_M:
        raise ValueError("the damaged body is not the clean one in the same place")
    return cut


def sample_surface(mesh: Mesh, density: float) -> tuple[FloatArray, FloatArray]:
    """Points spread evenly over the surface, `density` to the square metre, and
    the unit normals of the faces they lie on. The same ones every time."""
    a, b, c = (mesh.points[mesh.triangles[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    length = np.linalg.norm(cross, axis=1)
    if not length.sum() > 0:
        return np.empty((0, 3)), np.empty((0, 3))
    count = int(np.clip(density * length.sum() / 2, 20_000, MAX_POINTS))
    rng = np.random.default_rng(0)
    face = np.searchsorted(np.cumsum(length) / length.sum(), rng.random(count), side="right")
    face = np.minimum(face, len(length) - 1)
    u, v = rng.random(count), rng.random(count)
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    a, b, c = a[face], b[face], c[face]
    normal = cross[face] / np.where(length[face] == 0, 1.0, length[face])[:, None]
    return a + u[:, None] * (b - a) + v[:, None] * (c - a), normal


def project(
    points: FloatArray, toward: Vector, up: Vector
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Across, up and depth of each point, for a viewer standing at `toward`
    (a unit vector from the body to the viewer) with `up` up the picture.
    A smaller depth is nearer the viewer."""
    right = np.cross(np.array(up), np.array(toward))
    return points @ right, points @ np.array(up), -(points @ np.array(toward))


def render(
    mesh: Mesh, keep: BoolArray, toward: Vector, up: Vector, window: Window, size: tuple[int, int]
) -> Image:
    """An orthographic RGB picture of the faces in `keep`, seen from `toward`,
    `window` scaled to fit `size` (width, height in pixels).

    Each pixel shows the nearest surface point that falls on it. The outside
    of the body is grey, shaded by how squarely it faces the viewer, and each
    of its points covers three pixels by three, so no gap between points lets the
    far side through. The inside of the body, which shows only through a hole,
    is red and covers its own pixel only, so it never spills past an outline."""
    width, height = size
    image = np.full((height, width, 3), PAPER, dtype=np.uint8)
    across, upward, span_across, span_up = window
    scale = min(width / span_across, height / span_up)  # pixels per metre
    body = Mesh(mesh.points, mesh.triangles[keep])
    where, normal = sample_surface(body, POINTS_PER_PIXEL * scale**2)
    u, v, depth = project(where, toward, up)
    facing = normal @ np.array(toward)
    x = np.floor((u - across) * scale + width / 2).astype(np.int64)
    y = np.floor(height / 2 - (v - upward) * scale).astype(np.int64)
    outside = facing > 0
    grey = (70 + 170 * np.clip(facing, 0, 1)).astype(np.uint8)
    colour = np.where(outside[:, None], np.repeat(grey[:, None], 3, 1),
                      np.array(HOLE, dtype=np.uint8)[None])  # fmt: skip
    # Outside points cover the three pixels by three around them; inside points
    # their own pixel.
    lit = np.flatnonzero(outside)
    xs, ys, ks = [x], [y], [np.arange(len(x))]
    for dx, dy in ((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy):
        xs.append(x[lit] + dx)
        ys.append(y[lit] + dy)
        ks.append(lit)
    x, y, k = np.concatenate(xs), np.concatenate(ys), np.concatenate(ks)
    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    pixel, k = (y * width + x)[ok], k[ok]
    if not len(pixel):
        return image
    order = np.lexsort((depth[k], pixel))  # by pixel, the nearest first
    pixel, k = pixel[order], k[order]
    first = np.r_[True, pixel[1:] != pixel[:-1]]
    image.reshape(-1, 3)[pixel[first]] = colour[k[first]]
    return fill_gaps(image)


def fill_gaps(image: Image) -> Image:
    """Fills each blank pixel that has at least five drawn neighbours of eight
    with the colour of one of them: a gap between points inside a hole, which
    the inside's single-pixel points can leave. A blank pixel along an outline
    has at most four drawn neighbours and stays blank."""
    blank = (image == PAPER).all(2)
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), constant_values=PAPER)
    drawn = ~np.pad(blank, 1, constant_values=True)
    height, width = blank.shape
    count = np.zeros(blank.shape, dtype=np.int64)
    fill = image.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                near = drawn[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
                count += near
                fill[near] = padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width][near]
    out = image.copy()
    gap = blank & (count >= 5)
    out[gap] = fill[gap]
    return out


def below_neck(mesh: Mesh, neck: float) -> BoolArray:
    """The faces wholly below the height `neck`: the only ones any panel draws."""
    return (mesh.points[mesh.triangles][:, :, 1] <= neck).all(1)


def body_box(frame: Mesh, neck: float) -> Box:
    """The box around `frame` (the clean body) from the floor to the height
    `neck`, with MARGIN_M of room at the sides and below: every panel of the body
    is cropped to it, so the clean and damaged panels line up."""
    p = frame.points[frame.points[:, 1] <= neck]
    low, high = p.min(0) - MARGIN_M, p.max(0) + MARGIN_M
    high[1] = neck
    return low, high


def whole_body(mesh: Mesh, box: Box, toward: Vector, size: tuple[int, int]) -> Image:
    """The body from the front or from behind, from the floor to the neck and
    nothing above it."""
    low, high = box
    across, upward, _ = project((low + high)[None] / 2, toward, UP)
    window = (float(across[0]), float(upward[0]), float(high[0] - low[0]), float(high[1] - low[1]))
    return render(mesh, below_neck(mesh, float(high[1])), toward, UP, window, size)


def from_below(mesh: Mesh, box: Box, size: tuple[int, int]) -> Image:
    """The body seen from under the floor, its front at the top: the soles
    and the crotch."""
    low, high = box
    across, upward, _ = project((low + high)[None] / 2, BELOW, FORWARD)
    window = (float(across[0]), float(upward[0]), float(high[0] - low[0]), float(high[2] - low[2]))
    return render(mesh, below_neck(mesh, float(high[1])), BELOW, FORWARD, window, size)


def hands(mesh: Mesh, boxes: Sequence[Box], neck: float, size: tuple[int, int]) -> Image:
    """Each hand seen from outside the body, side by side. Only the faces in a
    hand's box are drawn, so the thigh does not stand in the way; the sliver of it
    that lies inside the box shows behind the hand."""
    width, height = size
    image = np.full((height, width, 3), PAPER, dtype=np.uint8)
    middle = (mesh.points[:, 0].max() + mesh.points[:, 0].min()) / 2
    corners = mesh.points[mesh.triangles]
    for slot, (low, high) in enumerate(boxes):
        keep = ((corners >= low) & (corners <= high)).all((1, 2)) & below_neck(mesh, neck)
        toward = (1.0 if (low[0] + high[0]) / 2 > middle else -1.0, 0.0, 0.0)
        across, upward, _ = project((low + high)[None] / 2, toward, UP)
        window = (
            float(across[0]),
            float(upward[0]),
            float(high[2] - low[2]),
            float(high[1] - low[1]),
        )
        half = render(mesh, keep, toward, UP, window, (width // 2, height))
        image[:, slot * (width - width // 2) : slot * (width - width // 2) + width // 2] = half
    return image


def write_text(image: Image, text: str, x: int, y: int, dot: int = 2) -> None:
    """Writes capital letters into the image, its top left corner at (x, y)."""
    for letter in text:
        rows = FONT[letter].split()
        for r, row in enumerate(rows):
            for c, bit in enumerate(row):
                if bit == "1":
                    image[y + r * dot : y + (r + 1) * dot, x + c * dot : x + (c + 1) * dot] = INK
        x += 6 * dot


def labelled(image: Image, name: str) -> Image:
    """The panel under a band that names it."""
    band = np.full((LABEL, image.shape[1], 3), BAND, dtype=np.uint8)
    write_text(band, name, 6, 4)
    return np.vstack([band, image])


def sheet(
    clean: Mesh,
    damaged: Mesh,
    rig: Rig,
    body_height: int = BODY_HEIGHT,
    lower_height: int = LOWER_HEIGHT,
) -> Image:
    """Eight named panels in two rows under two lines of text: the head is
    blanked, and red is the inside of the body. The top row is cropped to the
    clean body from the floor to the neck; the second row has the same panel
    width."""
    neck = check_no_face(clean, damaged, rig)
    box = body_box(clean, neck)
    low, high = box
    width = int(np.ceil(body_height * (high[0] - low[0]) / (high[1] - low[1])))
    width += width % 2
    top_size, lower_size = (width, body_height), (width, lower_height)
    boxes = rig.hands()
    pictures = [
        whole_body(clean, box, FRONT, top_size),
        whole_body(clean, box, BACK, top_size),
        whole_body(damaged, box, FRONT, top_size),
        whole_body(damaged, box, BACK, top_size),
        from_below(clean, box, lower_size),
        from_below(damaged, box, lower_size),
        hands(clean, boxes, neck, lower_size),
        hands(damaged, boxes, neck, lower_size),
    ]
    panels = [labelled(p, name) for p, name in zip(pictures, NAMES, strict=True)]
    rows: list[Image] = []
    for row in (panels[:4], panels[4:]):
        gap = np.full((row[0].shape[0], 4, 3), PAPER, dtype=np.uint8)
        rows.append(np.hstack([part for p in row for part in (p, gap)][:-1]))
    head = np.full((34, rows[0].shape[1], 3), PAPER, dtype=np.uint8)
    write_text(head, NOTE, 6, 2)
    write_text(head, LEGEND, 6, 18)
    head[18:32, : 6 * 2 * 3] = np.where(
        head[18:32, : 6 * 2 * 3] == INK, HOLE, head[18:32, : 6 * 2 * 3]
    )
    between = np.full((6, rows[0].shape[1], 3), PAPER, dtype=np.uint8)
    return np.vstack([head, rows[0], between, rows[1]])


def write_png(path: Path, image: Image) -> None:
    """An 8-bit RGB PNG."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    height, width, _ = image.shape
    rows = b"".join(b"\0" + row.tobytes() for row in image)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draws a synthetic body before and after damage.")
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--damaged", type=Path, required=True)
    parser.add_argument(
        "--body", type=Path, required=True, help="the rigged body the pair was made from"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths: list[Path] = [args.clean, args.damaged, args.body, args.out]
    if refused := personal_paths([str(path) for path in paths]):
        print(f"Refusing real people's scans: {', '.join(refused)}", file=sys.stderr)
        return 2
    try:
        clean, damaged, rig = read_mesh(args.clean), read_mesh(args.damaged), read_rig(args.body)
        image = sheet(clean, damaged, rig, BODY_HEIGHT, LOWER_HEIGHT)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_png(args.out, image)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        print(f"cannot be drawn: {error}", file=sys.stderr)
        return 2
    print(f"scan_sheet: wrote {args.out}, nothing drawn above the neck")
    return 0


if __name__ == "__main__":
    sys.exit(main())
