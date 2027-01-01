"""
Fits ANNY to one CT's anatomy: the organs and skeleton keep their true size,
shape and place, and the ANNY body is scaled, placed and posed until its joints
sit on the skeleton's. assemble.py does the opposite: it scales the anatomy to
fit the body. Blender 5.2.x, headless; run it through scripts/blender.py, which
checks the Blender version and refuses personal data:

  python scripts/blender.py fit-body --body <glb> --ct <glb> --outline <glb> \
      --out <glb> --report <json>

Inputs (after `--`), the same as assemble.py's:
  --body <glb>        a rigged ANNY body from scripts/bake_anny.py
  --ct <glb>          the CT structures from mesh.py --set reference
  --outline <glb>     the CT's trunk outline from the same run (measured, never exported)
  [--landmarks <glb>] the femurs and humeri the scan cut, from the same run, for
                      their joint centres (measured, never exported)
  --out <glb>         ANNY's skin and skeleton in the CT's pose, plus the CT nodes
  --report <json>     how far each joint was and is from the CT's, and notes
  [--render-dir <dir> --render-name <stem>]   front, three-quarter and trunk renders
  --self-check        instead of a fit: fits a small synthetic body to a synthetic
                      skeleton whose size, turn and pose are known

Steps:
1. Scale ANNY by one factor: the geometric mean of three ratios to the CT, the
   rise from the hip to the shoulder joints and the trunk's width and depth
   halfway up it. Turn it about the vertical so that the lines through both hips
   agree, put its hips at the CT's height, and centre its trunk on the CT's trunk
   outline. The report's "before" is measured here.
2. Turn each spine joint from spine05 to neck01 so that the next joint lies in
   the direction the CT's spine takes at that height. The CT's spine is the line
   through the sacrum's thirds and the vertebrae's centroids. Directions, not
   points: the vertebral bodies lie behind the line through ANNY's joints.
3. Turn clavicle and shoulder01 until the shoulder joint reaches the humeral head
   (cyclic coordinate descent), and move each hip joint onto the femoral head:
   ANNY's hips sit wider than anatomical joint centres. A hip's "after" is
   therefore zero by construction and says nothing about the fit; a shoulder's
   and the spine's do.
4. Turn each upper arm along the humerus's shaft where at least 15 cm of the bone
   was scanned.
5. Make that pose the rest pose, in skin and skeleton, and attach each CT node to
   an ANNY bone as assemble.py does, without moving it.

A femur or humerus the scan missed gives no joint: that side takes the other
side's, mirrored, and the report says so. mesh.py leaves out a bone whose head the
scan cut, since it would put its joint in the wrong place. Elbows, hands, knees and ankles are not
posed: their bones are not in the CT's meshes.
The CT was taken lying down, so the pose is a lying person's. No randomness; the
same inputs give the same file.
"""

from __future__ import annotations

import math
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from assemble import (  # noqa: E402
    FEMUR,
    HUMERUS,
    LEVELS,
    SLAB,
    attach,
    credit_line,
    export_body,
    femoral_head,
    humeral_head,
    import_landmarks,
    import_parts,
    inside_share,
    joint,
    render_views,
    section,
    skin_material,
    skin_tree,
    trunk_points,
)
from mathutils import Matrix, Quaternion, Vector  # noqa: E402
from twinblend.blender_env import (  # noqa: E402
    bake_world,
    coords,
    empty_scene,
    glb_asset,
    option,
    require_blender,
    rounded,
    script_args,
    sha256,
    write_json,
)

from structures import SKELETON  # noqa: E402
from surface_check import chunks, values  # noqa: E402

# Each spine joint that is posed, and the next joint up, which gives its direction.
# Not Blender's bone tips: the importer puts them along the bone's own axis, which
# in ANNY points up to 7 degrees away from the next joint.
SPINE_NEXT = {
    "spine05": "spine04", "spine04": "spine03", "spine03": "spine02", "spine02": "spine01",
    "spine01": "neck01", "neck01": "neck02",
}  # fmt: skip
VERTEBRAE = [
    s.term.replace(":", "_") for s in SKELETON if s.label.startswith("vertebrae_")
]  # C1 down to L5
SACRUM = "FMA_16202"
MIN_HUMERUS_M = 0.15  # of humerus needed to pose the upper arm along it
SHAFT_FROM_M = 0.06  # below a humerus's top its shaft starts: a head is up to 56 mm tall
ROUNDS = 50  # of coordinate descent at a shoulder, at most
REACHED_M = 1e-4  # a shoulder joint this near its humeral head is there

Joints = dict[str, np.ndarray]


class Unfit(Exception):
    """Why these inputs cannot be fitted."""


def place(armature: bpy.types.Object, bone: str) -> np.ndarray:
    """Where a posed bone's joint is, in the world."""
    return np.array(armature.matrix_world @ armature.pose.bones[bone].head)


def between(points: Joints, bone: str) -> np.ndarray:
    return (points[f"{bone}.L"] + points[f"{bone}.R"]) / 2


def change(armature: bpy.types.Object, bone: str, world: Matrix) -> None:
    """Applies a world transform to a posed bone and all that hangs on it."""
    pose = armature.pose.bones[bone]
    pose.matrix = armature.matrix_world.inverted() @ world @ armature.matrix_world @ pose.matrix
    bpy.context.view_layer.update()


def turn_to(armature: bpy.types.Object, bone: str, end: str, towards: np.ndarray) -> None:
    """Turns a bone about its joint so that the joint `end` lies in the direction `towards`."""
    head = Vector(place(armature, bone))
    now, wanted = Vector(place(armature, end)) - head, Vector(towards)
    if now.length < 1e-9 or wanted.length < 1e-9:
        return
    turn = now.rotation_difference(wanted).to_matrix().to_4x4()
    change(armature, bone, Matrix.Translation(head) @ turn @ Matrix.Translation(-head))


def ct_joints(bones: dict[str, np.ndarray]) -> tuple[Joints, list[str]]:
    """The CT's hip and shoulder joint centres, and a note for each one mirrored."""
    femurs = [bones[n] for n in FEMUR if n in bones]
    if not femurs:
        raise Unfit("the CT has no femur")
    if len(femurs) == 2:
        midline = float(np.mean([f[:, 0].mean() for f in femurs]))
    else:  # one femur does not show where the middle is; the spine does
        spine = [bones[n] for n in (SACRUM, *VERTEBRAE) if n in bones]
        if not spine:
            raise Unfit("the CT has one femur and no spine, so its midline is unknown")
        midline = float(np.mean([s[:, 0].mean() for s in spine]))
    found: Joints = {}
    notes = []
    for table, bone, centre in (
        (FEMUR, "upperleg01", femoral_head),
        (HUMERUS, "upperarm01", humeral_head),
    ):
        here = {side: centre(bones[n], midline) for n, side in table.items() if n in bones}
        if not here:
            raise Unfit(f"the CT has no bone for the {bone} joints")
        for side, other in (("L", "R"), ("R", "L")):
            if side not in here:
                here[side] = here[other] * [-1, 1, 1] + [2 * midline, 0, 0]
                notes.append(f"{bone}.{side}: no bone in the CT; mirrored from the other side")
            found[f"{bone}.{side}"] = here[side]
    return found, notes


def spine_curve(bones: dict[str, np.ndarray]) -> np.ndarray:
    """The line of the CT's spine, from the bottom up: the sacrum's lower, middle and
    upper thirds, then each vertebra's centroid."""
    points = []
    if SACRUM in bones:
        sacrum = bones[SACRUM]
        low, high = sacrum[:, 2].min(), sacrum[:, 2].max()
        third = np.minimum(3 * (sacrum[:, 2] - low) / max(high - low, 1e-9), 2).astype(int)
        points += [sacrum[third == k].mean(0) for k in range(3) if (third == k).any()]
    points += [bones[n].mean(0) for n in VERTEBRAE if n in bones]
    curve = np.array(points).reshape(-1, 3)
    return curve[np.argsort(curve[:, 2], kind="stable")]


def on_curve(curve: np.ndarray, height: float) -> np.ndarray | None:
    """The spine's point at a height, or None above or below the CT's spine."""
    if len(curve) < 2 or not curve[0, 2] <= height <= curve[-1, 2]:
        return None
    return np.array([np.interp(height, curve[:, 2], curve[:, k]) for k in range(3)])


def spine_directions(
    armature: bpy.types.Object, curve: np.ndarray, in_ct: Callable[[float], float]
) -> Joints:
    """For each spine joint the CT covers, the direction its spine takes there."""
    wanted = {}
    for bone, above in SPINE_NEXT.items():
        ends = [on_curve(curve, in_ct(place(armature, b)[2])) for b in (bone, above)]
        if ends[0] is not None and ends[1] is not None:
            way = ends[1] - ends[0]
            if np.linalg.norm(way) > 1e-6:
                wanted[bone] = way / np.linalg.norm(way)
    return wanted


def spine_angle(armature: bpy.types.Object, wanted: Joints) -> float | None:
    """The mean angle in degrees between ANNY's spine and the CT's."""
    angles = [
        math.degrees(Vector(place(armature, SPINE_NEXT[b]) - place(armature, b)).angle(Vector(way)))
        for b, way in wanted.items()
    ]
    return round(float(np.mean(angles)), 2) if angles else None


def reach_shoulder(armature: bpy.types.Object, side: str, target: np.ndarray) -> None:
    """Turns the clavicle and shoulder01 until the shoulder joint is at the target,
    or as near as their lengths allow."""
    end = f"upperarm01.{side}"
    for _ in range(ROUNDS):
        for bone in (f"shoulder01.{side}", f"clavicle.{side}"):
            if np.linalg.norm(place(armature, end) - target) < REACHED_M:
                return
            turn_to(armature, bone, end, target - place(armature, bone))


def humerus_way(points: np.ndarray) -> tuple[np.ndarray, float]:
    """The direction of a humerus, shoulder to elbow, and how much of it was scanned.
    The direction is the shaft's: the head sits beside its line and would tilt it."""
    height = points[:, 2]
    shaft = points[height < height.max() - SHAFT_FROM_M]
    if len(shaft) < 3:  # the head alone: too short to pose by, whatever its direction
        return np.array([0.0, 0.0, -1.0]), float(np.ptp(height))
    way = np.linalg.svd(shaft - shaft.mean(0), full_matrices=False)[2][0]
    return (way if way[2] < 0 else -way), float(np.ptp(points @ way))


def rest_here(armature: bpy.types.Object, skin: bpy.types.Object) -> None:
    """Makes the pose the rest pose, in the skin and in the skeleton."""
    bpy.context.view_layer.objects.active = skin
    for modifier in list(skin.modifiers):
        if modifier.type == "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=modifier.name)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    skin.modifiers.new("armature", "ARMATURE").object = armature
    bpy.context.view_layer.update()


def fit(
    body_path: str, ct_path: str, outline_path: str, out: str, landmarks_path: str | None = None
) -> tuple[dict, bpy.types.Object, list]:
    """Fits the body, writes it to `out`, and gives the report, the skin and the CT nodes."""
    credit = credit_line(ct_path, body_path)
    empty_scene()
    armature, skin, ct, outline = import_parts(body_path, ct_path, outline_path)
    bpy.context.view_layer.update()
    bones = {o.name: coords(o) for o in ct}
    if landmarks_path:
        bones |= import_landmarks(landmarks_path)
    trunk = coords(outline)
    bpy.data.objects.remove(outline)  # measured only; never exported or rendered
    targets, notes = ct_joints(bones)

    def anny() -> Joints:
        return {k: place(armature, k) for k in targets}

    def misses() -> dict[str, float]:
        return {k: round(float(np.linalg.norm(v - targets[k])), 4) for k, v in anny().items()}

    # 1. Scale, turn and place.
    hips = between(targets, "upperleg01")
    rise = float(between(targets, "upperarm01")[2] - hips[2])
    rest = anny()
    rest_hips = between(rest, "upperleg01")
    rest_rise = float(between(rest, "upperarm01")[2] - rest_hips[2])
    if rise <= 0:
        raise Unfit("the CT's shoulders are not above its hips")
    width, depth, _ = section(trunk, hips[2] + rise / 2, SLAB)
    rest_width, rest_depth, _ = section(trunk_points(skin), rest_hips[2] + rest_rise / 2, SLAB)
    ratios = {"rise": rise / rest_rise, "width": width / rest_width, "depth": depth / rest_depth}
    scale = float(np.exp(np.mean(np.log(list(ratios.values())))))
    armature.scale = (scale, scale, scale)
    across = {k: p["upperleg01.L"] - p["upperleg01.R"] for k, p in (("ct", targets), ("me", rest))}
    turn = math.atan2(across["ct"][1], across["ct"][0]) - math.atan2(
        across["me"][1], across["me"][0]
    )
    turn = math.remainder(turn, 2 * math.pi)
    # Not armature.rotation_euler: the importer leaves the object in quaternion mode.
    armature.rotation_mode = "XYZ"
    armature.rotation_euler = (0, 0, turn)
    bpy.context.view_layer.update()
    armature.location += Vector(hips - between(anny(), "upperleg01"))
    bpy.context.view_layer.update()
    mine = trunk_points(skin)
    heights = [hips[2] + f * rise for f in LEVELS]
    offset = np.mean(
        [section(trunk, z, SLAB)[2] - section(mine, z, SLAB)[2] for z in heights], axis=0
    )
    armature.location += Vector((*offset, 0))
    bpy.context.view_layer.update()
    before = misses()

    # 2. The spine, from the pelvis up. Heights are matched as a share of the rise.
    low = between(anny(), "upperleg01")[2]
    high = between(anny(), "upperarm01")[2]
    wanted = spine_directions(
        armature, spine_curve(bones), lambda z: hips[2] + (z - low) / (high - low) * rise
    )
    spine_before = spine_angle(armature, wanted)
    for bone, way in wanted.items():
        turn_to(armature, bone, SPINE_NEXT[bone], way)
    if missing := [b for b in SPINE_NEXT if b not in wanted]:
        notes.append(f"spine not posed where the CT has none: {', '.join(missing)}")

    # 3. The shoulders and the hips.
    for side in "LR":
        reach_shoulder(armature, side, targets[f"upperarm01.{side}"])
        hip = f"upperleg01.{side}"
        move = Matrix.Translation(Vector(targets[hip] - place(armature, hip)))
        change(armature, hip, move)

    # 4. The upper arms.
    posed_arms = []
    for name, side in HUMERUS.items():
        way, length = humerus_way(bones[name]) if name in bones else (np.zeros(3), 0.0)
        if length < MIN_HUMERUS_M:
            notes.append(f"upperarm01.{side} not posed: {length * 100:.0f} cm of humerus in the CT")
            continue
        turn_to(armature, f"upperarm01.{side}", f"lowerarm01.{side}", way)
        posed_arms.append(side)
    after, spine_after = misses(), spine_angle(armature, wanted)

    # 5. The pose becomes the rest pose, and the CT's nodes follow its bones.
    rest_here(armature, skin)
    tree = skin_tree(skin)
    if inside_share(np.array([joint(armature, "spine03")]), tree) < 1:
        raise Unfit("spine03 is not inside the skin, or the skin's normals do not point outward")
    followed = attach(ct, armature)
    inside = {o.name: round(inside_share(bones[o.name][::4], tree), 3) for o in ct}
    skin.data.materials.clear()
    skin.data.materials.append(skin_material())
    for o in ct:
        o.data.shade_smooth()
    export_body([armature, skin, *ct], out, credit)
    report = {
        "method": "the anatomy keeps its true size and place; ANNY is scaled, placed and posed",
        "body": Path(body_path).name,
        "bodySha256": sha256(body_path),
        "ct": Path(ct_path).name,
        "ctSha256": sha256(ct_path),
        "output": Path(out).name,
        "outputSha256": sha256(out),
        "blender": bpy.app.version_string,
        "copyright": credit,
        "annyScale": round(scale, 4),
        "scaleRatios": {k: round(v, 4) for k, v in ratios.items()},
        "annyTurnDeg": round(math.degrees(turn), 2),
        "outlineOffsetM": rounded(offset),
        "jointResidualM": {k: {"before": before[k], "after": after[k]} for k in sorted(targets)},
        "spineAngleDeg": {"before": spine_before, "after": spine_after},
        "posedArms": posed_arms,
        "notes": notes,
        "meanInsideSkin": round(float(np.mean(list(inside.values()))), 3),
        "nodes": {n: {"bone": followed[n], "insideSkin": inside[n]} for n in sorted(followed)},
    }
    return report, skin, ct


def main() -> int:
    args = script_args()
    body_path, ct_path = option(args, "--body"), option(args, "--ct")
    outline_path, landmarks_path = option(args, "--outline"), option(args, "--landmarks")
    out, report_path = option(args, "--out"), option(args, "--report")
    if not (body_path and ct_path and outline_path and out and report_path):
        sys.stderr.write("fit_body.py needs --body, --ct, --outline, --out and --report.\n")
        return 2
    try:
        report, skin, ct = fit(body_path, ct_path, outline_path, out, landmarks_path)
    except (Unfit, ValueError) as problem:  # section() raises ValueError on a sparse outline
        sys.stderr.write(f"{Path(ct_path).name} cannot be fitted: {problem}.\n")
        return 1
    write_json(report_path, report)
    print(f"ANNY scaled by {report['annyScale']}, turned {report['annyTurnDeg']} degrees")
    for name, miss in report["jointResidualM"].items():
        print(f"  {name}: {miss['before'] * 100:.1f} -> {miss['after'] * 100:.1f} cm")
    spine = report["spineAngleDeg"]
    print(f"  spine: {spine['before']} -> {spine['after']} degrees (mean per joint)")
    print(f"  inside the skin: {report['meanInsideSkin']:.1%}")
    for note in report["notes"]:
        print(f"  {note}")
    if folder := option(args, "--render-dir"):
        render_views(folder, option(args, "--render-name", Path(out).stem), skin, ct)
    return 0


# The self-check's body: ANNY's own joint places, rounded, in Blender's frame.
CHECK_JOINTS = {
    "root": (None, (0, 0, 0.945)),
    "pelvis.L": ("root", (0, 0, 0.945)),
    "upperleg01.L": ("pelvis.L", (0.105, 0.006, 0.933)),
    "spine05": ("root", (0, 0, 0.945)),
    "spine04": ("spine05", (0, 0.044, 1.023)),
    "spine03": ("spine04", (0, 0.021, 1.094)),
    "spine02": ("spine03", (0, 0.008, 1.191)),
    "spine01": ("spine02", (0, 0.009, 1.344)),
    "neck01": ("spine01", (0, -0.012, 1.505)),
    "neck02": ("neck01", (0, -0.027, 1.547)),
    "neck03": ("neck02", (0, -0.037, 1.584)),
    "clavicle.L": ("spine01", (0.025, -0.023, 1.427)),
    "shoulder01.L": ("clavicle.L", (0.103, -0.026, 1.441)),
    "upperarm01.L": ("shoulder01.L", (0.17, -0.02, 1.404)),
    "lowerarm01.L": ("upperarm01.L", (0.231, -0.028, 1.133)),
}
CHECK_SCALE, CHECK_TURN = 1.08, 4.0  # what the synthetic CT's owner is to ANNY
CHECK_SHIFT = np.array([0.03, -0.05, -0.4])


def mirrored(name: str | None) -> str | None:
    return name and name.replace(".L", ".R")


def check_mesh(name: str, points: np.ndarray, faces: list) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in points], [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def check_tube(name: str, centre: np.ndarray, radii: np.ndarray) -> bpy.types.Object:
    """A closed tube of elliptic rings, its normals outward: a centre and (x, y) radii per ring."""
    n = 48
    turn = np.linspace(0, 2 * math.pi, n, endpoint=False)
    circle = np.c_[np.cos(turn), np.sin(turn), np.zeros(n)]
    points = np.vstack([c + circle * [*r, 0] for c, r in zip(centre, radii, strict=True)])
    rings = len(centre)
    faces = [
        [k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i]
        for k in range(rings - 1)
        for i in range(n)
    ]
    faces += [list(range(n))[::-1], [(rings - 1) * n + i for i in range(n)]]
    return check_mesh(name, points, faces)


def check_body(path: str) -> None:
    """Writes the synthetic ANNY: a trunk that follows its spine."""
    empty_scene()
    data = bpy.data.armatures.new("rig")
    armature = bpy.data.objects.new("rig", data)
    bpy.context.scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for flip in (False, True):
        for name, (parent, head) in CHECK_JOINTS.items():
            if flip and not name.endswith(".L"):
                continue
            edit = data.edit_bones.new(mirrored(name) if flip else name)
            edit.head = Vector(head) * Vector((-1 if flip else 1, 1, 1))
            edit.tail = edit.head + Vector((0, 0, 0.05))  # tips that do not point at the next joint
            if parent:
                edit.parent = data.edit_bones[mirrored(parent) if flip else parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    heights = np.arange(0.85, 1.56, 0.01)
    skin = check_tube("skin", np.c_[np.zeros((len(heights), 2)), heights],
                      np.tile([0.15, 0.10], (len(heights), 1)))  # fmt: skip
    spine = list(SPINE_NEXT)
    joints = [CHECK_JOINTS[b][1][2] for b in spine]
    groups = [skin.vertex_groups.new(name=b) for b in spine]
    for v in skin.data.vertices:  # shared between two bones, as ANNY's skin is, so it bends
        at = float(np.interp(v.co.z, joints, range(len(spine))))
        for k in (int(at), int(at) + 1):
            if (share := 1 - abs(at - k)) > 0:
                groups[k].add([v.index], share, "REPLACE")
    skin.parent = armature
    skin.modifiers.new("armature", "ARMATURE").object = armature
    export_body([armature, skin], path, "A synthetic body")


def in_check_ct(point: np.ndarray) -> np.ndarray:
    """A place in the synthetic body, as the synthetic CT's frame has it."""
    a = math.radians(CHECK_TURN)
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return CHECK_SCALE * np.asarray(point, float) @ turn.T + CHECK_SHIFT


def check_ct(
    path: str, outline: str, without: tuple[str, ...] = (), landmarks: str | None = None
) -> tuple[Joints, Joints]:
    """Writes the synthetic CT and its outline; gives its true joints and humeri.
    With landmarks, the femurs and humeri go into that file instead.

    Its owner is ANNY 8% larger and turned by 4 degrees, with narrower hips, one
    shoulder up and one down, a bent spine, and arms that hang more steeply."""
    empty_scene()
    joints: Joints = {}
    for side, sign in (("L", 1), ("R", -1)):
        hip, shoulder = (np.array(CHECK_JOINTS[f"{b}.L"][1]) for b in ("upperleg01", "upperarm01"))
        hip = (hip - [0.02, 0, 0]) * [sign, 1, 1]
        shoulder = (shoulder + [-0.015, 0.015, 0.012 * sign]) * [sign, 1, 1]
        joints[f"upperleg01.{side}"] = in_check_ct(hip)
        joints[f"upperarm01.{side}"] = in_check_ct(shoulder)
    ways: Joints = {}
    nodes = []

    def ball(centre: np.ndarray, radius: float) -> bpy.types.Object:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=centre, segments=24,
                                             ring_count=16)  # fmt: skip
        obj = bpy.context.active_object
        bake_world([obj])
        return obj

    def add(term: str, obj: bpy.types.Object) -> None:
        obj.name = term
        obj["term"] = term.replace("_", ":", 1)
        if term in without:
            bpy.data.objects.remove(obj)
        else:
            nodes.append(obj)

    for term, side in FEMUR.items():
        add(term, ball(joints[f"upperleg01.{side}"], 0.024))
    for term, side in HUMERUS.items():
        way = np.array([0.1 if side == "L" else -0.1, 0.05, -1.0])
        ways[side] = way / np.linalg.norm(way)
        head = ball(joints[f"upperarm01.{side}"], 0.024)
        steps = np.linspace(0.05, 0.25, 9)[::-1, None]
        # As in a real humerus, the head sits beside the shaft's line, towards the body.
        beside = np.array([0.018 if side == "L" else -0.018, 0, 0])
        shaft = check_tube("shaft", joints[f"upperarm01.{side}"] + beside + steps * ways[side],
                           np.full((9, 2), 0.011))  # fmt: skip
        bpy.ops.object.select_all(action="DESELECT")
        for o in (head, shaft):
            o.select_set(True)
        bpy.context.view_layer.objects.active = head
        bpy.ops.object.join()
        add(term, head)
    # The spine: ANNY's own line, bent and leaning.
    line = np.array([CHECK_JOINTS[b][1] for b in [*SPINE_NEXT, "neck02"]])

    def on_spine(height: float) -> np.ndarray:
        up = height - 0.945
        bend = 0.04 * math.sin(6 * up)
        return in_check_ct(
            np.array([0.03 * up, np.interp(height, line[:, 2], line[:, 1]) + bend, height])
        )

    add(SACRUM, ball(on_spine(0.945), 0.03))
    for k, term in enumerate(reversed(VERTEBRAE)):
        add(term, ball(on_spine(0.98 + 0.026 * k), 0.01))
    limbs = [o for o in nodes if landmarks and o.name in (*FEMUR, *HUMERUS)]
    export_body([o for o in nodes if o not in limbs], path, "A synthetic CT, licensed CC BY 4.0")
    if landmarks:
        export_body(limbs, landmarks, "A synthetic CT, licensed CC BY 4.0")
    heights = np.arange(0.85, 1.56, 0.01)
    centres = np.array([in_check_ct(np.array([0.0, 0.0, h])) for h in heights])
    tube = check_tube("outline", centres, np.tile([0.15, 0.10], (len(heights), 1)) * CHECK_SCALE)
    export_body([tube], outline, "A synthetic CT, licensed CC BY 4.0")
    return joints, ways


def written(path: str) -> tuple[Joints, Joints, np.ndarray, float]:
    """What a GLB holds, read without Blender's importer, in Blender's frame: each
    attached mesh's vertices, each joint's place, the skin's vertices at rest, and how
    far the skeleton is from the one the skin is bound to."""
    gltf, blob = chunks(Path(path).read_bytes())
    nodes = gltf["nodes"]
    parent = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}

    def world(i: int) -> np.ndarray:
        x, y, z, w = nodes[i].get("rotation", (0, 0, 0, 1))
        here = np.array(Matrix.LocRotScale(
            Vector(nodes[i].get("translation", (0, 0, 0))), Quaternion((w, x, y, z)),
            Vector(nodes[i].get("scale", (1, 1, 1))),
        ))  # fmt: skip
        return world(parent[i]) @ here if i in parent else here

    def z_up(points: np.ndarray) -> np.ndarray:
        return points[..., [0, 2, 1]] * [1, -1, 1]

    meshes: Joints = {}
    places: Joints = {}
    skin, apart = np.empty((0, 3)), 0.0
    for i, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        parts = gltf["meshes"][n["mesh"]]["primitives"]
        points = np.vstack([values(gltf, blob, p["attributes"]["POSITION"]) for p in parts])
        if "skin" not in n:
            here = world(i)
            meshes[n["name"]] = z_up(points @ here[:3, :3].T + here[:3, 3])
            continue
        skin = z_up(points)
        bound = gltf["skins"][n["skin"]]
        inverse = values(gltf, blob, bound["inverseBindMatrices"]).reshape(-1, 4, 4)
        for j, matrix in zip(bound["joints"], inverse, strict=True):
            here = world(j)
            places[nodes[j]["name"]] = z_up(here[:3, 3])
            apart = max(apart, float(np.abs(here @ matrix.T - np.eye(4)).max()))
    return meshes, places, skin, apart


def self_check() -> int:
    failures: list[str] = []

    def expect(what: str, found: float, wanted: float, within: float) -> None:
        if not abs(found - wanted) <= within:
            failures.append(f"{what} is {found:.5g}, not {wanted:.5g} within {within}")

    with tempfile.TemporaryDirectory() as folder:
        body, ct, outline, out = (str(Path(folder) / f"{n}.glb")
                                  for n in ("body", "ct", "outline", "out"))  # fmt: skip
        check_body(body)
        joints, ways = check_ct(ct, outline)
        report, skin, _ = fit(body, ct, outline, out)
        expect("the scale", report["annyScale"], CHECK_SCALE, 0.01)
        expect("the turn", report["annyTurnDeg"], CHECK_TURN, 0.1)
        for name, miss in report["jointResidualM"].items():
            expect(f"{name}'s distance after the fit", miss["after"], 0, 0.001)
            if miss["before"] < 0.01:
                failures.append(f"{name} was in place before the fit, so it shows nothing")
        spine = report["spineAngleDeg"]
        expect("the spine's angle after the fit", spine["after"], 0, 0.5)
        if not spine["before"] > 5:
            failures.append(f"the spine was only {spine['before']} degrees off before the fit")
        if report["posedArms"] != ["L", "R"] or report["notes"]:
            failures.append(f"arms posed: {report['posedArms']}, notes: {report['notes']}")
        fitted = coords(skin) @ np.array(skin.matrix_world)[:3, :3].T
        fitted += np.array(skin.matrix_world)[:3, 3]

        given, _, _, _ = written(ct)
        nodes, places, at_rest, apart = written(out)
        if sorted(given) != sorted(nodes) or not given:
            failures.append("the output does not hold the CT's nodes")
        else:
            # In any order: Blender may write a mesh's vertices in another one.
            moved = max(np.abs(np.sort(nodes[n], 0) - np.sort(given[n], 0)).max() for n in given)
            expect("how far the anatomy moved (m)", float(moved), 0, 1e-5)
        expect("the skeleton's distance from the skin's binding", apart, 0, 1e-5)
        for name, centre in joints.items():
            off = float(np.linalg.norm(places[name] - centre))
            expect(f"{name}'s distance in the output", off, 0, 0.001)
        for side, way in ways.items():
            arm = places[f"lowerarm01.{side}"] - places[f"upperarm01.{side}"]
            angle = math.degrees(Vector(arm).angle(Vector(way)))
            expect(f"arm {side}'s angle to its humerus", angle, 0, 0.5)
        for k, axis in enumerate("xyz"):  # the skin at rest is the posed skin
            for name, end in (("lowest", np.min), ("highest", np.max)):
                expect(f"the written skin's {name} {axis}",
                       float(end(at_rest[:, k])), float(end(fitted[:, k])), 1e-4)  # fmt: skip
        credit = glb_asset(out).get("copyright", "")
        if "A synthetic body" not in credit or "A synthetic CT" not in credit:
            failures.append(f"the output's credit is {credit!r}")

        # Femurs and humeri the scan cut: the same joints, and no such node in the output.
        marks = str(Path(folder) / "landmarks.glb")
        check_ct(ct, outline, landmarks=marks)
        cut, _, _ = fit(body, ct, outline, out, marks)
        if cut["posedArms"] != ["L", "R"] or cut["notes"]:
            failures.append(f"with landmarks: {cut['posedArms']}, notes: {cut['notes']}")
        for name, miss in cut["jointResidualM"].items():
            expect(f"{name}'s distance with landmarks", miss["after"], 0, 0.001)
        if left := sorted({*FEMUR, *HUMERUS} & set(written(out)[0])):
            failures.append(f"landmark bones in the output: {left}")

        # A humerus the scan missed: its joint is the other side's, mirrored.
        check_ct(ct, outline, without=("FMA_23130",))
        report, _, _ = fit(body, ct, outline, out)
        if report["posedArms"] != ["L"] or not any("mirrored" in n for n in report["notes"]):
            failures.append(f"a missing humerus gave {report['posedArms']}, {report['notes']}")
        for without, why in ((tuple(FEMUR), "no femur"), (tuple(HUMERUS), "upperarm01")):
            check_ct(ct, outline, without=without)
            try:
                fit(body, ct, outline, out)
                failures.append(f"a CT without {without} was fitted")
            except Unfit as problem:
                if why not in str(problem):
                    failures.append(f"a CT without {without} stopped with: {problem}")

    for line in failures:
        print(f"SELF-CHECK FAIL {line}")
    print("fit_body self-check: " + ("ok" if not failures else f"{len(failures)} failed"))
    return 1 if failures else 0


if __name__ == "__main__":
    require_blender()
    sys.exit(self_check() if "--self-check" in script_args() else main())
