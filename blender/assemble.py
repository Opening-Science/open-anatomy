"""
Builds a reference body: a rigged ANNY body with the organs and trunk skeleton
of one CT (mesh.py --set reference) fitted inside it and attached to its
skeleton. Blender 5.2.x, headless.

Inputs (after `--`):
  --body <glb>        a rigged ANNY body from scripts/bake_anny.py
  --ct <glb>          the CT structures from mesh.py --set reference
  --outline <glb>     the CT's trunk outline from the same run (measured, never exported)
  [--landmarks <glb>] the femurs and humeri the scan cut, from the same run, for
                      their joint centres (measured, never exported)
  --out <glb>         the reference body: ANNY's skin and skeleton plus the CT nodes
  --report <json>     landmarks, the fit, the bone each node follows, containment
  [--render-dir <dir> --render-name <stem>]   front and three-quarter renders
                                              (1440x1080 PNG, the skin see-through)

The fit has two parts. Height comes from four joints that both have: each
hip's centre (a sphere fitted to the femoral head) and each shoulder's (a
sphere fitted to the humeral head), against ANNY's upperleg01 and upperarm01
joints; the vertical scale makes the hip-to-shoulder rise match and the
landmarks' mean height land on ANNY's. A shoulder whose head the scan cut is
left out on both sides; both hips are needed. Width and depth come from the trunk
outline (TotalSegmentator's body_trunc, --outline) against ANNY's skin
vertices that follow the trunk, measured at four fractions of that rise: the
median ratios set the scales and the outlines' centres the shift. The joints
are not used for width because ANNY's sit wider than anatomical joint centres.
No rotation:
the CT is axial and ANNY stands upright in the same frame. Each node is then
parented rigidly to one ANNY bone: femur to upperleg01, humerus to upperarm01,
clavicle to clavicle, scapula to shoulder01, and everything else to the spine
or neck bone at its height (root below the spine). The report gives each
landmark's residual and the share of each node's vertices inside the skin.

The CT was taken lying down and ANNY stands, so the organs sit as they do
supine; nothing here models gravity or breathing. No randomness; the same
inputs give the same file.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from twinblend.blender_env import (  # noqa: E402
    bake_world,
    coords,
    empty_scene,
    glb_asset,
    import_glb,
    option,
    require_blender,
    rounded,
    script_args,
    set_coords,
    sha256,
    write_json,
)

FEMUR = {"FMA_24475": "L", "FMA_24474": "R"}
HUMERUS = {"FMA_23131": "L", "FMA_23130": "R"}
CLAVICLE = {"FMA_13323": "L", "FMA_13322": "R"}
SCAPULA = {"FMA_13396": "L", "FMA_13395": "R"}
SPINE = ["spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "neck03"]
LIMB_GROUPS = ("upperarm", "lowerarm", "wrist", "metacarpal", "finger", "upperleg", "lowerleg",
               "foot", "toe")  # fmt: skip
LEVELS = (0.25, 0.4, 0.55, 0.7)  # fractions of the hip-to-shoulder rise
SLAB = 0.01  # metres either side of a level
MIN_BAND_POINTS = 20  # fewer outline points than this at a level: the outline misses it
HEAD_DEPTH = 0.045  # metres of bone end used for a joint's sphere fit
SKIN_RGBA = (0.80, 0.62, 0.52, 0.16)
BACKGROUND = (0.82, 0.82, 0.80)


def fit_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares sphere through points: (centre, radius)."""
    a = np.hstack([2 * points, np.ones((len(points), 1))])
    b = (points**2).sum(1)
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    centre = x[:3]
    return centre, float(math.sqrt(x[3] + centre @ centre))


def femoral_head(points: np.ndarray, midline: float) -> np.ndarray:
    """The femur fragment's medial end is its head: fit a sphere there."""
    medial = np.abs(points[:, 0] - midline)
    return fit_sphere(points[medial <= medial.min() + HEAD_DEPTH])[0]


def humeral_head(points: np.ndarray, midline: float) -> np.ndarray:
    """With the arm down, the humerus's top end is its head."""
    top = points[:, 2]
    return fit_sphere(points[top >= top.max() - HEAD_DEPTH])[0]


def joint(armature: bpy.types.Object, bone: str) -> np.ndarray:
    return np.array(armature.matrix_world @ armature.data.bones[bone].head_local)


def follow_bone(name: str, centroid: np.ndarray, armature: bpy.types.Object) -> str:
    for table, bone in ((FEMUR, "upperleg01"), (HUMERUS, "upperarm01")):
        if name in table:
            return f"{bone}.{table[name]}"
    for table, bone in ((CLAVICLE, "clavicle"), (SCAPULA, "shoulder01")):
        if name in table:
            return f"{bone}.{table[name]}"
    below = [b for b in SPINE if joint(armature, b)[2] <= centroid[2]]
    return below[-1] if below else "root"


def inside_share(points: np.ndarray, skin: BVHTree) -> float:
    """Share of points behind the skin's nearest face (the skin's normals point out)."""
    inside = 0
    for p in points:
        hit = skin.find_nearest(Vector(p))
        if hit[0] is not None and (Vector(p) - hit[0]).dot(hit[1]) < 0:
            inside += 1
    return inside / len(points)


def trunk_points(skin: bpy.types.Object) -> np.ndarray:
    """ANNY's skin vertices that mostly follow the trunk, not an arm or a leg."""
    limb = [g.index for g in skin.vertex_groups if g.name.startswith(LIMB_GROUPS)]
    keep = []
    for v in skin.data.vertices:
        on_limbs = sum(g.weight for g in v.groups if g.group in limb)
        keep.append(on_limbs < 0.5)
    return (np.array(skin.matrix_world) @ np.c_[coords(skin), np.ones(len(keep))].T).T[:, :3][keep]


def section(points: np.ndarray, height: float, slab: float) -> tuple[float, float, np.ndarray]:
    """Width (x), depth (y) and centre of the points within slab of height.

    Raises ValueError when fewer than MIN_BAND_POINTS lie there (an outline
    that stops below the level): percentiles of nothing are NaN, and one NaN
    would make the whole scale NaN.
    """
    band = points[np.abs(points[:, 2] - height) <= slab]
    if len(band) < MIN_BAND_POINTS:
        raise ValueError(f"{len(band)} points within {slab * 100:.1f} cm of {height:.3f} m")
    lo, hi = np.percentile(band[:, :2], 1, 0), np.percentile(band[:, :2], 99, 0)
    return float(hi[0] - lo[0]), float(hi[1] - lo[1]), (lo + hi) / 2


def credit_line(ct_path: str, body_path: str) -> str:
    """The reference body's copyright: the CT's source (CC BY 4.0) and ANNY's."""
    ct, body = glb_asset(ct_path), glb_asset(body_path)
    if not ct.get("copyright") or not body.get("copyright"):
        sys.stderr.write("The CT or body GLB has no asset copyright to credit; rebuild it.\n")
        sys.exit(1)
    return f"Organs and skeleton: {ct['copyright']}. Body: {body['copyright']}"


def skin_tree(skin: bpy.types.Object) -> BVHTree:
    """The skin in its bind pose, in world space, for containment tests."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = skin.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    mesh.transform(skin.matrix_world)
    tree = BVHTree.FromPolygons(
        [v.co.copy() for v in mesh.vertices], [list(p.vertices) for p in mesh.polygons]
    )
    evaluated.to_mesh_clear()
    return tree


def skin_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("skin")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*SKIN_RGBA[:3], 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    return mat


def see_through(mat: bpy.types.Material) -> None:
    """For renders only: the skin becomes a faint shell, so the inside shows."""
    mat.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = SKIN_RGBA[3]
    mat.surface_render_method = "BLENDED"


def render(path: Path, lo: Vector, hi: Vector, turn_deg: float) -> None:
    scene = bpy.context.scene
    camera = scene.camera
    centre, extent = (lo + hi) / 2, hi - lo
    width, height = scene.render.resolution_x, scene.render.resolution_y
    camera.data.ortho_scale = 1.12 * max(math.hypot(extent.x, extent.y), extent.z * width / height)
    turn = math.radians(turn_deg)
    distance = 4.0
    camera.location = centre + Vector((distance * math.sin(turn), -distance * math.cos(turn), 0))
    camera.rotation_euler = (math.pi / 2, 0, turn)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def setup_render() -> None:
    scene = bpy.context.scene
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.clip_end = 20
    for name, energy, rotation in (("key", 3.0, (1.0, 0, 0.5)), ("fill", 1.0, (1.3, 0, -0.8))):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
        light.data.energy = energy
        light.data.angle = 0.3
        light.rotation_euler = rotation
        scene.collection.objects.link(light)
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (*BACKGROUND, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    scene.world = world
    scene.view_settings.view_transform = "Standard"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.cycles.transparent_max_bounces = 16
    scene.render.resolution_x, scene.render.resolution_y = 1440, 1080
    scene.render.image_settings.file_format = "PNG"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.refresh_devices()
        devices = [d for d in prefs.devices if d.type == backend]
        if devices:
            for d in devices:
                d.use = True
            scene.cycles.device = "GPU"
            break


def import_parts(
    body_path: str, ct_path: str, outline_path: str
) -> tuple[bpy.types.Object, bpy.types.Object, list, bpy.types.Object]:
    """The armature, the skin, the CT's structures named by term, and the CT's outline."""
    body = import_glb(body_path)
    armature = next(o for o in body if o.type == "ARMATURE")
    # Not just the first mesh: the importer adds an icosphere to draw the bones with.
    skin = next(o for o in body if any(m.type == "ARMATURE" for m in o.modifiers))
    skin.name = "skin"
    ct = [o for o in import_glb(ct_path) if o.type == "MESH"]
    bake_world(ct)
    for o in ct:
        o.name = o.get("term", o.name).replace(":", "_")
    outline = next(o for o in import_glb(outline_path) if o.type == "MESH")
    bake_world([outline])
    return armature, skin, ct, outline


def import_landmarks(path: str) -> dict[str, np.ndarray]:
    """Each cut bone's points by term. The bones leave the scene again at once, so
    they are never exported or rendered."""
    marks = [o for o in import_glb(path) if o.type == "MESH"]
    bake_world(marks)
    points = {o.get("term", o.name).replace(":", "_"): coords(o) for o in marks}
    for o in marks:
        bpy.data.objects.remove(o)
    return points


def attach(ct: list, armature: bpy.types.Object) -> dict[str, str]:
    """Attaches each node rigidly to one ANNY bone, keeping where it is; gives the bones."""
    followed = {}
    for o in ct:
        bone = follow_bone(o.name, coords(o).mean(0), armature)
        world = o.matrix_world.copy()
        o.parent = armature
        o.parent_type = "BONE"
        o.parent_bone = bone
        o.matrix_world = world
        followed[o.name] = bone
    return followed


def export_body(objects: list, out: str, credit: str) -> None:
    """Writes the objects as one GLB whose asset copyright is credit."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out,
        export_format="GLB",
        use_selection=True,
        export_extras=True,
        export_yup=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_animations=False,
        export_morph=False,
        export_copyright=credit,
    )


def render_views(folder: str, stem: str, skin: bpy.types.Object, ct: list) -> None:
    """Front, three-quarter and trunk pictures, the skin see-through."""
    setup_render()
    see_through(skin.data.materials[0])
    corners = [o.matrix_world @ Vector(b) for o in [skin, *ct] for b in o.bound_box]
    lo = Vector(min(p[i] for p in corners) for i in range(3))
    hi = Vector(max(p[i] for p in corners) for i in range(3))
    render(Path(folder) / f"{stem}.front.png", lo, hi, 0)
    render(Path(folder) / f"{stem}.three-quarter.png", lo, hi, 35)
    trunk = [o.matrix_world @ Vector(b) for o in ct for b in o.bound_box]
    tlo = Vector(min(p[i] for p in trunk) for i in range(3)) - Vector((0.08, 0.08, 0.06))
    thi = Vector(max(p[i] for p in trunk) for i in range(3)) + Vector((0.08, 0.08, 0.06))
    render(Path(folder) / f"{stem}.trunk.png", tlo, thi, 35)
    print(f"rendered {folder}/{stem}.*.png")


def main() -> None:
    require_blender()
    args = script_args()
    body_path, ct_path = option(args, "--body"), option(args, "--ct")
    outline_path, landmarks_path = option(args, "--outline"), option(args, "--landmarks")
    out, report_path = option(args, "--out"), option(args, "--report")
    if not (body_path and ct_path and outline_path and out and report_path):
        sys.stderr.write("assemble.py needs --body, --ct, --outline, --out and --report.\n")
        sys.exit(2)

    credit = credit_line(ct_path, body_path)
    case = glb_asset(ct_path).get("extras", {}).get("case", Path(ct_path).name)
    empty_scene()
    armature, skin, ct, outline = import_parts(body_path, ct_path, outline_path)
    bones = {o.name: coords(o) for o in ct}
    if landmarks_path:
        bones |= import_landmarks(landmarks_path)

    # Landmarks: CT bone ends against ANNY's joints, in Blender's frame (+Z up).
    ct_marks, anny_marks, missing = {}, {}, []
    if any(n not in bones for n in FEMUR) or not any(n in bones for n in HUMERUS):
        sys.stderr.write(
            f"Case {case}: both femurs and at least one humerus are needed, whole or in "
            "the --landmarks file, to measure the hip-to-shoulder rise.\n"
        )
        sys.exit(1)
    midline = float(np.mean([bones[n][:, 0].mean() for n in FEMUR]))
    for table, finder, bone in (
        (FEMUR, femoral_head, "upperleg01"),
        (HUMERUS, humeral_head, "upperarm01"),
    ):
        for name, side in table.items():
            key = f"{bone}.{side}"
            if name not in bones:
                missing.append(key)
                continue
            ct_marks[key] = finder(bones[name], midline)
            anny_marks[key] = joint(armature, key)
    c = {k: ct_marks[k] for k in sorted(ct_marks)}
    a = {k: anny_marks[k] for k in sorted(anny_marks)}

    def mid(m, bone):
        return np.mean([m[k] for k in sorted(m) if k.startswith(bone)], axis=0)

    # Height: the hip-to-shoulder rise. Width and depth: the trunk outlines at
    # the same fractions of that rise (ANNY's joints sit wider than anatomical
    # joint centres, so their spacing would inflate the CT side to side).
    hips_c, shoulders_c = mid(c, "upperleg01")[2], mid(c, "upperarm01")[2]
    hips_a, shoulders_a = mid(a, "upperleg01")[2], mid(a, "upperarm01")[2]
    sz = (shoulders_a - hips_a) / (shoulders_c - hips_c)
    ct_outline = coords(outline)
    anny_trunk = trunk_points(skin)
    widths, depths, centres_c, centres_a = [], [], [], []
    for f in LEVELS:
        try:
            wc, dc, cc = section(ct_outline, hips_c + f * (shoulders_c - hips_c), SLAB / sz)
            wa, da, ca = section(anny_trunk, hips_a + f * (shoulders_a - hips_a), SLAB)
        except ValueError as error:
            sys.stderr.write(
                f"Case {case}: at level {f} of the hip-to-shoulder rise the trunk "
                f"outlines are too sparse to measure ({error}).\n"
            )
            sys.exit(1)
        widths.append(wa / wc)
        depths.append(da / dc)
        centres_c.append(cc)
        centres_a.append(ca)
    scale = np.array([np.median(widths), np.median(depths), sz])
    shift = np.array([
        np.mean(centres_a, 0)[0] - scale[0] * np.mean(centres_c, 0)[0],
        np.mean(centres_a, 0)[1] - scale[1] * np.mean(centres_c, 0)[1],
        np.mean([m[2] for m in a.values()]) - sz * np.mean([m[2] for m in c.values()]),
    ])  # fmt: skip
    for o in ct:
        set_coords(o, coords(o) * scale + shift)
    tree = skin_tree(skin)
    if inside_share(np.array([joint(armature, "spine03")]), tree) < 1:
        sys.stderr.write("The skin's normals do not point outward; containment is unreliable.\n")
        sys.exit(1)
    residuals = {k: float(np.linalg.norm(c[k] * scale + shift - a[k])) for k in c}

    followed = attach(ct, armature)
    inside = {o.name: round(inside_share(coords(o)[::4], tree), 3) for o in ct}

    bpy.data.objects.remove(outline)  # measured only; never exported or rendered
    skin.data.materials.clear()
    skin.data.materials.append(skin_material())
    for o in ct:
        o.data.shade_smooth()

    export_body([armature, skin, *ct], out, credit)

    report = {
        "body": Path(body_path).name,
        "bodySha256": sha256(body_path),
        "ct": Path(ct_path).name,
        "ctSha256": sha256(ct_path),
        "output": Path(out).name,
        "outputSha256": sha256(out),
        "blender": bpy.app.version_string,
        "copyright": credit,
        "scale": rounded(scale),
        "shiftM": rounded(shift),
        "outlineRatios": {"width": rounded(widths, 3), "depth": rounded(depths, 3)},
        "meanInsideSkin": round(float(np.mean(list(inside.values()))), 3),
        "landmarks": {
            k: {"ct": rounded(c[k]), "anny": rounded(a[k]), "residualM": round(residuals[k], 4)}
            for k in c
        },
        "landmarksMissing": missing,
        "nodes": {
            o.name: {"bone": followed[o.name], "insideSkin": inside[o.name]}
            for o in sorted(ct, key=lambda o: o.name)
        },
    }
    write_json(report_path, report)
    print(f"scale {rounded(scale, 3)}, landmark residuals (cm): "
          + ", ".join(f"{k} {v * 100:.1f}" for k, v in residuals.items()))  # fmt: skip
    outside = {k: v for k, v in inside.items() if v < 0.95}
    print(f"{len(ct)} nodes; under 95% inside the skin: {outside or 'none'}")

    render_dir = option(args, "--render-dir")
    if render_dir:
        render_views(render_dir, option(args, "--render-name", Path(out).stem), skin, ct)


if __name__ == "__main__":
    main()
