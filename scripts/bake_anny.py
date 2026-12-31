# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "anny==0.6.2",
#   "torch==2.14.1",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# # The CPU index has Linux and Windows wheels only (2.14.1+cpu, no CUDA
# # libraries). macOS takes torch 2.14.1 from PyPI, which is CPU (and MPS) only
# # and has one wheel: Apple Silicon, macOS 14 or later. The lock is universal;
# # scripts/bake_check.py checks it has a wheel for every platform, and that a
# # bake matches the sha256 in sources.json.
# [tool.uv.sources]
# torch = [
#   { index = "pytorch-cpu", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
# ]
# ///
# anny, roma and torch come from the script metadata above (uv run --script),
# not from the project's environment, so the type check cannot resolve them.
# pyright: reportMissingImports=false
"""
Bakes a rigged ANNY demo body: the same adult shape as the pinned static demo
bodies (gender 0 or 1, age 2/3 "young", every other phenotype 0.5; 1.914 m and
1.772 m), with ANNY's own 104-bone skeleton and skin weights kept.

Ported from twin-llm (scripts/anatomy/bake-anny-rigged.py, a4058fa8, Apache-2.0).

    uv run --script scripts/bake_anny.py <male|female> <out.glb> [--weight w] [--height h]

--weight and --height (0 to 1, ANNY's own scale) make a body of another size;
size_body.py picks them for a CT. Without them the bake is the pinned body.

It refuses to run, or to write, if ANNY's non-commercial SMPL/SMPL-X bundle is
in its cache: only the CC0 shapes are used.

Bind pose: ANNY's rest pose with the upper arms lowered 30 degrees and the
forearms opened to hang about 15 degrees in front of the upper arm, so the arms
hang at the sides like the static demo bodies. Frame: metres, +Y up, faces +Z,
feet at y=0, +X the subject's left (the atlas frame).

Output is plain glTF 2.0 (no extensions): POSITION, JOINTS_0 and WEIGHTS_0
(four strongest influences, UNSIGNED_BYTE), 16-bit indices, one skin. Values
are rounded before they are written (positions to 10 micrometres, weights to
1/255), which hides most differences in the last bits of float math, but not
all: the sign of a zero (a midline vertex at -1e-17 here, +1e-17 elsewhere)
and the last bit of a renormalised quaternion can still differ between
machines. sources.json pins this script's output on Linux x86_64, which
matches twin-llm's anatomy-rigged-v1 release byte for byte.
"""

import argparse
import json
import math
import pathlib
import struct
import sys
import warnings

warnings.filterwarnings("ignore")

import anny  # noqa: E402
import roma  # noqa: E402  (installed with anny)
import torch  # noqa: E402
from anny.paths import get_anny_cache_path  # noqa: E402

from blender import refuse_real_scans  # noqa: E402

PHENOTYPES = {
    "male": {"gender": 0.0, "age": 2 / 3},
    "female": {"gender": 1.0, "age": 2 / 3},
}
ARM_DROP_DEG = 30.0
ELBOW_FLEX_DEG = 15.0
INFLUENCES = 4


def rotation_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The shortest rotation (3x3) taking direction a onto direction b."""
    a = a / a.norm()
    b = b / b.norm()
    axis = torch.linalg.cross(a, b)
    s = axis.norm()
    if s < 1e-12:
        return torch.eye(3, dtype=a.dtype)
    angle = torch.atan2(s, torch.dot(a, b))
    return roma.rotvec_to_rotmat(axis / s * angle)


def bind_pose(model, pheno):
    labels = model.bone_labels
    ix = {name: i for i, name in enumerate(labels)}
    delta = torch.eye(4, dtype=torch.float64)[None].repeat(len(labels), 1, 1)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        rotvec = torch.tensor([0.0, sign * math.radians(ARM_DROP_DEG), 0.0], dtype=torch.float64)
        delta[ix[f"upperarm01.{side}"], :3, :3] = roma.rotvec_to_rotmat(rotvec)
    first = model(pose_parameters=delta[None], phenotype_kwargs=pheno)
    heads = first["bone_poses"][0][:, :3, 3]
    forward = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float64)  # ANNY faces -Y
    for side in ("L", "R"):
        upper = heads[ix[f"lowerarm01.{side}"]] - heads[ix[f"upperarm01.{side}"]]
        fore = heads[ix[f"wrist.{side}"]] - heads[ix[f"lowerarm01.{side}"]]
        flex = math.radians(ELBOW_FLEX_DEG)
        target = upper / upper.norm() * math.cos(flex) + forward * math.sin(flex)
        delta[ix[f"lowerarm01.{side}"], :3, :3] = rotation_between(fore, target)
    return model(pose_parameters=delta[None], phenotype_kwargs=pheno)


def pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    return data + fill * ((4 - len(data) % 4) % 4)


def bake(sex: str, size: dict[str, float] | None = None) -> bytes:
    torch.set_default_dtype(torch.float64)
    model = anny.Anny(rig="anny").to(torch.float64)
    labels = model.bone_labels
    parents = model.bone_parents
    out = bind_pose(model, {**PHENOTYPES[sex], **(size or {})})

    verts = out["vertices"][0]
    floor = float(verts[:, 2].min())
    # ANNY is +Z up and faces -Y; the atlas frame is +Y up and faces +Z.
    to_atlas = torch.tensor(
        [[1, 0, 0, 0], [0, 0, 1, -floor], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=torch.float64
    )
    positions = (verts @ to_atlas[:3, :3].T + to_atlas[:3, 3]).mul(1e5).round().div(1e5)
    globals_ = to_atlas @ out["bone_poses"][0]

    # Node transforms: local = parent^-1 * global, as translation + unit quaternion, rounded.
    translations, rotations, rebuilt = [], [], []
    for j, parent in enumerate(parents):
        local = globals_[j] if parent < 0 else torch.linalg.inv(globals_[parent]) @ globals_[j]
        t = local[:3, 3].mul(1e6).round().div(1e6)
        q = roma.rotmat_to_unitquat(local[:3, :3])  # x, y, z, w like glTF
        q = q if q[3] >= 0 else -q
        q = (q / q.norm()).mul(1e7).round().div(1e7)
        q = q / q.norm()
        translations.append(t)
        rotations.append(q)
        m = torch.eye(4, dtype=torch.float64)
        m[:3, :3] = roma.unitquat_to_rotmat(q)
        m[:3, 3] = t
        rebuilt.append(m if parent < 0 else rebuilt[parent] @ m)
    inverse_bind = [torch.linalg.inv(m) for m in rebuilt]

    weights = model.vertex_bone_weights
    indices = model.vertex_bone_indices
    top = torch.argsort(-weights, dim=1, stable=True)[:, :INFLUENCES]
    top_w = torch.gather(weights, 1, top)
    top_j = torch.gather(indices, 1, top)
    top_w = top_w / top_w.sum(dim=1, keepdim=True)
    q_w = (top_w * 255).round().to(torch.int64)
    # Each row sums to exactly 255: the rounding error goes to the strongest influence.
    q_w[:, 0] += 255 - q_w.sum(dim=1)
    top_j = torch.where(q_w > 0, top_j, torch.zeros_like(top_j))

    faces = model.get_triangular_faces()
    count = positions.shape[0]
    assert count < 65536 and len(labels) < 256

    blobs = [
        struct.pack(f"<{count * 3}f", *positions.flatten().tolist()),
        bytes(top_j.to(torch.uint8).flatten().tolist()),
        bytes(q_w.to(torch.uint8).flatten().tolist()),
        struct.pack(f"<{faces.numel()}H", *faces.flatten().tolist()),
        struct.pack(
            f"<{len(labels) * 16}f",
            *[x for m in inverse_bind for x in m.T.flatten().tolist()],
        ),
    ]
    views, offset, binary = [], 0, b""
    targets = [34962, 34962, 34962, 34963, None]
    for blob, target in zip(blobs, targets, strict=False):
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(blob)}
        if target is not None:
            view["target"] = target
        views.append(view)
        padded = pad4(blob)
        binary += padded
        offset += len(padded)

    pmin = [round(float(x), 5) for x in positions.min(0).values]
    pmax = [round(float(x), 5) for x in positions.max(0).values]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": count,
            "type": "VEC3",
            "min": pmin,
            "max": pmax,
        },
        {"bufferView": 1, "componentType": 5121, "count": count, "type": "VEC4"},
        {
            "bufferView": 2,
            "componentType": 5121,
            "normalized": True,
            "count": count,
            "type": "VEC4",
        },
        {"bufferView": 3, "componentType": 5123, "count": faces.numel(), "type": "SCALAR"},
        {"bufferView": 4, "componentType": 5126, "count": len(labels), "type": "MAT4"},
    ]
    # Node 0 is the skinned mesh; bones follow, node 1 + j for bone j.
    nodes = [{"name": "AnnyBody", "mesh": 0, "skin": 0}]
    for j, name in enumerate(labels):
        node = {
            "name": name,
            "translation": [float(x) for x in translations[j]],
            "rotation": [float(x) for x in rotations[j]],
        }
        children = [1 + k for k, p in enumerate(parents) if p == j]
        if children:
            node["children"] = children
        nodes.append(node)
    roots = [1 + j for j, p in enumerate(parents) if p < 0]
    gltf = {
        "asset": {
            "version": "2.0",
            # Kept as twin-llm's script name on purpose: it is part of the pinned
            # bytes, which match twin-llm's anatomy-rigged-v1 release exactly, so
            # either project's bake can be checked against the other's.
            "generator": "twin-llm scripts/anatomy/bake-anny-rigged.py",
            "copyright": (
                "ANNY, NAVER LABS Europe / NAVER Corporation: Apache-2.0 code over CC0-1.0 "
                "shape assets derived from MakeHuman (arXiv:2511.03589). "
                "Synthetic; no scan of any person."
            ),
        },
        "scene": 0,
        "scenes": [{"nodes": [0, *roots]}],
        "nodes": nodes,
        "meshes": [
            {
                "name": "AnnyBody",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                        "indices": 3,
                        "mode": 4,
                    }
                ],
            }
        ],
        "skins": [
            {
                "inverseBindMatrices": 4,
                "joints": [1 + j for j in range(len(labels))],
                "skeleton": roots[0],
            }
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    text = pad4(json.dumps(gltf, separators=(",", ":"), sort_keys=True).encode(), b" ")
    total = 12 + 8 + len(text) + 8 + len(binary)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(text), 0x4E4F534A)
        + text
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def noncommercial_data() -> pathlib.Path | None:
    """ANNY's SMPL and SMPL-X conversion bundle, if anything has downloaded it."""
    path = get_anny_cache_path() / "noncommercial"
    return path if path.exists() else None


def share(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Bakes a rigged ANNY demo body.")
    parser.add_argument("sex", choices=PHENOTYPES)
    parser.add_argument("out")
    parser.add_argument("--weight", type=share, help="0 to 1; ANNY's middle, 0.5, if left out")
    parser.add_argument("--height", type=share, help="0 to 1; ANNY's middle, 0.5, if left out")
    args = parser.parse_args()
    refuse_real_scans(args.out)
    size = {k: v for k in ("weight", "height") if (v := getattr(args, k)) is not None}
    # The bake needs only ANNY's CC0 shapes. The non-commercial bundle maps ANNY
    # to SMPL and SMPL-X, which this project never uses: refuse if it is present.
    if noncommercial_data():
        sys.stderr.write(f"ANNY's non-commercial SMPL data is at {noncommercial_data()}.\n")
        return 1
    body = bake(args.sex, size)
    if noncommercial_data():
        sys.stderr.write("The bake downloaded ANNY's non-commercial SMPL data; not writing.\n")
        return 1
    with open(args.out, "wb") as handle:
        handle.write(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
