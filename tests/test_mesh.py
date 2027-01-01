"""Tests for mesh.py's cut and symmetry rules and its volume-keeping surface,
on small synthetic masks: no CT, no download, no GPU."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest

import mesh
from structures import ORGANS, REFERENCE, node_name

Mask = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]

SPACING = np.array([0.8, 0.8, 1.5])
FLIPPED = np.diag([-SPACING[0], SPACING[1], SPACING[2], 1.0])  # x flipped, as real CTs have
GIRDLE = [f"{b}_{side}" for b in ("clavicula", "scapula", "humerus") for side in ("left", "right")]


def save(path: Path, mask: Mask, affine: FloatArray = FLIPPED) -> Path:
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), path)
    return path


def box(shape: tuple[int, int, int], lo: tuple[int, int, int], hi: tuple[int, int, int]) -> Mask:
    mask = np.zeros(shape, bool)
    mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
    return mask


def ellipsoid(shape: tuple[int, int, int], radii_mm: FloatArray) -> Mask:
    grid = np.indices(shape).transpose(1, 2, 3, 0) * SPACING
    centre = np.array(shape) * SPACING / 2
    return (((grid - centre) / radii_mm) ** 2).sum(-1) <= 1


# cut_reason


def test_a_missing_mask_was_not_segmented(tmp_path: Path) -> None:
    assert mesh.cut_reason(tmp_path / "gone.nii.gz") == "not segmented"


def test_an_interior_mask_is_whole(tmp_path: Path) -> None:
    path = save(tmp_path / "m.nii.gz", box((20, 20, 20), (5, 5, 5), (15, 15, 15)))
    assert mesh.cut_reason(path) is None


def test_a_mask_one_voxel_from_every_face_is_whole(tmp_path: Path) -> None:
    path = save(tmp_path / "m.nii.gz", box((12, 12, 12), (1, 1, 1), (11, 11, 11)))
    assert mesh.cut_reason(path) is None


def padded_ct(tmp_path: Path, slanted: bool = False) -> Path:
    """A 40-cube CT: noisy air (about -1000 HU) round a body (40 HU), with the
    top 6 slices never scanned (-1024 fill), or a slanted unscanned edge as a
    tilted gantry leaves."""
    rng = np.random.default_rng(0)
    hu = rng.normal(-1000, 8, (40, 40, 40)).round()
    hu[8:32, 8:32, :] = 40
    z = np.arange(40)[None, None, :]
    edge = 34 - (np.arange(40)[None, :, None] // 8 if slanted else 0)
    hu = np.where(z >= edge, -1024, hu)
    return save_ct(tmp_path / "ct.nii.gz", hu)


def save_ct(path: Path, hu: FloatArray) -> Path:
    nib.save(nib.Nifti1Image(hu.astype(np.int16), FLIPPED), path)
    return path


@pytest.mark.parametrize("slanted", [False, True])
def test_a_mask_meeting_the_unscanned_padding_is_cut(tmp_path: Path, slanted: bool) -> None:
    outside = mesh.scan_outside(padded_ct(tmp_path, slanted))
    mask = box((40, 40, 40), (12, 12, 20), (20, 20, 34 - (2 if slanted else 0)))
    path = save(tmp_path / "m.nii.gz", mask)
    assert mesh.cut_reason(path) is None  # no array face: the old test called it whole
    assert mesh.cut_reason(path, outside) == "cut by the scan's edge (unscanned padding)"
    assert mesh.cut_faces(path, outside) == {"S"}


def test_a_mask_one_slice_below_the_padding_is_whole(tmp_path: Path) -> None:
    outside = mesh.scan_outside(padded_ct(tmp_path))
    mask = box((40, 40, 40), (12, 12, 20), (20, 20, 33))  # top slice 32; padding from 34
    assert mesh.cut_reason(save(tmp_path / "m.nii.gz", mask), outside) is None


def test_air_round_the_body_is_not_padding(tmp_path: Path) -> None:
    outside, _ = mesh.scan_outside(padded_ct(tmp_path))
    assert not outside[:, :, :30].any()  # noisy air below the fill value's band stays scanned
    assert outside[:, :, 34:].all()


def test_the_thin_end_of_a_gantry_wedge_is_outside(tmp_path: Path) -> None:
    hu = np.full((40, 40, 40), 40.0)
    hu[:, :, 36:] = -1024  # a thick band of padding at the top
    for y in range(40):  # and a wedge from it, one or two voxels thin at y 30 and up
        hu[:, y, 36 - (1 if y >= 30 else 3) : 36] = -1024
    outside, _ = mesh.scan_outside(save_ct(tmp_path / "ct.nii.gz", hu))
    assert outside[20, 35, 35]  # a one-voxel-thin part of the wedge
    mask = box((40, 40, 40), (12, 30, 20), (20, 38, 35))  # reaches the wedge's thin end
    edge = (outside, FLIPPED)
    assert mesh.cut_reason(save(tmp_path / "m.nii.gz", mask), edge) is not None


def test_a_mask_on_another_grid_than_the_ct_raises(tmp_path: Path) -> None:
    edge = mesh.scan_outside(padded_ct(tmp_path))
    mask = box((40, 40, 40), (12, 12, 12), (20, 20, 20))
    shifted = FLIPPED.copy()
    shifted[2, 3] += 1.5
    with pytest.raises(ValueError, match="CT's grid"):
        mesh.cut_reason(save(tmp_path / "m.nii.gz", mask, shifted), edge)
    small = save(tmp_path / "s.nii.gz", mask[:30])
    with pytest.raises(ValueError, match="CT's grid"):
        mesh.cut_reason(small, edge)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("end", ["first", "last"])
def test_a_mask_touching_any_face_is_cut(tmp_path: Path, axis: int, end: str) -> None:
    lo, hi = [5, 5, 5], [15, 15, 15]
    if end == "first":
        lo[axis] = 0
    else:
        hi[axis] = 20
    path = save(
        tmp_path / "m.nii.gz", box((20, 20, 20), (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))
    )
    assert mesh.cut_reason(path) == f"cut by the scan's edge (axis {axis})"


VOXEL_ML = float(SPACING.prod()) / 1000  # 0.96 mm3


def test_under_min_ml_is_a_stray_label(tmp_path: Path) -> None:
    mask = box((40, 40, 40), (5, 5, 5), (17, 30, 6))  # 12 x 25 x 1 = 300 voxels, 0.288 ml
    assert mask.sum() * VOXEL_ML < mesh.MIN_ML
    path = save(tmp_path / "m.nii.gz", mask)
    assert mesh.cut_reason(path) == "absent or a stray label"


def test_at_least_min_ml_counts_as_a_structure(tmp_path: Path) -> None:
    mask = box((40, 40, 40), (5, 5, 5), (18, 30, 6))  # 13 x 25 x 1 = 325 voxels, 0.312 ml
    assert mask.sum() * VOXEL_ML >= mesh.MIN_ML
    assert mesh.cut_reason(save(tmp_path / "m.nii.gz", mask)) is None


def test_the_size_limit_is_a_volume_not_a_voxel_count(tmp_path: Path) -> None:
    # The same 200 voxels are 0.19 ml at 0.8 x 0.8 x 1.5 mm but 0.68 ml at 1.5 mm.
    mask = box((40, 40, 40), (5, 5, 5), (15, 25, 6))
    assert mesh.cut_reason(save(tmp_path / "fine.nii.gz", mask)) == "absent or a stray label"
    coarse = np.diag([-1.5, 1.5, 1.5, 1.0])
    assert mesh.cut_reason(save(tmp_path / "coarse.nii.gz", mask, coarse)) is None


def test_an_empty_mask_is_a_stray_label_not_a_crash(tmp_path: Path) -> None:
    path = save(tmp_path / "m.nii.gz", np.zeros((8, 8, 8), bool))
    assert mesh.cut_reason(path) == "absent or a stray label"


# The reference set's girdle and rib rules (reference_rules) are run through
# main() with cut_reason and the surface builders replaced by stubs, so
# only the rules and the manifest they produce are exercised.

TETRA = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], dtype=np.float64)
TETRA_TRIANGLES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
TETRA_ML = 1000 / 6 / 1000


def run_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reasons: dict[str, str],
    which: str = "reference",
    faces: set[str] | None = None,
    shares: dict[str, float] | None = None,
) -> dict[str, Any]:
    surfaced: list[str] = []
    shares = shares or {}

    def fake_reason(path: Path, outside: object = None) -> str | None:
        return reasons.get(path.name.removesuffix(".nii.gz"))

    def fake_surface(path: Path, max_triangles: int, **_: object) -> tuple[Any, Any, float, float]:
        label = path.name.removesuffix(".nii.gz")
        surfaced.append(label)
        return TETRA + len(surfaced), TETRA_TRIANGLES.copy(), TETRA_ML, shares.get(label, 0.0)

    def fake_faces(path: Path, outside: object = None) -> set[str]:
        return {"I"} if faces is None else faces

    monkeypatch.setattr(mesh, "cut_reason", fake_reason)
    monkeypatch.setattr(mesh, "surface", fake_surface)
    monkeypatch.setattr(mesh, "cut_faces", fake_faces)
    seg = tmp_path / "seg"
    seg.mkdir(exist_ok=True)
    argv = ["mesh.py", "--case", "c", "--synthetic", "--seg-dir", str(seg),
            "--out-dir", str(tmp_path)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", [*argv, "--set", which])
    mesh.main()
    manifest: dict[str, Any] = json.loads((tmp_path / f"c.{which}.manifest.json").read_text())
    manifest["surfaced"] = surfaced
    return manifest


def dropped(manifest: dict[str, Any]) -> dict[str, str]:
    return {d["label"]: d["reason"] for d in manifest["dropped"]}


def test_a_whole_reference_body_keeps_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = run_main(tmp_path, monkeypatch, {})
    assert manifest["dropped"] == []
    assert [n["name"] for n in manifest["nodes"]] == [node_name(s.term) for s in REFERENCE]
    assert not (tmp_path / "c.landmarks.glb").exists()


@pytest.mark.parametrize("bone", GIRDLE)
def test_one_cut_girdle_bone_drops_both_girdles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bone: str
) -> None:
    manifest = run_main(tmp_path, monkeypatch, {bone: "cut by the scan's edge (axis 2)"})
    reasons = dropped(manifest)
    assert set(reasons) == set(GIRDLE)
    assert reasons[bone] == "cut by the scan's edge (axis 2)"
    for other in set(GIRDLE) - {bone}:
        assert reasons[other] == f"shoulder girdle dropped: {bone} cut"
    kept = {n["label"] for n in manifest["nodes"]}
    assert not kept & {s.name for s in REFERENCE if s.label in GIRDLE}


def test_the_girdle_reason_names_every_cut_bone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = {
        "clavicula_right": "cut by the scan's edge (axis 0)",
        "humerus_left": "absent or a stray label",
    }
    reasons = dropped(run_main(tmp_path, monkeypatch, cut))
    assert reasons["scapula_left"] == "shoulder girdle dropped: clavicula_right, humerus_left cut"
    assert reasons["clavicula_right"] == cut["clavicula_right"]
    assert reasons["humerus_left"] == cut["humerus_left"]


def test_cut_humeri_are_still_meshed_as_landmarks_but_absent_ones_are_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = {"scapula_left": "cut by the scan's edge (axis 1)", "humerus_right": "not segmented"}
    manifest = run_main(tmp_path, monkeypatch, cut)
    assert (tmp_path / "c.landmarks.glb").exists()
    # humerus_left was dropped only for symmetry, so its joint end is still measured.
    assert "humerus_left" in manifest["surfaced"]
    assert "humerus_right" not in manifest["surfaced"]


def test_a_cut_femur_is_dropped_without_touching_the_girdle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = run_main(tmp_path, monkeypatch, {"femur_left": "cut by the scan's edge (axis 2)"})
    assert dropped(manifest) == {"femur_left": "cut by the scan's edge (axis 2)"}
    assert (tmp_path / "c.landmarks.glb").exists()


def test_a_run_without_landmarks_removes_an_earlier_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "c.landmarks.glb").write_bytes(b"old")
    run_main(tmp_path, monkeypatch, {})
    assert not (tmp_path / "c.landmarks.glb").exists()


def test_a_humerus_cut_at_its_head_is_not_a_landmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = {"humerus_left": "cut by the scan's edge (axis 2)"}
    manifest = run_main(tmp_path, monkeypatch, cut, faces={"S"})
    assert "humerus_left" not in manifest["surfaced"]
    note = next(d for d in manifest["dropped"] if d["label"] == "humerus_left")
    assert note["landmark"] == "not used: cut at S"
    # Its partner was dropped only for symmetry, so it is whole and still measured.
    assert "humerus_right" in manifest["surfaced"]


@pytest.mark.parametrize(
    ("label", "reason", "faces", "ok"),
    [
        ("humerus_left", "cut by the scan's edge (axis 2)", {"I"}, True),
        ("humerus_left", "cut by the scan's edge (axis 2)", {"S"}, False),
        ("femur_right", "cut by the scan's edge (axis 0)", {"I", "R"}, False),
        ("humerus_right", "shoulder girdle dropped: scapula_left cut", set(), True),
        ("femur_left", "absent or a stray label", set(), False),
        ("rib_left_1", "cut by the scan's edge (axis 2)", {"I"}, False),
    ],
)
def test_landmark_ok(label: str, reason: str, faces: set[str], ok: bool) -> None:
    assert mesh.landmark_ok(label, reason, faces) is ok


def test_reference_rules_leave_the_input_alone() -> None:
    reasons: dict[str, str | None] = {"rib_left_4": "cut by the scan's edge (axis 0)"}
    ruled = mesh.reference_rules(reasons)
    assert ruled["rib_right_4"] == "its pair rib_left_4 is missing"
    assert reasons == {"rib_left_4": "cut by the scan's edge (axis 0)"}


@pytest.mark.parametrize(
    ("index", "expected"),
    [((0, 10), "I"), ((-1, 10), "S"), ((10, 0), "R"), ((10, -1), "L")],
)
def test_cut_faces_names_the_side_in_ras(
    tmp_path: Path, index: tuple[int, int], expected: str
) -> None:
    # FLIPPED runs x towards the right as the index falls, as real CTs do.
    mask = box((20, 20, 20), (5, 5, 5), (15, 15, 15))
    axis_k, z = index
    if index[0] in (0, -1):
        mask[10, 10, axis_k] = True  # reaches the bottom or top slice
    else:
        mask[z, 10, 10] = True  # reaches the low or high x index
    assert mesh.cut_faces(save(tmp_path / "m.nii.gz", mask)) == {expected}


def test_trim_knobs_takes_off_a_lump_on_a_thin_neck_and_keeps_thin_rib() -> None:
    mask = np.zeros((40, 24, 20), bool)
    mask[2:38, 8:12, 8:12] = True  # the rib, 4 voxels across
    mask[20, 12:15, 10] = True  # a neck one voxel thin, three long
    mask[19:22, 15:18, 9:12] = True  # a 27-voxel lump beyond it
    mask[26:38, 4:8, 9:11] = True  # a flange 2 voxels thin, 96 voxels: part of the rib
    trimmed, ml = mesh.trim_knobs(mask, 0.02, np.ones(3))  # lump 0.54 ml, flange over 1 ml
    assert not trimmed[20, 16, 10]
    assert trimmed[25, 10, 10] and trimmed[34, 5, 10]
    assert ml == pytest.approx(0.02 * (mask.sum() - trimmed.sum()))
    assert mask.sum() - trimmed.sum() >= 27


def test_trim_knobs_keeps_a_ribs_own_thin_end() -> None:
    mask = np.zeros((60, 20, 20), bool)
    mask[2:40, 8:12, 8:12] = True  # the rib
    mask[40:46, 9, 9] = True  # thins to one voxel
    mask[46:50, 8:11, 8:11] = True  # and is thicker again at its tip
    mask[20, 12:15, 10] = True  # a lump on its side still goes
    mask[19:22, 15:18, 9:12] = True
    trimmed, _ = mesh.trim_knobs(mask, 0.02, np.ones(3))
    assert trimmed[49, 9, 9] and trimmed[42, 9, 9]
    assert not trimmed[20, 16, 10]


def test_cut_faces_names_both_ends_of_a_bone_cut_twice(tmp_path: Path) -> None:
    mask = box((20, 20, 30), (8, 8, 5), (12, 12, 25))
    outside = np.zeros(mask.shape, bool)
    outside[:, :, :5] = outside[:, :, 25:] = True
    path = save(tmp_path / "m.nii.gz", mask)
    assert mesh.cut_faces(path, (outside, FLIPPED)) == {"S", "I"}


@pytest.mark.parametrize(
    ("cut", "partner"), [("rib_left_3", "rib_right_3"), ("rib_right_11", "rib_left_11")]
)
def test_a_rib_whose_pair_is_cut_is_dropped_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: str, partner: str
) -> None:
    reasons = dropped(run_main(tmp_path, monkeypatch, {cut: "absent or a stray label"}))
    assert reasons == {cut: "absent or a stray label", partner: f"its pair {cut} is missing"}


def test_when_both_ribs_of_a_pair_are_cut_each_keeps_its_own_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = {"rib_left_12": "cut by the scan's edge (axis 2)", "rib_right_12": "not segmented"}
    assert dropped(run_main(tmp_path, monkeypatch, cut)) == cut


def test_the_organ_set_ignores_cuts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = run_main(
        tmp_path, monkeypatch, {"liver": "cut by the scan's edge (axis 2)"}, "organs"
    )
    assert manifest["dropped"] == []
    assert [n["name"] for n in manifest["nodes"]] == [node_name(s.term) for s in ORGANS]


def test_a_split_organ_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="aorta: 30.0% of its volume is outside"):
        run_main(tmp_path, monkeypatch, {}, shares={"aorta": 0.3})


def test_a_bone_in_pieces_warns_and_records_its_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = run_main(tmp_path, monkeypatch, {}, shares={"vertebrae_L2": 0.6})
    assert "warning: vertebrae_L2: 60.0%" in capsys.readouterr().err
    l2 = next(n for n in manifest["nodes"] if n["term"] == next(
        s.term for s in REFERENCE if s.label == "vertebrae_L2"
    ))  # fmt: skip
    assert l2["dropped_share"] == 0.6
    assert isinstance(manifest["dropped"], list)  # the dropped structures, a separate thing


def test_a_cut_organ_stops_the_reference_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="liver: cut by the scan"):
        run_main(tmp_path, monkeypatch, {"liver": "cut by the scan's edge (axis 2)"})


def test_a_split_organ_mask_has_its_dropped_share_measured(tmp_path: Path) -> None:
    # An ellipsoid cut in two by a 2-slice gap: the smaller half is dropped and counted.
    shape = (40, 40, 40)
    organ = ellipsoid(shape, np.array([10.0, 8.0, 20.0]))
    organ[:, :, 22:24] = False
    path = save(tmp_path / "split.nii.gz", organ)
    _, _, _, share = mesh.surface(path, 40000)
    labels, _ = mesh.ndimage.label(organ, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    assert share == pytest.approx(1 - sizes.max() / sizes.sum())
    assert share > mesh.MAX_DROPPED_SHARE


# The volume-keeping surface


def closed_volume_ml(vertices: FloatArray, triangles: npt.NDArray[np.uint32]) -> float:
    triangles, _ = mesh.outward(vertices, triangles)
    assert mesh.open_edges(triangles) == 0
    return abs(mesh.signed_volume(vertices, triangles)) / 1000


def test_an_ellipsoid_keeps_its_voxel_volume(tmp_path: Path) -> None:
    mask = ellipsoid((40, 40, 24), np.array([10.0, 7.0, 12.0]))
    path = save(tmp_path / "e.nii.gz", mask)
    vertices, triangles, voxel_ml, _ = mesh.surface(path, 40000)
    assert voxel_ml == pytest.approx(mask.sum() * SPACING.prod() / 1000)
    assert closed_volume_ml(vertices, triangles) == pytest.approx(
        voxel_ml, rel=mesh.MAX_VOLUME_DRIFT
    )
    # The exact ellipsoid is close too, though the voxels are what is kept.
    assert voxel_ml == pytest.approx(4 / 3 * math.pi * 10 * 7 * 12 / 1000, rel=0.05)


def test_a_thin_plate_keeps_its_voxel_volume(tmp_path: Path) -> None:
    # Two voxels thick: a fixed 0.5 contour of the blurred mask would shrink it a lot.
    mask = box((30, 30, 16), (5, 5, 7), (25, 25, 9))
    path = save(tmp_path / "plate.nii.gz", mask)
    vertices, triangles, voxel_ml, _ = mesh.surface(path, 40000, along_slices=True)
    assert closed_volume_ml(vertices, triangles) == pytest.approx(
        voxel_ml, rel=mesh.MAX_VOLUME_DRIFT
    )


def test_the_surface_lies_where_the_affine_puts_the_mask(tmp_path: Path) -> None:
    mask = ellipsoid((40, 40, 24), np.array([10.0, 7.0, 12.0]))
    vertices, _, _, _ = mesh.surface(save(tmp_path / "e.nii.gz", mask), 40000)
    ijk_centre = np.argwhere(mask).mean(0)
    ras_centre = FLIPPED[:3, :3] @ ijk_centre + FLIPPED[:3, 3]
    np.testing.assert_allclose((vertices.min(0) + vertices.max(0)) / 2, ras_centre, atol=1.0)


def test_smoothest_bisects_to_the_target_volume() -> None:
    crop = np.pad(ellipsoid((30, 30, 20), np.array([8.0, 6.0, 10.0])), 2).astype(np.float32)
    zoomed = mesh.ndimage.zoom(crop, mesh.UPSAMPLE, order=1, grid_mode=True, mode="nearest")
    fine = np.asarray(zoomed, dtype=np.float32)
    voxel_mm3 = float(crop.sum() * SPACING.prod())
    for share in (0.9, 1.0, 1.1):
        poly, cut = mesh.smoothest(fine, SPACING, 1.0, share * voxel_mm3)
        assert cut == 0
        assert mesh.enclosed_volume(poly) == pytest.approx(share * voxel_mm3, rel=0.01)


def test_only_the_largest_piece_counts_for_a_single_structure(tmp_path: Path) -> None:
    big = box((40, 30, 20), (4, 5, 5), (20, 25, 15))
    stray = box((40, 30, 20), (30, 10, 8), (34, 14, 12))
    path = save(tmp_path / "m.nii.gz", big | stray)
    vertices, triangles, voxel_ml, share = mesh.surface(path, 40000)
    assert voxel_ml == pytest.approx(big.sum() * SPACING.prod() / 1000)
    assert share == pytest.approx(stray.sum() / (big.sum() + stray.sum()))
    assert closed_volume_ml(vertices, triangles) == pytest.approx(
        voxel_ml, rel=mesh.MAX_VOLUME_DRIFT
    )


def two_balls(gap: int) -> tuple[Mask, Mask, FloatArray]:
    """A large and a small ball in 1.5 mm voxels, their near sides gap voxels apart."""
    grid = np.indices((64, 40, 40)).transpose(1, 2, 3, 0) - 20
    apart = np.array([13 + 8 + gap, 0, 0])
    large, small = (grid**2).sum(-1) <= 169, ((grid - apart) ** 2).sum(-1) <= 64
    return large, small, np.diag([1.5, 1.5, 1.5, 1.0])


def test_a_part_the_blur_separates_is_counted_not_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The balls hang together by a bridge one voxel thin, which this blur breaks.
    monkeypatch.setattr(mesh, "BLUR_VOXELS", (1.0,))
    large, small, affine = two_balls(gap=6)
    mask = large | small
    mask[33:42, 20, 20] = True
    path = save(tmp_path / "m.nii.gz", mask, affine)
    vertices, triangles, voxel_ml, share = mesh.surface(path, 40000)
    assert share == pytest.approx(small.sum() / mask.sum(), abs=0.02)
    assert share > mesh.MAX_DROPPED_SHARE
    # The large ball is not blown up to make up for the small one.
    large_ml = float(large.sum()) * 1.5**3 / 1000
    assert closed_volume_ml(vertices, triangles) == pytest.approx(large_ml, rel=0.02)
    assert voxel_ml == pytest.approx(large_ml, rel=0.02)


def test_a_lighter_blur_keeps_a_thin_bridge(tmp_path: Path) -> None:
    large, small, affine = two_balls(gap=6)
    mask = large | small
    mask[33:42, 20, 20] = True
    crop = np.pad(mask, 2).astype(np.float32)
    zoomed = mesh.ndimage.zoom(crop, mesh.UPSAMPLE, order=1, grid_mode=True, mode="nearest")
    fine = np.asarray(zoomed, dtype=np.float32)
    _, cut = mesh.smoothest(fine, np.full(3, 1.5), mesh.BLUR_VOXELS[0], mask.sum() * 1.5**3)
    assert cut > mesh.MAX_DROPPED_SHARE  # the first blur breaks it
    _, _, voxel_ml, share = mesh.surface(save(tmp_path / "m.nii.gz", mask, affine), 40000)
    assert share == 0
    assert voxel_ml == pytest.approx(mask.sum() * 1.5**3 / 1000)


def test_a_hollow_is_not_a_separate_piece(tmp_path: Path) -> None:
    large, _, affine = two_balls(gap=0)
    grid = np.indices(large.shape).transpose(1, 2, 3, 0) - 20
    path = save(tmp_path / "m.nii.gz", large & ((grid**2).sum(-1) > 25), affine)
    assert mesh.surface(path, 40000)[3] == 0


def test_a_hollow_shape_keeps_its_outer_size(tmp_path: Path) -> None:
    large, _, affine = two_balls(gap=0)
    grid = np.indices(large.shape).transpose(1, 2, 3, 0) - 20
    path = save(tmp_path / "m.nii.gz", large & ((grid**2).sum(-1) > 100), affine)
    vertices, triangles, voxel_ml, _ = mesh.surface(path, 40000)
    outer_ml = float(large.sum()) * 1.5**3 / 1000
    assert voxel_ml == pytest.approx(outer_ml)
    assert closed_volume_ml(vertices, triangles) == pytest.approx(outer_ml, rel=0.02)


def rib() -> Mask:
    """Half a ring of 32 mm radius, 6 mm thick, slanted across the slices."""
    turn = np.linspace(0, np.pi, 300)
    line = np.stack([8 + 26 * np.sin(turn), 30 + 16 * np.cos(turn), 40 + 32 * np.cos(turn)], 1)
    off_line = np.ones((52, 76, 54), bool)
    off_line[tuple(np.round(line / SPACING).astype(int).T)] = False
    return np.asarray(mesh.ndimage.distance_transform_edt(off_line, sampling=SPACING) <= 3)


def test_a_rib_keeps_its_length(tmp_path: Path) -> None:
    mask = rib()
    path = save(tmp_path / "rib.nii.gz", mask)
    vertices, _, _, _ = mesh.surface(path, 10**9, along_slices=True, centreline=True)
    assert mesh.end_gap(mask, FLIPPED, vertices) < 1.5


def test_end_gap_measures_a_surface_that_stops_short() -> None:
    mask = box((12, 12, 60), (4, 4, 5), (8, 8, 55))
    points = np.argwhere(mask) @ FLIPPED[:3, :3].T
    top = points[:, 2].max()
    assert mesh.end_gap(mask, FLIPPED, points) == pytest.approx(0, abs=0.6)
    short = points[points[:, 2] <= top - 9]
    assert mesh.end_gap(mask, FLIPPED, short) == pytest.approx(9, abs=1.0)
    bottom = points[points[:, 2] >= points[:, 2].min() + 9]
    assert mesh.end_gap(mask, FLIPPED, bottom) == pytest.approx(9, abs=1.0)


def test_end_gap_sees_a_lost_tip_beside_a_bend() -> None:
    mask = box((40, 12, 60), (4, 4, 5), (8, 8, 55)) | box((40, 12, 60), (4, 4, 51), (14, 8, 55))
    points = np.argwhere(mask) @ FLIPPED[:3, :3].T  # the far end is a short hook
    short = points[np.abs(points[:, 0]) <= np.abs(points[:, 0]).max() - 7]
    assert mesh.end_gap(mask, FLIPPED, short) > 6


def test_a_short_rib_warns_and_its_gap_to_the_whole_mask_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mask = box((12, 12, 60), (4, 4, 5), (8, 8, 55))
    (tmp_path / "seg").mkdir()
    for label in ("rib_left_5", "rib_right_5"):
        save(tmp_path / "seg" / f"{label}.nii.gz", mask)
    whole = np.argwhere(mask) @ FLIPPED[:3, :3].T + FLIPPED[:3, 3]
    near = whole[whole[:, 2] <= whole[:, 2].max() - 9]
    surfaces = iter([near, whole])  # the left rib's surface stops short, the right one's does not
    measured = mesh.end_gap

    def trim(mask: Mask, *_: object) -> tuple[Mask, float]:
        cut = mask.copy()
        cut[:, :, 46:] = False  # the trimming itself took the end off
        return cut, 0.0

    def gap(mask: Mask, affine: FloatArray, _: FloatArray) -> float:
        return measured(mask, affine, next(surfaces))

    monkeypatch.setattr(mesh, "trim_knobs", trim)
    monkeypatch.setattr(mesh, "end_gap", gap)
    manifest = run_main(tmp_path, monkeypatch, {})
    gaps = [n["end_gap_mm"] for n in manifest["nodes"] if "end_gap_mm" in n]
    assert gaps == [pytest.approx(9, abs=1.0), pytest.approx(0, abs=0.1)]
    warnings = capsys.readouterr().err
    assert "rib_left_5: its surface stops" in warnings and "rib_right_5" not in warnings


def test_the_walk_does_not_jump_a_gap_along_a_short_axis() -> None:
    spacing = np.array([1.0, 1.0, 4.0])  # a slice is farther than three voxels in it
    line = np.array([[x, 0, 0] for x in (*range(10), *range(12, 20))]) * spacing
    along, way = mesh.walk(line, spacing)
    assert np.isinf(along).sum() in (8, 10)
    assert len(way) in (8, 10)


def test_the_walk_runs_between_the_ends_of_a_bone_that_folds_back() -> None:
    bar = [(x, 0, 0) for x in range(41)]
    hooks = [(0, 1, 0), (0, 2, 0), (40, 1, 0), (40, 2, 0)]
    folds = [(x, 3, 0) for x in (*range(11), *range(30, 41))]  # ends at x = 10 and 30
    voxels = np.array([*bar, *hooks, *folds], dtype=np.float64)
    _, way = mesh.walk(voxels, np.ones(3))
    assert {tuple(voxels[i]) for i in way[[0, -1]]} == {(10, 3, 0), (30, 3, 0)}


def test_straightening_turns_a_step_between_slices_into_a_bend() -> None:
    crop = box((24, 16, 60), (8, 5, 4), (13, 10, 56)).astype(np.float32)
    crop[:, :, 30:] = np.roll(crop[:, :, 30:], 3, axis=0)  # the chest moved between two slices
    zoomed = mesh.ndimage.zoom(crop, mesh.UPSAMPLE, order=1, grid_mode=True, mode="nearest")
    fine = np.asarray(zoomed, dtype=np.float32)
    straight = mesh.straighten(fine, np.argwhere(crop > 0) * SPACING, SPACING)

    def jump(field: npt.NDArray[np.float32]) -> float:
        middles = [mesh.ndimage.center_of_mass(field[:, :, k])[0] for k in range(20, 100)]
        return float(np.abs(np.diff(middles)).max())

    assert jump(fine) > 1.4
    assert jump(straight) < 0.5 * jump(fine)


def test_only_a_centreline_bone_is_straightened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    straightened: list[int] = []

    def straighten(fine: Any, *_: object) -> Any:
        straightened.append(1)
        return fine

    monkeypatch.setattr(mesh, "straighten", straighten)
    path = save(tmp_path / "m.nii.gz", box((20, 20, 30), (8, 8, 5), (12, 12, 25)))
    mesh.surface(path, 1000)
    assert not straightened
    mesh.surface(path, 1000, centreline=True)
    assert straightened


def test_the_slice_blur_evens_out_ripples_between_slices(tmp_path: Path) -> None:
    mask = box((40, 30, 48), (10, 8, 5), (30, 22, 43))
    for z in range(6, 42, 6):
        mask[30, 8:22, z : z + 3] = True  # three slices stick out by a voxel, three do not
    path = save(tmp_path / "plate.nii.gz", mask)

    def ripple(along_slices: bool) -> float:
        v = mesh.surface(path, 10**9, along_slices=along_slices)[0]
        side = v[(v[:, 0] < -22) & (abs(v[:, 1] - 12) < 3) & (abs(v[:, 2] - 36) < 18)]
        return float(side[:, 0].std())

    assert ripple(True) < 0.8 * ripple(False)


def broken_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, triangles: npt.NDArray[np.uint32], ml: float
) -> None:
    def surface(path: Path, cap: int, **_: object) -> tuple[Any, Any, float, float]:
        return TETRA.copy(), triangles.copy(), ml, 0.0

    monkeypatch.setattr(mesh, "surface", surface)
    monkeypatch.setattr(sys, "argv", ["mesh.py", "--case", "c", "--synthetic", "--seg-dir",
                                      str(tmp_path), "--out-dir", str(tmp_path)])  # fmt: skip
    mesh.main()


def test_an_open_surface_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="not closed"):
        broken_run(tmp_path, monkeypatch, TETRA_TRIANGLES[:3], TETRA_ML)


def test_a_surface_off_its_volume_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="off its voxel volume"):
        broken_run(tmp_path, monkeypatch, TETRA_TRIANGLES, TETRA_ML * 1.1)


def test_an_organ_run_leaves_the_reference_runs_landmarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marks = tmp_path / "c.landmarks.glb"
    marks.write_bytes(b"from the reference run")
    run_main(tmp_path, monkeypatch, {}, "organs")
    assert marks.exists()


def test_what_was_trimmed_before_counts_as_dropped(tmp_path: Path) -> None:
    large, small, affine = two_balls(gap=6)
    path = save(tmp_path / "rib.nii.gz", large | small, affine)
    share = mesh.surface(path, 40000, mask=large)[3]
    assert share == pytest.approx(small.sum() / (large.sum() + small.sum()))


def test_the_organ_set_needs_no_ct(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_ct(_: Path) -> None:
        raise AssertionError("the CT was read")

    monkeypatch.setattr(mesh, "scan_outside", no_ct)
    assert run_main(tmp_path, monkeypatch, {}, "organs")["dropped"] == []


def test_decimating_hard_keeps_the_surface_closed(tmp_path: Path) -> None:
    mask = ellipsoid((40, 40, 24), np.array([10.0, 7.0, 12.0]))
    path = save(tmp_path / "e.nii.gz", mask)
    _, full, _, _ = mesh.surface(path, 10**9)
    for budget in (200, 500, 2000):
        vertices, triangles, voxel_ml, _ = mesh.surface(path, budget)
        assert len(full) > 2.25 * budget
        assert len(triangles) <= 2.25 * budget
        assert closed_volume_ml(vertices, triangles) == pytest.approx(voxel_ml, rel=0.08)


def test_the_same_mask_gives_the_same_surface(tmp_path: Path) -> None:
    mask = ellipsoid((40, 40, 24), np.array([10.0, 7.0, 12.0]))
    path = save(tmp_path / "e.nii.gz", mask)
    a = mesh.surface(path, 2000)
    b = mesh.surface(path, 2000)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_an_empty_mask_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        mesh.surface(save(tmp_path / "m.nii.gz", np.zeros((8, 8, 8), bool)), 1000)


# Mesh helpers and the GLB writer


def test_signed_volume_and_winding() -> None:
    assert mesh.signed_volume(TETRA, TETRA_TRIANGLES) == pytest.approx(1000 / 6)
    assert mesh.signed_volume(TETRA, TETRA_TRIANGLES[:, ::-1]) == pytest.approx(-1000 / 6)


def test_open_edges_counts_holes_and_seams() -> None:
    assert mesh.open_edges(TETRA_TRIANGLES) == 0
    assert mesh.open_edges(TETRA_TRIANGLES[:3]) == 3
    assert mesh.open_edges(np.vstack([TETRA_TRIANGLES, [[0, 1, 2]]])) == 3


def test_outward_turns_an_inside_out_surface_the_right_way() -> None:
    triangles, normals = mesh.outward(TETRA, np.ascontiguousarray(TETRA_TRIANGLES[:, ::-1]))
    assert mesh.signed_volume(TETRA, triangles) > 0
    assert normals.shape == (4, 3)


def test_write_glb_names_nodes_by_term(tmp_path: Path) -> None:
    triangles, normals = mesh.outward(TETRA, TETRA_TRIANGLES)
    vertices = (TETRA / 1000).astype(np.float32)
    parts: list[dict[str, Any]] = [
        {"structure": s, "vertices": vertices, "triangles": triangles, "normals": normals}
        for s in REFERENCE[:2]
    ]
    mesh.write_glb(tmp_path / "a.glb", parts)
    mesh.write_glb(tmp_path / "b.glb", parts)
    data = (tmp_path / "a.glb").read_bytes()
    assert data == (tmp_path / "b.glb").read_bytes()
    assert len(data) % 4 == 0
    length = int.from_bytes(data[12:16], "little")
    gltf: dict[str, Any] = json.loads(data[20 : 20 + length])
    assert [n["name"] for n in gltf["nodes"]] == [node_name(s.term) for s in REFERENCE[:2]]
    assert gltf["nodes"][0]["extras"]["term"] == REFERENCE[0].term
