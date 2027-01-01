"""
Turns the masks from segment.py into one glTF binary (GLB) with a mesh per
structure, named by its UBERON ID, plus a manifest.

  python scripts/mesh.py --case s1086 [--seg-dir <dir>] [--out-dir <dir>]
      [--max-triangles 40000]

For each structure: crop the mask, upsample it 2x, blur it and contour it at
the level that keeps the mask's voxel volume, smooth lightly, keep the
largest connected piece, decimate it to at most --max-triangles (organs) or
--max-bone-triangles (bones) while it stays closed, and orient the normals
outward. Coordinates go from the CT's RAS millimetres to glTF metres (+Y up,
+Z anterior, +X the body's left), and the whole set is moved so its bounding
box is centred on the origin. If a blur separates a part from the rest, a
lighter one is tried. The share of a structure outside its largest piece (stray
voxels, a rib's trimmed knobs, a part no blur could keep attached) goes
into the manifest as dropped_share; above MAX_DROPPED_SHARE an organ stops the
run (an organ in two pieces is a segmentation problem, not noise), while a bone
only warns.

--set organs (the default) needs every organ; --set reference adds the trunk
skeleton and lists, rather than meshes, a bone the scan misses or cuts; a cut
rib or shoulder girdle bone takes its pair or the whole girdle with it. The CT
(--ct) shows where the scan ends. A femur or humerus left out whose head is
whole goes into <case>.landmarks.glb, for its joint centre only; assemble.py
and fit_body.py measure it and never export it. An organ that is absent or cut
by the scan stops the run. With body_trunc.nii.gz in the masks it also
writes <case>.outline.glb, the trunk outline in the same frame, which
assemble.py measures and never releases.

Writes data/work/<case>/<case>.<set>.glb and <case>.<set>.manifest.json with each node's
UBERON ID, system, licence, triangle count, volume and dropped share, and the
GLB's SHA-256. Every GLB's asset.copyright and asset.extras credit the source
dataset's creator, DOI and case, so a GLB copied on its own keeps its
attribution. It stops if any surface is open, non-manifold or inside out, or if its volume
is more than 5% off the mask's voxel volume. VTK runs on
one thread so the same masks give the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("VTK_SMP_BACKEND_IN_USE", "Sequential")

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import vtk  # noqa: E402
from scipy import ndimage  # noqa: E402
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from blender import refuse_real_scans  # noqa: E402
from structures import SETS, Structure, node_name  # noqa: E402

MIN_ML = 0.3  # a mask smaller than this is a stray label, not a bone (volume, not voxels)
PADDING_HU = -1020  # at or below: a scanner's fill beyond what it scanned, never tissue
LEVEL_STEPS = 12
SLICE_SMOOTHED = ("sternum", "rib_", "vertebrae_", "sacrum")
SLICE_BLURS = ((0.5, 1.5), (0.5, 1.0), (0.25, 0.5))  # (in-plane, along slices), source voxels
STERNUM_BLURS = ((1.0, 3.0), (0.75, 2.0), (0.5, 1.5))  # its ripples span several slices
KNOB_MAX_ML = 1.0  # a lump the opening separates from a rib is taken off below this volume
RIB_BIN_MM = 3.0
RIB_SMOOTH_MM = 9.0
RIB_LENGTH_LOSS_MM = 2.0  # taking knobs off may shorten a rib by at most this
MAX_END_GAP_MM = 3.0  # a rib's surface that stops shorter of the mask's ends than this warns
PAD = 2  # empty voxels around a crop, so the surface closes
UPSAMPLE = 2
BLUR_VOXELS = (1.0, 0.5, 0.25)  # Gaussian sigmas to try, in source voxels
BLUR_TOLERANCE = 0.02  # a blur is kept if the surface's volume is this close
MAX_VOLUME_DRIFT = 0.05  # a mesh may differ from its voxel volume by this share
# Limb bones run out of a trunk scan by design; their joint ends are what count.
LANDMARK_BONES = {"femur_left", "femur_right", "humerus_left", "humerus_right"}
OUTLINE = Structure("body_trunc", "outline", "trunk outline", "outline", (0.8, 0.8, 0.8))
# RAS millimetres to glTF metres: X = -R (the body's left), Y = S, Z = A.
RAS_TO_GLTF = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64) * 0.001
SOURCE_LICENCE = "CC-BY-4.0"
SOURCES = json.loads((ROOT / "sources.json").read_text())
# Pieces other than the largest may hold at most this share of a single
# structure's voxels: stray voxels are dropped, a split organ stops the run.
MAX_DROPPED_SHARE = 0.02


def triangles_of(poly: vtk.vtkPolyData) -> np.ndarray:
    return vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)


def decimate(poly: vtk.vtkPolyData, max_triangles: int) -> vtk.vtkPolyData:
    """Reduces to about max_triangles, keeping the surface closed and manifold.

    Either decimator can open a thin or holed bone (a rib, the sacrum), so each
    result is checked: quadric first, then DecimatePro, each at the target and
    then at 1.5 and 2.25 times it. If none stays closed the surface is kept whole.
    """
    for target in (max_triangles, max_triangles * 1.5, max_triangles * 2.25):
        reduction = 1 - target / poly.GetNumberOfCells()
        if reduction <= 0:
            break
        quadric = vtk.vtkQuadricDecimation()
        quadric.SetTargetReduction(reduction)
        quadric.VolumePreservationOn()
        pro = vtk.vtkDecimatePro()
        pro.SetTargetReduction(reduction)
        pro.PreserveTopologyOn()
        pro.SplittingOff()
        pro.BoundaryVertexDeletionOff()
        for decimator in (quadric, pro):
            decimator.SetInputData(poly)
            decimator.Update()
            out = decimator.GetOutput()
            if not open_edges(triangles_of(out)):
                return out
    return poly


def affine_of(image: nib.Nifti1Image) -> np.ndarray:
    """The image's voxel-to-RAS affine. A mask without one cannot be placed."""
    affine = image.affine
    if affine is None:
        raise ValueError("the image has no affine")
    return affine


def scan_outside(ct_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The part of a CT volume that was never scanned: the constant fill a
    scanner writes beyond its field of view (a circle in-plane, a slanted edge
    from a tilted gantry, empty end slices). Voxels at or below PADDING_HU
    (never tissue; air is about -1000 HU with noise) in regions that survive a
    small opening and join the volume's border, grown back through the fill
    so the thin end of a gantry wedge stays outside too. Returns the mask and
    the CT's affine, so masks can be checked against the same grid."""
    image = nib.Nifti1Image.from_filename(ct_path)
    fill = np.asanyarray(image.dataobj) <= PADDING_HU
    pad = ndimage.binary_opening(fill, structure=np.ones((3, 3, 3), dtype=bool))
    labels, _ = ndimage.label(pad)
    border = np.concatenate([
        labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(), labels[:, -1].ravel(),
        labels[:, :, 0].ravel(), labels[:, :, -1].ravel(),
    ])  # fmt: skip
    kept = np.isin(labels, np.setdiff1d(np.unique(border), [0]))
    return ndimage.binary_propagation(kept, mask=fill), affine_of(image)


def cut_reason(path: Path, outside: tuple[np.ndarray, np.ndarray] | None = None) -> str | None:
    """Why a mask cannot be a whole structure, or None if it is whole.

    Smaller than MIN_ML (measured with the voxel size from the affine, so the
    limit is the same at 0.8 mm and 1.5 mm), touching any face of the volume
    (the first or last slice, or the in-plane border), or touching the part of
    the volume that was never scanned (outside, from scan_outside): the scan
    cut it. A mask on another grid than the CT's raises ValueError.
    """
    if not path.exists():
        return "not segmented"
    image = nib.Nifti1Image.from_filename(path)
    data = np.asanyarray(image.dataobj) > 0
    if data.sum() * abs(np.linalg.det(affine_of(image)[:3, :3])) / 1000 < MIN_ML:
        return "absent or a stray label"
    for axis in range(3):
        k = np.flatnonzero(data.any(tuple(a for a in range(3) if a != axis)))
        if k[0] == 0 or k[-1] == data.shape[axis] - 1:
            return f"cut by the scan's edge (axis {axis})"
    if outside is not None and (ndimage.binary_dilation(data) & on_grid(image, outside)).any():
        return "cut by the scan's edge (unscanned padding)"
    return None


def on_grid(image: nib.Nifti1Image, outside: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The unscanned padding, after checking the mask lies on the CT's own grid."""
    pad, affine = outside
    if image.shape != pad.shape or not np.allclose(affine_of(image), affine, atol=1e-3):
        raise ValueError(f"{image.get_filename()} is not on the CT's grid")
    return pad


def cut_faces(path: Path, outside: tuple[np.ndarray, np.ndarray] | None = None) -> set[str]:
    """The sides of the body where the scan cuts a mask: "S" or "I" (its top
    or bottom slice), "L", "R", "A" or "P" (the in-plane border), named by the
    direction each face of the volume points in RAS. Where the mask meets
    unscanned padding (outside), the side is the direction from the mask's
    centre to each place where it meets it."""
    image = nib.Nifti1Image.from_filename(path)
    data = np.asanyarray(image.dataobj) > 0
    faces = set()
    for axis in range(3):
        k = np.flatnonzero(data.any(tuple(a for a in range(3) if a != axis)))
        if len(k) == 0:
            continue
        column = affine_of(image)[:3, axis]
        ras = int(np.argmax(np.abs(column)))
        up, down = "RAS"[ras], "LPI"[ras]  # the RAS axis's positive and negative ends
        high, low = (up, down) if column[ras] > 0 else (down, up)
        if k[0] == 0:
            faces.add(low)
        if k[-1] == data.shape[axis] - 1:
            faces.add(high)
    if outside is not None:
        contact = ndimage.binary_dilation(data) & on_grid(image, outside)
        places, count = ndimage.label(contact, structure=np.ones((3, 3, 3)))
        for place in range(1, count + 1):  # one by one: two opposite ends would average out
            at = np.argwhere(places == place).mean(0)
            towards = affine_of(image)[:3, :3] @ (at - np.argwhere(data).mean(0))
            ras = int(np.argmax(np.abs(towards)))
            faces.add("RAS"[ras] if towards[ras] > 0 else "LPI"[ras])
    return faces


def walk(voxels_mm: np.ndarray, spacing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The walk through a long bone's voxels (graph over 26 neighbours) from one
    end: each voxel's distance in mm (infinite in another piece) and the voxels
    on the way to the far end, in order."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    n = len(voxels_mm)
    reach = float(np.linalg.norm(spacing)) + 1e-3  # the 26-neighbourhood
    pairs = cKDTree(voxels_mm).query_pairs(r=reach, output_type="ndarray")
    steps = np.abs(voxels_mm[pairs[:, 0]] - voxels_mm[pairs[:, 1]])
    near = (steps <= spacing + 1e-3).all(1)  # reach can span two voxels along a short axis
    pairs, lengths = pairs[near], np.linalg.norm(steps[near], axis=1)
    graph = coo_matrix((lengths, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()

    def farthest(distances: np.ndarray) -> int:
        return int(np.argmax(np.where(np.isfinite(distances), distances, -1)))

    start = int(np.argmax(np.linalg.norm(voxels_mm - voxels_mm.mean(0), axis=1)))
    start = farthest(dijkstra(graph, directed=False, indices=start))
    along, before = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    way = [farthest(along)]
    while before[way[-1]] >= 0:
        way.append(int(before[way[-1]]))
    return along, np.array(way[::-1])


def trim_knobs(mask: np.ndarray, voxel_ml: float, spacing: np.ndarray) -> tuple[np.ndarray, float]:
    """Takes off lumps joined to a rib only by a thin neck: an opening (one
    voxel, 6-connected) separates them, the largest piece is grown back, and
    what is left over in pieces under KNOB_MAX_ML goes. Larger left-over
    pieces are thin parts of the rib itself and stay. So do the pieces on the
    walk from end to end if the rib would lose more than RIB_LENGTH_LOSS_MM
    without them: a rib's own end can be as thin as a knob's neck, and a mask
    does not tell them apart. Returns the mask and the volume taken off in ml."""
    six = ndimage.generate_binary_structure(3, 1)
    opened = ndimage.binary_opening(mask, structure=six)
    labels, count = ndimage.label(opened, structure=np.ones((3, 3, 3)))
    if count == 0:
        return mask, 0.0
    main = labels == int(np.argmax(np.bincount(labels.ravel())[1:])) + 1
    body = ndimage.binary_dilation(main, structure=six) & mask
    rest, _ = ndimage.label(mask & ~body, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(rest.ravel())[1:]
    small = np.flatnonzero(sizes * voxel_ml < KNOB_MAX_ML) + 1
    off = np.isin(rest, small)
    if off.any():
        pieces, _ = ndimage.label(mask, structure=np.ones((3, 3, 3)))
        whole = pieces == pieces[tuple(np.argwhere(main)[0])]
        voxels = np.argwhere(whole)
        along, way = walk(voxels * spacing, spacing)
        short, short_way = walk(np.argwhere(whole & ~off) * spacing, spacing)
        if along[way[-1]] - short[short_way[-1]] > RIB_LENGTH_LOSS_MM:
            off &= ~np.isin(rest, np.unique(rest[tuple(voxels[way].T)]))
    trimmed = mask & ~off
    return trimmed, float((mask.sum() - trimmed.sum()) * voxel_ml)


def reference_rules(reasons: dict[str, str | None]) -> dict[str, str | None]:
    """The drop rules of a reference body, applied to each label's cut_reason.

    A shoulder girdle with any bone cut is dropped on both sides, arm
    included, so a reference body is symmetric and nothing floats. Paired
    ribs go together: a rib whose partner is cut or missing is dropped too.
    Returns a new mapping; every dropped label has its reason.
    """
    reasons = dict(reasons)
    girdle = [f"{b}_{side}" for b in ("clavicula", "scapula", "humerus")
              for side in ("left", "right")]  # fmt: skip
    cut = [g for g in girdle if reasons.get(g)]
    if cut:
        for g in girdle:
            reasons[g] = reasons.get(g) or f"shoulder girdle dropped: {', '.join(cut)} cut"
    for k in range(1, 13):
        pair = (f"rib_left_{k}", f"rib_right_{k}")
        for a, b in (pair, pair[::-1]):
            if reasons.get(a) and not reasons.get(b):
                reasons[b] = f"its pair {a} is missing"
    return reasons


def landmark_ok(label: str, reason: str, faces: set[str]) -> bool:
    """Whether a dropped femur or humerus can still give its joint centre: it
    is in the scan, and the scan cuts it only at its far (inferior) end, so
    its head is whole."""
    if label not in LANDMARK_BONES or reason.startswith(("absent", "not segmented")):
        return False
    if not reason.startswith("cut by"):
        return True  # dropped by a rule (its girdle), not cut: the bone is whole
    return faces == {"I"}


def contour(image: vtk.vtkImageData, level: float) -> vtk.vtkFlyingEdges3D:
    edges = vtk.vtkFlyingEdges3D()
    edges.SetInputData(image)
    edges.SetValue(0, level)
    edges.ComputeNormalsOff()
    edges.Update()
    return edges


def finished(image: vtk.vtkImageData, level: float) -> tuple[vtk.vtkPolyData, float]:
    """Contour at level, smooth (windowed sinc), keep the largest piece. Also gives the
    share of the whole surface's volume that lies in the other pieces. An inner wall
    round a hollow is no piece: it is left out and not counted."""
    edges = contour(image, level)  # kept referenced: VTK must not lose it mid-pipeline
    smooth = vtk.vtkWindowedSincPolyDataFilter()
    smooth.SetInputConnection(edges.GetOutputPort())
    smooth.SetNumberOfIterations(30)
    smooth.SetPassBand(0.02)
    smooth.NormalizeCoordinatesOn()
    smooth.BoundarySmoothingOff()
    smooth.FeatureEdgeSmoothingOff()
    smooth.NonManifoldSmoothingOn()
    regions = vtk.vtkPolyDataConnectivityFilter()
    regions.SetInputConnection(smooth.GetOutputPort())
    regions.SetExtractionModeToAllRegions()
    regions.ColorRegionsOn()
    regions.Update()
    every = regions.GetOutput()
    if every.GetNumberOfCells() == 0:
        return every, 0.0
    points = vtk_to_numpy(every.GetPoints().GetData()).astype(np.float64)
    triangles = triangles_of(every)
    a, b, c = (points[triangles[:, i]] - points[0] for i in range(3))
    region = vtk_to_numpy(every.GetPointData().GetArray("RegionId"))[triangles[:, 0]]
    volumes = np.bincount(region, np.einsum("ij,ij->i", a, np.cross(b, c)) / 6)
    largest = int(np.argmax(np.abs(volumes)))
    solid = volumes * np.sign(volumes[largest])  # an inner wall is wound the other way
    cut = 1 - float(solid[largest] / solid[solid > 0].sum())
    regions.SetExtractionModeToSpecifiedRegions()
    regions.InitializeSpecifiedRegionList()
    regions.AddSpecifiedRegion(largest)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(regions.GetOutputPort())
    clean.Update()
    result = vtk.vtkPolyData()
    result.DeepCopy(clean.GetOutput())
    return result, cut


def enclosed_volume(poly: vtk.vtkPolyData) -> float:
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputData(poly)
    mass = vtk.vtkMassProperties()
    mass.SetInputConnection(triangulate.GetOutputPort())
    mass.Update()
    return mass.GetVolume()


def straighten(fine: np.ndarray, voxels_mm: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Removes steps along a long, thin bone (a rib) from its upsampled mask.

    The centreline is found by walking the mask's voxels from one end (graph
    distance over 26 neighbours) and averaging them in RIB_BIN_MM bins, then
    smoothed along its length (Gaussian, RIB_SMOOTH_MM), its ends held. The mask is warped by
    that smoothing's shift, interpolated along the walk distance of each fine
    sample's nearest voxel, before it is blurred and contoured, so a sideways
    step between scan slices (often breathing) becomes a gentle bend and the
    surface is never sheared.
    """
    from scipy.spatial import cKDTree

    along, _ = walk(voxels_mm, spacing)
    reached = np.isfinite(along)
    bins = (along[reached] // RIB_BIN_MM).astype(int)
    count = np.bincount(bins)
    used = count > 0
    raw = np.stack([np.bincount(bins, voxels_mm[reached][:, d]) for d in range(3)], 1)
    raw = raw[used] / count[used, None]
    if len(raw) < 4:
        return fine
    # Mirrored through its end points, the centreline keeps its ends where they are:
    # repeating them instead would pull both ends in and shorten the rib.
    sigma = RIB_SMOOTH_MM / RIB_BIN_MM
    pad = int(4 * sigma) + 1
    mirrored = np.pad(raw, ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd")
    shift = ndimage.gaussian_filter1d(mirrored, sigma, axis=0)[pad:-pad] - raw
    stations = (np.flatnonzero(used) + 0.5) * RIB_BIN_MM

    # Fine sample j sits at source index (j + 0.5) / UPSAMPLE - 0.5, i.e. in mm:
    grid = np.indices(fine.shape).reshape(3, -1).T
    mm = ((grid + 0.5) / UPSAMPLE - 0.5) * spacing
    nearest = cKDTree(voxels_mm).query(mm)[1]
    t = np.where(reached[nearest], along[nearest], stations[-1])
    move = np.stack([np.interp(t, stations, shift[:, d]) for d in range(3)], 1)
    # A sample at x takes the value from x - move: the shape moves by +move.
    source = (mm - move) / spacing
    source = (source + 0.5) * UPSAMPLE - 0.5
    warped = ndimage.map_coordinates(fine, source.T, order=1, mode="constant")
    return warped.reshape(fine.shape).astype(np.float32)


def end_gap(mask: np.ndarray, affine: np.ndarray, vertices: np.ndarray) -> float:
    """How far in mm a long bone's surface (RAS mm) stops short of its mask at the
    worse of its two ends, measured along the bone there. Volume cannot show this:
    a rib that is shorter and thicker holds the same."""
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    voxels = np.argwhere(labels == int(np.argmax(np.bincount(labels.ravel())[1:])) + 1)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    _, way = walk(voxels * spacing, spacing)
    line = voxels[way] @ affine[:3, :3].T + affine[:3, 3]
    gaps = []
    for tip, inner in ((line[0], line[: len(line) // 2]), (line[-1], line[len(line) // 2 :])):
        near = inner[np.linalg.norm(inner - tip, axis=1) < 10]
        out = tip - near.mean(0)
        out /= np.linalg.norm(out) + 1e-9
        close = vertices[np.linalg.norm(vertices - tip, axis=1) < 30]
        gaps.append(float(((tip - close) @ out).min()) if len(close) else 30.0)
    return max(0.0, *gaps)


def smoothest(
    fine: np.ndarray, spacing: np.ndarray, blur, target: float
) -> tuple[vtk.vtkPolyData, float]:
    """The finished surface of the upsampled mask blurred by `blur` source voxels
    (one value, or one per axis), at the contour level where all its pieces together
    hold the target volume (bisection). Only the largest is returned, with the share
    of the volume in the others: it is never blown up to make up for them."""
    field = ndimage.gaussian_filter(fine, np.asarray(blur, dtype=float) * UPSAMPLE)
    image = vtk.vtkImageData()
    image.SetDimensions(*field.shape)
    image.SetSpacing(*(spacing / UPSAMPLE))
    image.SetOrigin(*(-spacing * (UPSAMPLE - 1) / (2 * UPSAMPLE)))
    image.GetPointData().SetScalars(numpy_to_vtk(field.ravel(order="F"), deep=True))
    # The level is chosen on the finished surface (contoured and smoothed), so
    # neither the blur nor the smoothing moves its volume.
    low, high = 0.05, 0.95
    for _ in range(LEVEL_STEPS):
        level = (low + high) / 2
        poly, cut = finished(image, level)
        if enclosed_volume(poly) / (1 - cut) > target:
            low = level
        else:
            high = level
    return finished(image, (low + high) / 2)


def surface(
    path: Path,
    max_triangles: int,
    along_slices: bool = False,
    centreline: bool = False,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Returns (vertices in RAS mm, triangles, voxel volume in ml, dropped share).

    The dropped share is the part of the file's mask that the mesh does not
    hold: what the caller already took off (mask), the pieces beside the
    largest, and any part the blur separated from it. The voxel volume is that
    of the part the mesh holds, with any hollow inside it.

    The mask is upsampled 2x and blurred (Gaussian, one source voxel; half or a
    quarter where a thin, lobed structure would come apart), so the surface
    follows a smooth field instead of voxel steps. The contour level is
    then chosen, by bisection, so the surface encloses the mask's own voxel
    volume: a fixed 0.5 would shrink a thin bone such as a rib by up to 12%.
    A light windowed-sinc pass (Taubin-like, volume-keeping) removes the rest
    of the noise.
    """
    image = nib.Nifti1Image.from_filename(path)
    raw = np.asanyarray(image.dataobj) > 0
    data = raw if mask is None else mask
    if not data.any():
        raise ValueError(f"{path.name} is empty")
    # The volume to keep is that of the largest piece. Stray voxels a segmentation
    # leaves elsewhere are dropped and do not count.
    labels, count = ndimage.label(data, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    data = labels == int(sizes.argmax()) + 1  # the contour level must be tuned on what is kept
    kept = float(sizes.max()) / float(raw.sum())
    # The surface is the outer one, so a hollow inside it counts as inside: against
    # the wall's volume alone the whole shape would shrink.
    data = ndimage.binary_fill_holes(data)
    lo = np.maximum(np.argwhere(data).min(0) - 3, 0)
    hi = np.argwhere(data).max(0) + 4
    crop = np.pad(data[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], PAD).astype(np.float32)
    spacing = np.linalg.norm(affine_of(image)[:3, :3], axis=0)
    target = float(data.sum() * np.prod(spacing))

    # grid_mode keeps voxel centres aligned: fine sample j sits at (j + 0.5) / 2 - 0.5.
    fine = ndimage.zoom(crop, UPSAMPLE, order=1, grid_mode=True, mode="nearest")
    if along_slices:
        # Flat and long bones (sternum, ribs, vertebrae) show the segmentation's
        # slice-to-slice wobble as ripples, so they are blurred more along the
        # slice axis than in-plane.
        axis = int(np.argmax(np.abs(affine_of(image)[2, :3])))
        label = path.name.removesuffix(".nii.gz")
        ladder = STERNUM_BLURS if label == "sternum" else SLICE_BLURS
        blurs = [tuple(z if a == axis else xy for a in range(3)) for xy, z in ladder]
    else:
        blurs = list(BLUR_VOXELS)
    if centreline:
        fine = straighten(fine, np.argwhere(crop > 0) * spacing, spacing)
    poly, cut = smoothest(fine, spacing, blurs[0], target)
    for blur in blurs[1:]:
        volume_kept = abs(enclosed_volume(poly) / (target * (1 - cut)) - 1) <= BLUR_TOLERANCE
        if volume_kept and cut <= MAX_DROPPED_SHARE:
            break
        # A thin, lobed organ (the pancreas) can need a lighter blur, and so can a
        # thin bridge: a heavy blur breaks it and separates the part beyond.
        lighter, lighter_cut = smoothest(fine, spacing, blur, target)
        if lighter_cut <= max(cut, MAX_DROPPED_SHARE):
            poly, cut = lighter, lighter_cut
    target *= 1 - cut

    if poly.GetNumberOfCells() > max_triangles:
        poly = decimate(poly, max_triangles)

    points = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    triangles = triangles_of(poly)
    # The padded crop's first voxel sits at the origin.
    ijk = points / spacing + lo - PAD
    ras = ijk @ affine_of(image)[:3, :3].T + affine_of(image)[:3, 3]
    return ras, triangles.astype(np.uint32), target / 1000, 1 - kept * (1 - cut)


def outward(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orients triangles outward and returns (triangles, vertex normals)."""
    poly = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices.astype(np.float32), deep=True))
    poly.SetPoints(points)
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, 3 * len(triangles) + 1, 3, dtype=np.int64)
    cells.SetData(
        numpy_to_vtk(offsets, deep=True),
        numpy_to_vtk(triangles.ravel().astype(np.int64), deep=True),
    )
    poly.SetPolys(cells)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOff()
    normals.ComputePointNormalsOn()
    normals.Update()
    out = normals.GetOutput()
    tris = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.uint32)
    return tris, vtk_to_numpy(out.GetPointData().GetNormals()).astype(np.float32)


def open_edges(triangles: np.ndarray) -> int:
    """Edges used by other than exactly two triangles: holes or non-manifold seams."""
    edges = np.sort(
        np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts != 2).sum())


def signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def credit(case: str) -> dict:
    """The attribution a GLB built from case carries: creator, DOI, licence, case."""
    if case not in SOURCES["cases"]:
        sys.exit(f"{case} is not in sources.json, so its source cannot be credited")
    source = SOURCES["sources"][SOURCES["cases"][case]["source"]]
    return {
        "copyright": (
            f"Derived from case {case} of the {source['title']} by {source['creator']}, "
            f"doi:{source['doi']}, licensed {source['licence']}"
        ),
        "extras": {
            "source": source["title"],
            "creator": source["creator"],
            "doi": source["doi"],
            "licence": source["licence"],
            "case": case,
        },
    }


def write_glb(path: Path, parts: list[dict], attribution: dict | None = None) -> None:
    """Writes one node and mesh per part, each with its own material.

    attribution (from credit()) goes into asset.copyright and asset.extras.
    """
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "open-anatomy mesh.py", **(attribution or {})},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(parts)))}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [],
    }
    blob = bytearray()

    def add(array: np.ndarray, target: int, component: int, kind: str) -> int:
        while len(blob) % 4:
            blob.append(0)
        gltf["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes, "target": target}
        )
        blob.extend(array.tobytes())
        accessor = {
            "bufferView": len(gltf["bufferViews"]) - 1,
            "componentType": component,
            "count": len(array) if kind != "SCALAR" else array.size,
            "type": kind,
        }
        if kind == "VEC3" and component == 5126:
            accessor["min"] = array.min(0).tolist()
            accessor["max"] = array.max(0).tolist()
        gltf["accessors"].append(accessor)
        return len(gltf["accessors"]) - 1

    for i, part in enumerate(parts):
        s: Structure = part["structure"]
        position = add(part["vertices"], 34962, 5126, "VEC3")
        normal = add(part["normals"], 34962, 5126, "VEC3")
        indices = add(part["triangles"].ravel(), 34963, 5125, "SCALAR")
        gltf["materials"].append(
            {
                "name": s.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*s.colour, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.6,
                },
            }
        )
        gltf["meshes"].append(
            {
                "name": node_name(s.term),
                "primitives": [
                    {
                        "attributes": {"POSITION": position, "NORMAL": normal},
                        "indices": indices,
                        "material": i,
                    }
                ],
            }
        )
        gltf["nodes"].append(
            {
                "name": node_name(s.term),
                "mesh": i,
                "extras": {
                    "term": s.term,
                    "name": s.name,
                    "system": s.system,
                    "licence": SOURCE_LICENCE,
                },
            }
        )

    while len(blob) % 4:
        blob.append(0)
    gltf["buffers"].append({"byteLength": len(blob)})
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    with path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--case", required=True)
    parser.add_argument("--seg-dir", type=Path, help="default: data/work/<case>/seg")
    parser.add_argument("--out-dir", type=Path, help="default: data/work/<case>")
    parser.add_argument("--set", choices=SETS, default="organs", help="structures to mesh")
    parser.add_argument("--max-triangles", type=int, default=40000, help="per organ")
    parser.add_argument("--max-bone-triangles", type=int, default=15000, help="per bone")
    parser.add_argument(
        "--synthetic", action="store_true", help="test masks with no source to credit"
    )
    parser.add_argument("--ct", type=Path, help="default: data/cases/<case>/ct.nii.gz")
    args = parser.parse_args()
    attribution = (
        {"copyright": "Synthetic test data", "extras": {"case": args.case}}
        if args.synthetic
        else credit(args.case)
    )

    work = args.out_dir or ROOT / "data" / "work" / args.case
    seg_dir = args.seg_dir or work / "seg"
    glb = work / f"{args.case}.{args.set}.glb"
    labels = [s.label for s in SETS[args.set]]
    ct_path = args.ct or ROOT / "data" / "cases" / args.case / "ct.nii.gz"
    masks = [seg_dir / f"{label}.nii.gz" for label in (*labels, "body_trunc")]
    refuse_real_scans(work, glb, ct_path, *masks)
    work.mkdir(parents=True, exist_ok=True)
    parts, missing, dropped, landmarks = [], [], [], []
    reasons, outside = {}, None
    if args.set == "reference":
        if not ct_path.exists() and not args.synthetic:
            sys.exit(f"{ct_path} is missing: the CT is needed to see where the scan ends")
        outside = scan_outside(ct_path) if ct_path.exists() else None
        reasons = reference_rules(
            {label: cut_reason(seg_dir / f"{label}.nii.gz", outside) for label in labels}
        )
    for s in SETS[args.set]:
        bone = s.system == "skeletal"
        cap = args.max_bone_triangles if bone else args.max_triangles
        path = seg_dir / f"{s.label}.nii.gz"
        reason = reasons.get(s.label)
        if reason and not bone:
            sys.exit(f"{s.label}: {reason} in {args.case}; organs must be whole")
        if reason:
            # Never exported, never capped. The femurs and humeri are still
            # meshed into the landmarks file for their joint centres.
            dropped.append({"label": s.label, "reason": reason})
            if s.label in LANDMARK_BONES and not reason.startswith(("absent", "not segmented")):
                faces = cut_faces(path, outside) if reason.startswith("cut by") else set()
                if landmark_ok(s.label, reason, faces):
                    landmarks.append(s)
                else:
                    # A head cut by the scan would fit a joint to the cut face.
                    dropped[-1]["landmark"] = f"not used: cut at {''.join(sorted(faces))}"
            continue
        knobless, trimmed_ml = None, 0.0
        if s.label.startswith("rib_") and path.exists():
            image = nib.Nifti1Image.from_filename(path)
            affine, whole = affine_of(image), np.asanyarray(image.dataobj) > 0
            knobless, trimmed_ml = trim_knobs(
                whole,
                float(abs(np.linalg.det(affine[:3, :3]))) / 1000,
                np.linalg.norm(affine[:3, :3], axis=0),
            )
        try:
            ras, triangles, voxel_ml, share = surface(
                path, cap,
                along_slices=s.label.startswith(SLICE_SMOOTHED),
                centreline=s.label.startswith("rib_"),
                mask=knobless if s.label.startswith("rib_") else None,
            )  # fmt: skip
        except ValueError:
            if not bone:
                sys.exit(f"{s.label}: the mask is empty in {args.case}; organs must be whole")
            missing.append(s.label)
            continue
        gap = None
        if s.label.startswith("rib_") and path.exists():
            gap = end_gap(whole, affine, ras)
            if gap > MAX_END_GAP_MM:
                print(f"warning: {s.label}: its surface stops {gap:.1f} mm short of its mask",
                      file=sys.stderr)  # fmt: skip
        if share > MAX_DROPPED_SHARE:
            message = (
                f"{s.label}: {share:.1%} of its volume is outside its largest piece"
                f"{f', {trimmed_ml:.1f} ml of it trimmed as knobs' if trimmed_ml else ''} "
                f"(at most {MAX_DROPPED_SHARE:.0%} may be dropped from an organ)"
            )
            if not bone:
                sys.exit(message)
            # A segmented bone often comes in pieces (a vertebra's processes, a
            # humerus leaving and re-entering the scan); its share is recorded
            # in the manifest and said here, not silently dropped.
            print(f"warning: {message}", file=sys.stderr)
        parts.append({
            "structure": s, "vertices": ras @ RAS_TO_GLTF.T, "triangles": triangles,
            "voxel_ml": voxel_ml, "trimmed_ml": round(trimmed_ml, 2), "dropped_share": share,
            "end_gap": gap,
        })  # fmt: skip

    everything = np.vstack([p["vertices"] for p in parts])
    centre = (everything.min(0) + everything.max(0)) / 2
    for p in parts:
        p["vertices"] = (p["vertices"] - centre).astype(np.float32)
        p["triangles"], p["normals"] = outward(p["vertices"], p["triangles"])
        name = p["structure"].label
        if open_edges(p["triangles"]):
            sys.exit(f"{name}: the surface is not closed and manifold")
        if signed_volume(p["vertices"], p["triangles"]) < 0:
            # VTK's auto-orientation can miss on a ragged fragment; a closed
            # surface with negative volume is simply wound the other way round.
            p["triangles"], p["normals"] = p["triangles"][:, ::-1].copy(), -p["normals"]
        if signed_volume(p["vertices"], p["triangles"]) <= 0:
            sys.exit(f"{name}: the normals point inward")
        p["drift"] = signed_volume(p["vertices"], p["triangles"]) * 1e6 / p["voxel_ml"] - 1
        if abs(p["drift"]) > MAX_VOLUME_DRIFT:
            sys.exit(f"{name}: the mesh's volume is {p['drift']:+.1%} off its voxel volume")

    write_glb(glb, parts, attribution)
    outline_path = seg_dir / "body_trunc.nii.gz"
    if args.set == "reference" and outline_path.exists():
        # The trunk outline, in the same frame, for assemble.py to measure. It is
        # the outer surface of a person's trunk, so it is never released.
        ras, triangles, _, _ = surface(outline_path, args.max_triangles)
        vertices = (ras @ RAS_TO_GLTF.T - centre).astype(np.float32)
        triangles, normals = outward(vertices, triangles)
        outline = {"structure": OUTLINE, "vertices": vertices, "triangles": triangles}
        outline["normals"] = normals
        write_glb(work / f"{args.case}.outline.glb", [outline], attribution)
    manifest = {
        "case": args.case,
        "set": args.set,
        "file": glb.name,
        "sha256": hashlib.sha256(glb.read_bytes()).hexdigest(),
        "attribution": attribution["copyright"],
        "units": "metres",
        "axes": "+Y superior, +Z anterior, +X the body's left",
        "centre_offset_m": [round(float(c), 6) for c in centre],
        "seg_dir": str(seg_dir.relative_to(ROOT)) if seg_dir.is_relative_to(ROOT) else str(seg_dir),
        "nodes": [
            {
                "name": node_name(p["structure"].term),
                "term": p["structure"].term,
                "label": p["structure"].name,
                "system": p["structure"].system,
                "licence": SOURCE_LICENCE,
                "triangles": int(len(p["triangles"])),
                "volume_ml": round(signed_volume(p["vertices"], p["triangles"]) * 1e6, 1),
                "voxel_volume_ml": round(p["voxel_ml"], 1),
                "volume_drift": round(p["drift"], 4),
                **({"knobs_trimmed_ml": p["trimmed_ml"]} if p.get("trimmed_ml") else {}),
                **({"dropped_share": round(p["dropped_share"], 4)} if "dropped_share" in p else {}),
                **({"end_gap_mm": round(p["end_gap"], 1)} if p.get("end_gap") is not None else {}),
            }
            for p in parts
        ],
    }
    manifest["missing"] = missing
    manifest["dropped"] = dropped
    landmarks_path = work / f"{args.case}.landmarks.glb"
    if args.set == "reference":  # an earlier run's would be measured for this one
        landmarks_path.unlink(missing_ok=True)
    if landmarks:
        # Cut bones, measured for their joint centres (femoral and humeral
        # heads) and never released, like the trunk outline.
        marks = []
        for s in landmarks:
            ras, triangles, _, share = surface(
                seg_dir / f"{s.label}.nii.gz", args.max_bone_triangles
            )
            if share > MAX_DROPPED_SHARE:
                print(f"warning: {s.label}, a landmark: {share:.1%} of its volume is outside "
                      "its largest piece", file=sys.stderr)  # fmt: skip
            vertices = (ras @ RAS_TO_GLTF.T - centre).astype(np.float32)
            triangles, normals = outward(vertices, triangles)
            marks.append({"structure": s, "vertices": vertices, "triangles": triangles,
                          "normals": normals})  # fmt: skip
        write_glb(landmarks_path, marks, attribution)
    (work / f"{args.case}.{args.set}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    for node in manifest["nodes"]:
        print(f"{node['name']}  {node['label']:20} {node['triangles']:>6} tris  "
              f"{node['volume_ml']:>8} ml")  # fmt: skip
    print(f"{glb}  sha256 {manifest['sha256']}")


if __name__ == "__main__":
    main()
