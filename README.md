# open-anatomy

[![CI](https://github.com/Opening-Science/open-anatomy/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Opening-Science/open-anatomy/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

Open, imaging-based human anatomy models that anyone can rebuild from scripts.

The models are built from openly licensed CT scans and open body models, not
from a single donor. Every step, from segmentation to the released glTF, is a
script in this repository, so the same inputs give the same files. TwinLLM and
OpenTwin load the releases as their inner anatomy layers.

**These models are for research, education and software. They are not
clinically validated and must not guide care.**

## Where to start

- **See it work:** run `scripts/mesh_check.py` (see [Build one case](#build-one-case)).
  It needs no download.
- **Pick something small:** issues labelled
  [good first issue](https://github.com/Opening-Science/open-anatomy/labels/good%20first%20issue).
- **Before a pull request:** read [CONTRIBUTING](CONTRIBUTING.md) and run what CI runs.

## Layers

| Layer    | What it shows                                                                    |
| -------- | -------------------------------------------------------------------------------- |
| skin     | the body surface, from an open parametric body (ANNY or MakeHuman)               |
| muscle   | the muscles                                                                      |
| skeleton | bones and joints, rigged to the ANNY skeleton                                    |
| organs   | organs and vessels, segmented from CT                                            |
| imaging  | the "MRI layer": the same segmented structures shown as slice planes or a volume |

Every mesh is named by its [UBERON](https://obophenotype.github.io/uberon/) or
[FMA](https://bioportal.bioontology.org/ontologies/FMA) ID.

## Pipeline

1. **Inputs:** only CC BY or CC0 data (see [Sources](#sources)).
2. **Segmentation:** [TotalSegmentator](https://github.com/wasserth/TotalSegmentator),
   using its Apache-2.0 tasks only (`total`, `body` and similar).
3. **Meshing:** per label, smooth, then surface nets or marching cubes (VTK).
4. **Blender, headless:** clean up the meshes, build a reference body for each
   sex and several body types, rig them, and export glTF levels of detail.
5. **Release:** versioned GLBs pinned by SHA-256, with a manifest listing each
   node's ID, body system and licence.

Large inputs and outputs (CT volumes, meshes) never go into git. They live in
the gitignored `data/` folder and are pinned by SHA-256.

## Sources

Only sources under CC BY or CC0 are used:

- TotalSegmentator CT dataset v2.0.1 (CC BY 4.0,
  [Zenodo 10047292](https://zenodo.org/records/10047292))
- AMOS (CC BY 4.0)
- CT-ORG (CC BY 3.0)
- HRA organs (CC BY 4.0)
- ANNY and MakeHuman body assets (CC0)

Non-commercial datasets and models, and scans of real people outside these
datasets, are never used. [NOTICE](NOTICE) carries the credit line for every
source.

## Licences

- **Code** is under the [Apache License 2.0](LICENSE).
- **Assets** derived from CC BY sources are in [`assets/cc-by/`](assets/cc-by/),
  under CC BY.
- **Assets** derived from CC BY-SA sources are in
  [`assets/cc-by-sa/`](assets/cc-by-sa/), under CC BY-SA. Share-alike material
  never mixes into the CC BY folder.

## Credits

[NOTICE](NOTICE) has every credit line in full. In short:

- **TotalSegmentator dataset (CC BY 4.0): credit required.** Every mesh and
  slice here, and the CT-derived layers of every reference body, are derived
  from its CT scans; the skin and the body shape come from ANNY's CC0 shapes,
  not from a scan. Attribution is the licence's condition, not a courtesy.
  Cases s1086, s0903 and s0859 come from the small subset. Anything you
  share that is built from them must carry a credit such as this one, ready
  to paste:

  > Contains material derived from the TotalSegmentator dataset v2.0.1 by
  > Jakob Wasserthal (https://doi.org/10.5281/zenodo.10047292 and small subset
  > https://doi.org/10.5281/zenodo.10047263), licensed under CC BY 4.0
  > (https://creativecommons.org/licenses/by/4.0/). Changes: the CT scans were
  > segmented, meshed, smoothed and, for the reference bodies, fitted into a
  > synthetic ANNY body.

  The GLBs that `mesh.py`, `imaging.py`, `assemble.py` and `fit_body.py` write
  name the dataset's creator, DOI and case in their asset copyright; the last
  two also credit ANNY. `cleanup_mesh.py` does not carry the credit over, so
  add it to what it writes.

  Please also cite Wasserthal et al., *Radiology: Artificial Intelligence*
  2023 ([10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)).
- **TotalSegmentator (Apache-2.0):** the segmentation code and the weights of
  the Apache-2.0 tasks we run. It is installed from PyPI, not redistributed
  here, and ships no NOTICE file of its own; NOTICE credits it, and if you
  redistribute its code, keep its licence with it.
- **ANNY (CC0 shapes, Apache-2.0 code):** CC0 asks for no credit; we credit
  NAVER LABS Europe anyway (arXiv:2511.03589), as good practice. The bake uses
  only the CC0 shapes, never ANNY's non-commercial SMPL/SMPL-X data.
- **BodyParts3D and HRA:** nothing from them is used in this repository's
  outputs, so no credit is needed. `blender/fit_atlas.py` can fit them; if
  you use it, credit them, and put BodyParts3D results (CC BY-SA) under
  `assets/cc-by-sa/`. It refuses BodyParts3D unless `--allow-share-alike` is
  given.

Non-commercial datasets and models, and scans of real people outside the
TotalSegmentator dataset's open CTs, are never used.

## Personalisation (planned)

A person's clinician-verified facts will adjust the layers at load time. For
example, after a nephrectomy the model shows one kidney. A small rule map from
FHIR Condition and Procedure codes to anatomy edits will drive this, applied
on the person's own machine. The released base models stay generic. This is a
design only for now: see [docs/personalisation.md](docs/personalisation.md).

## Build one case

Needs Python 3.11+ (3.12 recommended), Blender 5.2+ for the render, and a GPU
for a quick segmentation (a CPU works, slowly).

Start with `mesh_check.py`: it needs no download and shows in a minute that
meshing works on your machine. The rest fetches a 3.2 GB subset first.

```bash
uv venv .venv -p 3.12 && uv pip install --python .venv/bin/python -e '.[pipeline]'
.venv/bin/python scripts/mesh_check.py          # no download: meshes synthetic shapes, checks the output
.venv/bin/python scripts/fetch.py               # 3.2 GB subset, checked, then case s1086
.venv/bin/python scripts/segment.py --case s1086
.venv/bin/python scripts/mesh.py --case s1086   # data/work/s1086/s1086.organs.glb and its manifest
blender --background --factory-startup --python scripts/render.py -- \
  --in data/work/s1086/s1086.organs.glb --out data/renders/s1086-organs-front.png
```

`fetch.py` downloads the pinned source from its official record, checks its
MD5 and SHA-256 against [sources.json](sources.json), and unpacks one case.
`segment.py` runs TotalSegmentator's `total` task for ten structures and scores
each against the dataset's own reference segmentation. `mesh.py` writes one GLB
with a closed mesh per structure, named by UBERON ID, and a manifest; the same
masks always give the same bytes. The GLB credits the dataset's creator, DOI
and case in its asset copyright, so the attribution travels with the file.

## Reference bodies

The bodies are ANNY (CC0 shapes): an adult male and an adult female, each
rigged with ANNY's own 104-bone skeleton. They are synthetic: no scan of any
person is used.

```bash
uv run --script scripts/bake_anny.py male data/bodies/anny-adult-m.rigged.glb
uv run --script scripts/bake_anny.py female data/bodies/anny-adult-f.rigged.glb
```

The bake is pinned by SHA-256 in [sources.json](sources.json);
`python3 scripts/bake_check.py --bake` bakes both again and compares.
`--weight` and `--height` bake a body of another size;
[`scripts/size_body.py`](scripts/size_body.py) picks the two that match a
segmented CT case best, by the rise from hips to shoulders and the trunk's
width and depth. No body of another size is pinned yet.

Each reference body puts one CT's organs and trunk skeleton inside an ANNY
body and attaches every structure to ANNY's skeleton. The male uses case s0903,
the female s0859, both from the TotalSegmentator dataset (CC BY 4.0):

```bash
.venv/bin/python scripts/reference.py --render   # data/reference/, data/renders/
```

[`blender/assemble.py`](blender/assemble.py) fits the CT to the body: height
from the hip and shoulder joints, width and depth from the trunk outlines. It
reports each joint's residual and the share of every structure inside the
skin. The CT was taken lying down and ANNY stands, so the organs sit as they do
supine. The ages do not match either: ANNY's bodies are young adults, while
s0903 was 88 and s0859 74 when scanned, so the organs and bones are an older
person's inside a young adult's shape. The released GLB's asset copyright credits the TotalSegmentator dataset
(creator, DOI, case) and ANNY. Other headless Blender 5.2.x scripts in [`blender/`](blender/) clean
meshes up and fit an atlas to a body limb by limb; `scripts/blender.py` runs
them all.

[`blender/fit_body.py`](blender/fit_body.py) fits the other way round: the CT's
organs and skeleton keep their true size, and ANNY is scaled, placed and posed
until its hips, spine, shoulders and upper arms follow the CT's. No reference
body is built this way yet.

## Imaging layer (prototype)

`scripts/imaging.py` cuts axial, coronal and sagittal slices through a
reference body's own CT, tints the segmented structures and places the slices
as textured planes inside the body. See
[docs/imaging-layer.md](docs/imaging-layer.md).

## Self-checks

```bash
.venv/bin/python scripts/mesh_check.py   # meshes synthetic ellipsoids; no download
.venv/bin/python scripts/imaging_check.py   # the imaging layer's orientation and head guard
scripts/self-check.sh                     # every Blender self-check; skips without Blender
python3 scripts/bake_check.py             # the bake's lock, and any baked body
.venv/bin/python scripts/surface_check.py <glb>   # any GLB: holes and faults, not texture seams
.venv/bin/python scripts/scan_damage.py --in <glb> --out <stem>   # a synthetic body as a scanner would give it: docs/scan-damage.md
.venv/bin/python scripts/scan_sheet.py --clean <glb> --damaged <glb> --body <glb> --out <png>   # that pair as a picture, no face drawn
```

See [CONTRIBUTING](CONTRIBUTING.md) to take part.
