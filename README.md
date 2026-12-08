# open-anatomy

[![CI](https://github.com/Opening-Science/open-anatomy/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Opening-Science/open-anatomy/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

Human anatomy models built from openly licensed CT scans by scripts anyone can
run. Each organ and bone is segmented from a real CT, meshed, named by its
[UBERON](https://obophenotype.github.io/uberon/) or
[FMA](https://bioportal.bioontology.org/ontologies/FMA) ID, and placed inside
an open, rigged ANNY body. The same inputs give the same files.

**These models are for research, education and software. They are not
clinically validated and must not guide care.**

How a person's clinician-verified facts would change the body is designed in
[docs/personalisation.md](docs/personalisation.md); nothing of it is built yet.

## Where to start

- **See it work:** run `scripts/mesh_check.py` (see [How to build](#how-to-build)).
  It needs no download.
- **Pick something small:** issues labelled
  [good first issue](https://github.com/Opening-Science/open-anatomy/labels/good%20first%20issue).
- **Before a pull request:** read [CONTRIBUTING](CONTRIBUTING.md) and run what CI runs.

## What a build gives you

For each reference body, in the gitignored `data/` folder:

- `data/reference/<body>.reference.glb`: the ANNY body (skin and its 104-bone
  skeleton) with 59 to 65 CT structures, each its own node, parented to the
  ANNY bone it follows;
- `data/reference/<body>.report.json`: the fit (joint residuals, the share of
  each structure inside the skin) and the case's record (sex, age, recorded
  pathology, whether it shows typical anatomy);
- `data/work/<case>/<case>.reference.manifest.json`: every structure's ID,
  name, system, licence, triangles, volume, its drift from the voxel volume
  and the share of its voxels outside its largest piece, which is dropped.

| Reference | CT case | Recorded pathology | Typical anatomy |
| --- | --- | --- | --- |
| anny-adult-m | s0903, male, 88 | none | yes |
| anny-adult-f | s0859, female, 74 | inflammation (thorax) | yes |
| anny-adult-m-w0.95-h0.5.s0667 | s0667, male, 65 | none | yes |
| anny-adult-m-w1.0-h0.8.s1086 | s1086, male, 45 | tumour (thorax, abdomen) | **no: a pathological reference** |

The structures are the liver, gallbladder, stomach, pancreas, spleen, both
kidneys, heart, aorta and inferior vena cava, and the trunk skeleton: the
vertebrae, sacrum, ribs, sternum, clavicles, scapulae and hip bones, where the
scan covers them whole. A structure the scan cuts is left out, and a shoulder
girdle cut on either side is left out on both, so every body is symmetric; each
manifest lists what was left out and why.

**Modelled, not from the scan:** the costal cartilages. Their segmentation is
too broken to show, so each is a smooth bridge from a rib's front end to the
sternum (ribs up to the seventh whose end lies near the sternum, in left-right
pairs). Their node and manifest entry say `modelled: true`. Everything else is
segmented from the CT. The CTs were taken lying down and the ANNY bodies
stand, so organs sit as they do supine. The ages do not match either: the
ANNY bodies are young adults, while the people scanned were 45 to 88, so the
organs and bones are an older person's inside a young adult's shape.

Large inputs and outputs never go into git; [sources.json](sources.json) pins
every download and every build by SHA-256.

[`blender/fit_body.py`](blender/fit_body.py) fits the other way round, one to
one: the CT's organs and skeleton keep their true size and shape, and ANNY is
scaled, placed and posed so that its joints sit on the CT's. It runs through
`scripts/blender.py`, which checks the Blender version and refuses any path
under `data/vitronic/`:

```bash
python scripts/blender.py fit-body --body data/bodies/anny-adult-f.rigged.glb \
    --ct data/work/s0859/s0859.reference.glb --outline data/work/s0859/s0859.outline.glb \
    --landmarks data/work/s0859/s0859.landmarks.glb --case s0859 \
    --out data/onetoone/s0859.onetoone.glb --report data/onetoone/s0859.onetoone.json
```

Its GLB carries the same credit as a reference body's: the TotalSegmentator
dataset (CC BY 4.0, creator, DOI, case) and ANNY.

## How to build

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), Blender 5.2.x LTS, and a
GPU for segmentation (a CPU works, slowly).

Start with `mesh_check.py`: it needs no download and shows in a minute that
meshing works on your machine. The full build fetches about 27 GB first.

```bash
uv venv .venv -p 3.12 && uv pip install --python .venv/bin/python -e '.[pipeline]'
.venv/bin/python scripts/mesh_check.py          # no download: meshes synthetic shapes, checks the output
.venv/bin/python scripts/reference.py --render
```

`reference.py` runs, for each reference body:

1. `scripts/fetch.py`: downloads the case's TotalSegmentator archive from
   Zenodo, checks it against its pins, and unpacks the case. s0903, s0859 and
   s1086 come from the small subset (a 3.2 GB zip), s0667 from the full
   dataset (a 23.6 GB zip), so a default run fetches both, about 27 GB;
2. `scripts/segment.py`: TotalSegmentator's Apache-2.0 tasks only, scored
   against the dataset's own reference masks;
3. `scripts/mesh.py`: smooth, closed surfaces that keep each mask's volume;
4. `scripts/bake_anny.py`: the ANNY body, sized to the case by
   `scripts/size_body.py` (s1086 sits at ANNY's weight limit of 1.0 and is
   a little too slim for its CT,
   [#44](https://github.com/Opening-Science/open-anatomy/issues/44));
5. `blender/assemble.py`: the CT structures placed in the body and attached to
   its skeleton; with `--render`, front, three-quarter and trunk views.

`scripts/imaging.py` (a prototype) cuts axial, coronal and sagittal slices
through a reference body's own CT and places them inside the body; see
[docs/imaging-layer.md](docs/imaging-layer.md).

Self-checks, also run in CI:

```bash
.venv/bin/python scripts/mesh_check.py
.venv/bin/python scripts/imaging_check.py # the imaging layer's orientation and head guard
scripts/self-check.sh         # Blender's; skips without Blender
python3 scripts/bake_check.py # the ANNY bake's lock; --bake bakes again and compares
```

## Licences

- **Code** is under the [Apache License 2.0](LICENSE).
- **Assets** derived from CC BY sources go in [`assets/cc-by/`](assets/cc-by/),
  under CC BY; from CC BY-SA sources in [`assets/cc-by-sa/`](assets/cc-by-sa/).
  Share-alike material never mixes into the CC BY folder. No asset is
  released yet, so both folders hold only their LICENSE file.

## Credits

[NOTICE](NOTICE) has every credit line in full. In short:

- **TotalSegmentator dataset (CC BY 4.0): credit required.** Every mesh and
  slice here, and the CT-derived layers of every reference body, are derived
  from its CT scans; the skin and the body shape come from ANNY's CC0 shapes,
  not from a scan. Attribution is the licence's condition, not a courtesy.
  Cases s1086, s0903 and s0859 come from the small subset, s0667 from the
  full dataset. Anything you share that is built from them must carry a
  credit such as this one, ready to paste:

  > Contains material derived from the TotalSegmentator dataset v2.0.1 by
  > Jakob Wasserthal (https://doi.org/10.5281/zenodo.10047292 and small subset
  > https://doi.org/10.5281/zenodo.10047263), licensed under CC BY 4.0
  > (https://creativecommons.org/licenses/by/4.0/). Changes: the CT scans were
  > segmented, meshed, smoothed and, for the reference bodies, fitted into a
  > synthetic ANNY body.

  Every GLB built here carries this attribution in its asset copyright
  (creator, DOI and case), and a reference body's also credits ANNY.

  Please also cite Wasserthal et al., *Radiology: Artificial Intelligence*
  2023 ([10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)).
- **TotalSegmentator (Apache-2.0):** the segmentation code and the weights of
  the Apache-2.0 tasks we run. It is installed from PyPI, not redistributed
  here, and ships no NOTICE file of its own; NOTICE credits it, and if you
  redistribute its code, keep its licence with it.
- **ANNY (CC0 shapes, Apache-2.0 code):** CC0 asks for no credit; we credit
  NAVER LABS Europe anyway (arXiv:2511.03589), as good practice. The bake uses
  only the CC0 shapes, never ANNY's non-commercial SMPL/SMPL-X data.
- **MakeHuman (CC0):** ANNY's shapes derive from MakeHuman's; we credit the
  MakeHuman project as well.
- **BodyParts3D and HRA:** nothing from them is used in this repository's
  outputs, so no credit is needed. `blender/fit_atlas.py` can fit them; if
  you use it, credit them, and put BodyParts3D results (CC BY-SA) under
  `assets/cc-by-sa/`. It refuses BodyParts3D unless `--allow-share-alike` is
  given.

Non-commercial datasets and models, and scans of real people outside the
TotalSegmentator dataset's open CTs, are never used.

See [CONTRIBUTING](CONTRIBUTING.md) to take part.
