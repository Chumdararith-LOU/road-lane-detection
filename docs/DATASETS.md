# Dataset audit (S1-04, Seyla)

## Team Drive inventory

Verified the ZIP file listings in the team Drive folder `Lane Detection` and sampled original BDD100K and CULane annotations. Sizes below are as displayed in Drive. The image counts describe archive contents. Final subset and condition counts depend on the pilot selection. See [dataset sources and licences](SOURCES.md).

| Archive | Size | Contents relevant to this project |
|---|---:|---|
| `BDD100K.zip` | 7.61 GB | 100K still-image tree with 70,000 train, 10,000 validation and 20,000 test JPEGs. The two `bdd100k_labels_images_*.json` files carry lane polylines, weather and time-of-day metadata. A separate 10K semantic segmentation package is also present. |
| `CULane.zip` | 42.61 GB | All 133,235 benchmark JPEGs have matching `.lines.txt` files. The corrected `annotations_new/` matching the three train/validation driver folders and the official split lists are included. An additional 5,400 example-video JPEGs are outside the benchmark folders. |
| `leftImg8bit_demoVideo.zip` | 6.50 GB | 2,899 PNG frames for qualitative demos. |
| `leftImg8bit_trainval_foggyDBF.zip` | 20.31 GB | 10,425 PNGs across three simulated fog densities for qualitative demos. |

## Status (2026-12-20)
- **Acquired:** BDD100K and CULane, stored in the team's shared Google Drive (link shared privately, never in Git). Do not download them again.
- **Not yet verified (S1-04):** Drive access for every member, directory structure, lane-annotation availability and completeness, file integrity, condition labels.

## Data each member needs locally
| Member | Needs | Not needed |
|---|---|---|
| Rith | `samples/` first; the ≈200-image pilot set (S1-05, 27 Dec); the full processed dataset on the RTX 3090 (S2) | Raw datasets on the Mac |
| Seyla | Raw BDD100K and CULane annotations, the raw image subsets being converted, space for conversion and validation outputs | Cityscapes |
| Phayuk | Representative road images under each condition with their lane annotations, for mask rendering and enhancement work | Full datasets |
| Phak | Synthetic masks for metric tests; the labelled validation split; the held-out test split only in S4-05 (from 15 Jan) | Raw datasets |
| Thorn | `samples/`, representative demo images, `MockPredictor`; the final trained model when released | Raw datasets, training data |

## BDD100K

- **Packages.** The 100K Images release contains a keyframe per video. For this Drive copy, use the 100K still-image tree and the train/validation JSONs under `bdd100k_labels_release/bdd100k/labels/`. The publisher also offers a standalone Lane Marking package with `lane_train.json` and `lane_val.json` for a fresh download. [Official download documentation](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)
- **Annotations.** The sampled records have `category=lane` with `laneType`, `laneDirection` and `poly2d`. The converter handles straight segments and Bézier paths, including the `CCCL` form in this archive. Use `parallel` for painted markings along the road in this copy and filter out crosswalks and curbs. Use `videoName` for the sequence ID when available and the 100K keyframe stem otherwise. [Release format](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst)
- **Conditions and imbalance.** The source distinguishes daytime, night and dawn/dusk, and includes weather such as rain, snow and fog. The published lane-label distribution is dominated by single white markings. Count the selected images by time, weather and lane presence before deciding how much sampling adjustment is needed. [Release fields](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst), [paper supplement](https://openaccess.thecvf.com/content_CVPR_2020/supplemental/Yu_BDD100K_A_Diverse_CVPR_2020_supplemental.pdf)
- **Pilot verification.** Parsed 206 train and 199 validation records from the shared JSONs. Compared `parallel` and `vertical` overlays on two images from each split. The sampled road-aligned markings use `parallel`, and the across-road stop lines use `vertical`.

## CULane

- **Packages.** The Drive ZIP contains all six benchmark drivers and the official lists. The full dataset has 133,235 frames (88,880 train, 9,675 validation, 34,680 test). The publisher supplies corrected `annotations_new` polylines for the train/validation folders. [Official dataset and downloads](https://xingangpan.github.io/projects/CULane.html)
- **Annotations.** Each image has a matching `.lines.txt` with whitespace-separated `x y` pairs per lane. The Drive ZIP repeats the driver folder name and nests the lists under `list/list/`. The converter reads that layout, prefers the corrected polylines, and groups frames by driver and clip. CULane can infer markings through occlusion. A present, empty annotation is a valid negative. A missing annotation is recorded separately. [Official annotation description](https://xingangpan.github.io/projects/CULane.html)
- **Conditions and imbalance.** Test scenario lists identify conditions such as night, shadow and no-line. Use the night list as evidence for `time=night`; retain the other original scenario labels. The lists provide limited time-of-day coverage and do not provide per-frame weather labels. Count selected clips as well as frames so a long clip does not obscure weak coverage. [Official dataset description](https://xingangpan.github.io/projects/CULane.html)
- **Pilot verification.** Converted one `driver_161_90frame` image using the corrected annotation with four lanes and one `driver_37_30frame` image with an empty annotation and a `night` tag from the official list.

## Cityscapes (qualitative demo)

- **Packages.** Both demo archives are present. DBF adds simulated fog to Cityscapes images, with several densities per scene. [Cityscapes downloads](https://www.cityscapes-dataset.com/downloads/), [Foggy Cityscapes-DBF](https://people.ee.ethz.ch/~csakarid/Model_adaptation_SFSU_dense/)
- **Use.** Select a few frames for qualitative examples of domain shift, including simulated fog. Cityscapes semantic classes do not supply the lane-marking targets this project needs. Demo images stay outside `annotations.jsonl`, the merged training set and quantitative evaluation. [Cityscapes classes](https://www.cityscapes-dataset.com/dataset-overview/)

## Pilot subset proposal

| Source | Proposed selection | Verify before approving |
|---|---|---|
| BDD100K | Use images matched to the Drive train/validation JSONs. Reserve separate video IDs for project validation and test from this labeled pool. | Full image-to-label join, condition counts and final project split assignments. |
| CULane | Start with `driver_161_90frame` from train/val (18,233 frames) and `driver_37_30frame` held out for test (3,357 frames, 180 in the night list). | Select entire clips and record the resulting sample counts. |
| Cityscapes | Pick a small demo set from distinct sequences. | Exact image IDs and demo usage under the source terms. |

The merged target in the [data policy](DATA_POLICY.md) is about 12,000 train, 1,500 validation and 1,500 test images. These are planning targets. Record final counts by source, split, sequence, time, weather, lane presence and missing-label status after applying the sequence split. Oversampling applies to train only.

## Annotation differences to review with Phayuk

BDD100K marks visible road markings by type. CULane focuses on a small set of ego-relevant lanes and can connect them through occlusions. Keep each source's geometry when converting to the common lane class. Review a raw image and mask from each source together, including an occlusion, a negative and a BDD100K crosswalk or stop line. Report results by source so the difference in what each dataset counts as a lane remains visible.

## Run the pilot converters (S1-05)

Run from the repo root. Set `raw_data_root` in `configs/local.yaml` using `configs/local.example.yaml`, or pass `--raw-root`. The paths below match the internal ZIP layouts when the archives are extracted directly into that raw data root.

```powershell
python -m src.convert_bdd --images bdd100k/bdd100k/images/100k/train --labels bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json --longitudinal-direction parallel --output data/annotations/bdd_train.jsonl
python -m src.convert_culane --dataset CULane --driver driver_161_90frame --driver driver_37_30frame --output data/annotations/culane_pilot.jsonl
```

- For BDD100K, repeat `--labels` when converting multiple upstream splits in one image tree. Add `--metadata <path>` if frame attributes are in a separate JSON file. The draft weather mapping groups `partly cloudy` with `clear` and preserves the original text in `raw_category` for review.
- For CULane, repeat `--driver` to select additional drivers, or omit it to include every extracted `driver_*` folder. Keep the `annotations_new/` and scenario list folders from the ZIP. Keep track of the official test driver and clip IDs for the later project split.
- Each command writes [C1 records](INTERFACES.md#c1-standard-annotation-file--annotationsjsonl-seyla--phayuk-build_dataset) and prints labeled, empty and missing counts. The converters keep coordinates in the source image frame. Validate real overlays and counts before using the outputs for the merged dataset.

## Local pilot results

| Source | Frames | With lanes | Labeled empty | Missing labels | Sequences |
|---|---:|---:|---:|---:|---:|
| BDD100K | 24 | 18 | 6 | 0 | 24 |
| CULane | 24 | 21 | 3 | 0 | 6 |

The BDD100K sample contains 12 frames each from the official train and validation sets. The CULane sample contains four training clips from `driver_161_90frame` and two validation clips from `driver_23_30frame`, with four frames per clip and the corrected annotations. The official test clips were held out. The sample deliberately includes empty labels and varying BDD100K conditions. Its counts describe the pilot selection.

The local outputs are `data/pilot/annotations/bdd100k.jsonl`, `data/pilot/annotations/culane.jsonl`, `data/pilot/summary.json` and `data/pilot/overlays.jpg`. The `orig_path` values are relative to `data/pilot/raw`. These files are under the gitignored `data/` folder. The overlay review covers six representative frames, including labeled empty examples from each source. One BDD100K intersection shows retained markings on the intersecting road. Review that case with Phayuk when confirming the annotation policy for the larger dataset.

## S1-05 candidate conversion

| Source | Converted records | With lanes | Labeled empty | Missing labels | Images staged locally |
|---|---:|---:|---:|---:|---:|
| BDD100K | 9,000 | 7,052 | 1,948 | 0 | 6,437 |
| CULane | 5,939 | 5,277 | 662 | 0 | 496 |
| Total | 14,939 | 12,329 | 2,610 | 0 | 6,933 |

The BDD100K candidate uses 7,400 upstream training frames and 1,600 upstream validation frames. The CULane candidate uses 4,600 training, 540 validation, and 799 held-out test frames. CULane clips stay in their upstream splits, and the selected CULane test clips contain no night examples. The final merged project splits are part of S2-02.

The local JSONL files, `selection.csv`, and `summary.json` are in `data/s1-05/`. The `orig_path` fields are relative to `data/s1-05/raw`. At conversion time, 8,006 candidate images still needed extraction. Records for those images use the published source dimensions, checked against a sample of staged JPEGs from each archive. The selection CSV records local image availability with `image_staged`.

**Reproducibility gap.** These candidate counts are not reproducible from the repo yet. The committed converters only emit records for images on disk, so the 8,006 unstaged records came from a selection step that is not committed. TODO(Seyla): commit the script that builds `selection.csv` and the candidate JSONL, or regenerate the candidate set with the committed converters once all selected images are extracted, and update the counts above.
