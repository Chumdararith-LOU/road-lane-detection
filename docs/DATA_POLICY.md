# Data policy

**DRAFT — defaults to be confirmed by Phayuk (S1-06) and approved by Rith.**

| Topic | Default rule |
|---|---|
| Resizing | Letterbox every image into a 640×360 canvas while keeping its aspect ratio. Image padding is gray (114). Mask padding is 255 (ignore). Polylines are scaled with the same scale and offsets **before** drawing. If a mask ever has to be resized, use nearest-neighbour interpolation only. Image and mask transforms always stay synchronised |
| Mask thickness | 5 px at 640×360, no anti-aliasing |
| Lane categories | One class, "lane marking" (value 1). BDD100K: keep markings that run along the road. Exclude crosswalks and road curbs (to confirm after inspecting the real label fields) |
| Occluded markings | Kept as each source annotates them. CULane draws lanes through occlusions and may infer them. BDD100K marks visible markings. Document this difference and report metrics per source |
| Images with no visible lanes | Kept (`has_lanes = 0`). Never removed automatically |
| Missing annotations | `label_status = missing` → `split = excluded`. Counted in the cleaning report |
| Time of day | day, night, dawn_dusk, unknown |
| Weather | clear, rain, snow, fog, overcast, unknown. How source values like "partly cloudy" map is decided in S1-06 and logged |
| Unknown | Only when the source gives no information |
| Splits | Grouped by `sequence_id` (video or clip), so no sequence appears in two splits. Target subset is about 12k train / 1.5k val / 1.5k test |
| Oversampling | Night, dawn/dusk and adverse-weather images may be repeated in `train_oversampled.txt` only |
| Licences | No source allows redistribution. Keep data out of Git and share processed subsets privately inside the team only |

## Storage and distribution (approved by Rith, D11)
- **Google Drive** is the shared raw storage for BDD100K and CULane (already acquired). **GitHub** holds code and docs only.
- Flow: Google Drive → selected local raw subset → conversion (annotations.jsonl, C1) → validation → mask rendering → processed dataset (C2) → training and evaluation.
- Preserve the original raw datasets. Never modify, move or delete files in the shared Drive folders. Work on local copies.
- Never commit datasets, masks, weights, private Google Drive links or credentials.
- Nobody has to download the full datasets. Each member copies only the subset their card needs (see DATASETS.md).
- Paths come from `configs/local.yaml` (gitignored; template `configs/local.example.yaml`). No machine-specific paths in code or committed files.
- Subsets are reproducible: the selection is recorded as file lists/manifests (C3) with the source, original path and annotation provenance of every image, not re-picked by hand.
- Train, validation and test never share a recording sequence (`sequence_id`).
