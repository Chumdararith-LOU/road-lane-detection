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
