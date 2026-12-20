# Dataset audit (owner: Seyla, card S1-04)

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
- Download source / requirements: TODO(Seyla)
- Files downloaded and size: TODO(Seyla)
- Annotation format: TODO(Seyla)
- Licence: TODO(Seyla)
- Lane definition: TODO(Seyla)
- Condition labels: TODO(Seyla)
- Class imbalance notes: TODO(Seyla)
- Conversion complexity: TODO(Seyla)
- Subset chosen: TODO(Seyla)

## CULane
- Download source / requirements: TODO(Seyla)
- Files downloaded and size: TODO(Seyla)
- Annotation format: TODO(Seyla)
- Licence: TODO(Seyla)
- Lane definition: TODO(Seyla)
- Condition labels: TODO(Seyla)
- Class imbalance notes: TODO(Seyla)
- Conversion complexity: TODO(Seyla)
- Subset chosen: TODO(Seyla)

## Cityscapes (qualitative demo only — no lane labels)
- Download source / requirements: TODO(Seyla)
- Files downloaded and size: TODO(Seyla)
- Annotation format: TODO(Seyla)
- Licence: TODO(Seyla)
- Lane definition: TODO(Seyla)
- Condition labels: TODO(Seyla)
- Class imbalance notes: TODO(Seyla)
- Conversion complexity: TODO(Seyla)
- Subset chosen: TODO(Seyla)

## Annotation differences between sources
TODO(Seyla, with Phayuk)
