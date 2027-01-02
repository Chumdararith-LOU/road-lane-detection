# Lab notes (branch `lab/rith`)

My experiment branch, for deciding early what the team should and should not do. It does not follow the sprints and is not merged into `main`. Each member still writes and explains their own module on the official branches.

Rules: never tune on the test photos; change one thing at a time; record every run, including failures.

## Results (validation)

| Date | Experiment | Lane IoU: all / BDD100K / CULane | Verdict |
|---|---|---|---|
| 2026-12-28 | U-Net baseline, 5,000-photo selection, 40 epochs (`unet-5k`) | 0.290 / 0.504 / 0.192 | Pipeline works. Overfits; CULane is weak |
| 2027-01-01 | Canny + Hough baseline | 0.071 / 0.107 / 0.048 | Keep as baseline only |
| 2027-01-01 | `unet-5k` + CLAHE at prediction | 0.280 / 0.493 / 0.186 | No-go |
| 2027-01-01 | `unet-5k` + gamma at prediction | 0.287 / 0.503 / 0.188 | No-go |
| 2027-01-01 | `unet-5k` + denoise at prediction | 0.283 / 0.489 / 0.190 | No-go |
| 2027-01-01 | `unet-5k` + all three at prediction | 0.281 / 0.486 / 0.189 | No-go |

All rows use the same 610 validation photos (250 BDD100K, 360 CULane).

- **Night (BDD100K, 98 photos):** U-Net 0.520, day (130) 0.492. Canny + Hough 0.126 at night.
- **CULane** has no time or weather labels, so condition scores only describe BDD100K.
- **Photos with no labelled lane (61):** the U-Net marks lanes on at least some of them.
- **Limits of the enhancement no-go:** default settings only, and the model never trained on processed photos. Rain, fog and snow groups have under 50 photos.

## Driver test (different check set, do not compare with the table above)

2027-01-01. Check clip `05170856_0724` (180 CULane photos) plus the 250 BDD100K photos. The other driver_23 clip (`05170838_0718`, 180 photos) moved into training (`tools/driver_test_split.py`).

| Model | Lane IoU: all / BDD100K / CULane clip |
|---|---|
| `unet-5k` | 0.375 / 0.504 / 0.252 |
| `driver-test` (180 more driver_23 photos in training) | 0.381 / 0.497 / 0.298 |

**Verdict: small gain, below the bar.** CULane rose 0.046; the bar was 0.05. One run, and both clips are from the same driver, so this does not show that a new driver helps. CULane stays well below BDD100K.

## More drivers in training (same 610 check photos as the first table)

2027-01-02. Added 2,000 CULane driver_182 photos from 100 clips to training, 231 of them with no labelled lane (`tools/fetch_driver.py`). Training: 6,390 photos.

| Model | Lane IoU: all / BDD100K / CULane |
|---|---|
| `unet-5k` | 0.290 / 0.504 / 0.192 |
| `driver182` | 0.352 / 0.496 / 0.292 |

**Verdict: go.** CULane rose 0.100, twice the 0.05 bar; BDD100K about the same. Best model so far. One run, and driver and photo count changed together, so this does not show which of the two helped. **For the team:** the official photo list should include driver_182 in training.

## Augmentation (same 610 check photos, same 6,390 training photos)

2027-01-02. Random zoom 0.8-1.25, shift 10% and tilt 5 degrees on training photos (`configs/aug-geo.yaml`).

| Model | Lane IoU: all / BDD100K / CULane |
|---|---|
| `driver182` (before) | 0.352 / 0.496 / 0.292 |
| `aug-geo` | 0.383 / 0.482 / 0.343 |

**Verdict: go.** All rose 0.031 (bar 0.02) and CULane 0.051. BDD100K fell 0.014 (night 0.506 to 0.488), worth watching. Best round was 14 of 40 and later rounds were slightly lower, so a longer run is not needed. One run; default ranges only. **For the team:** turn this on in the official training.

## To try
- Next: YOLO26n-Sem on the same data, to compare with the U-Net
- The 15,000 list adds no CULane training driver (driver_161 only)
- Training on enhanced photos
- Mask line thickness, input size, augmentation, loss, bigger encoder, YOLO26n-Sem

## Not built yet on this branch
Latency benchmark on its own, data quality report, hyperparameter configs, offline package.
