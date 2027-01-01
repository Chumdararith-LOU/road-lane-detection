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

## To try
- Next: more CULane drivers, about 15,000 photos (guess: one training driver is why CULane is weak)
- Training on enhanced photos
- Mask line thickness, input size, augmentation, loss, bigger encoder, YOLO26n-Sem

## Not built yet on this branch
Latency benchmark on its own, data quality report, hyperparameter configs, offline package.
