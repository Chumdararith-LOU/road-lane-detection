# Lab notes (branch `lab/rith`)

Rith's experiment branch, for deciding early what the team should and should not do. It does not follow the sprints and is not merged into `main`. Each member still writes and explains their own module on the official branches.

Rules: never tune on the test photos; change one thing at a time; record every run, including failures.

## Results (validation)

| Date | Experiment | Lane IoU: all / BDD100K / CULane | Verdict |
|---|---|---|---|
| 2026-12-28 | U-Net baseline, 5,000-photo selection, 40 epochs (`unet-5k`) | 0.290 / 0.504 / 0.192 | Pipeline works. Overfits; CULane is weak |

## To try
- Enhancement on the same model: CLAHE, gamma, denoise, combined
- Canny + Hough baseline
- More CULane drivers, about 15,000 photos
- Mask line thickness, input size, augmentation, loss, bigger encoder, YOLO26n-Sem

## Not built yet on this branch
Latency benchmark on its own, data quality report, hyperparameter configs, offline package.
