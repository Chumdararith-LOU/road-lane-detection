# Model notes

Owner: Rith (S1-02). Fill every section from the code we actually run, not from assumptions.

- **Main baseline model:** U-Net with a ResNet-18 encoder (D14). Plain PyTorch + torchvision (no extra dependency).
- **Comparison model:** Ultralytics YOLO26n-Sem, native `semantic` task. Same data, splits and metrics as the U-Net.

## Verified environments
- Mac (development, CPU/MPS): Python 3.12.13, torch 2.16.0, torchvision 0.29.2, ultralytics 8.4.250 (2026-12-20)
- RTX 3090, WSL2 Ubuntu 24.04 (training), conda env `myenv`: Python 3.12.13, torch 2.12.0+cu130, torchvision 0.27.0, ultralytics 8.4.59 (`semantic` task present), driver 610.88 (2026-12-27). The shared env keeps its own versions; the code uses no feature newer than these.

---

## U-Net + ResNet-18 (main baseline)

### Architecture and feature extraction
Code: `src/unet.py` (`UNetResNet18`).
- **Encoder** (torchvision `resnet18`): stem `conv1+bn1+relu` (1/2 size, 64 channels), `maxpool+layer1` (1/4, 64), `layer2` (1/8, 128), `layer3` (1/16, 256), `layer4` (1/32, 512).
- **Decoder**: four blocks. Each bilinearly resizes to the matching encoder stage's exact size, concatenates that stage (skip connection), then applies two 3×3 conv + batch norm + ReLU (256, 128, 64, 64 channels). Exact-size resizing is needed because 360 px does not halve evenly five times (360→180→90→45→23→12).
- **Head**: resize to the input size, one more conv block (32 channels), then a 1×1 convolution to 1 channel.

### Activation and output
ReLU inside the network. One output channel: a lane logit per pixel. Sigmoid turns it into the lane probability; `predict` = probability ≥ threshold (0.5, stored in the checkpoint).

### Loss function
`bce_dice_loss` in `src/train.py`: binary cross-entropy on the lane class plus soft Dice (smoothing 1), both computed only where the mask ≠ 255. Dice keeps the rare lane pixels (a few percent of each image) from being swamped by background.

### Input normalisation and augmentation
`preprocess` in `src/unet.py`: OpenCV BGR → RGB, scale to [0,1], normalise with ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225). Training input is the C2 640×360 letterboxed image. Training augmentation: random horizontal flip (image and mask together) and brightness/contrast jitter (image only: ×0.8–1.2, ±20).

### Optimiser and training defaults
`configs/baseline.yaml`: AdamW, lr 3e-4 with cosine decay over the run, weight decay 1e-4, batch 16, 40 epochs, seed 0. bf16 autocast on CUDA. After every epoch the validation loss, lane IoU and Dice (C7 micro average from summed tp/fp/fn) go to `results/runs/<run_id>/results.csv`; the epoch with the best val lane IoU is saved to `models/<run_id>.pt`.

### Weights and offline use
- ImageNet encoder weights are downloaded by torchvision only when a training run starts from scratch.
- Saved checkpoints (`models/<run_id>.pt`) are a plain dict: `arch`, `state_dict`, `imgsz`, `threshold`, `epoch`, `config`. `Predictor` builds the network with `weights=None` and loads every weight from the file, so it never downloads anything and the app works offline (S4-07).

### Checks
- 2026-12-27, RTX 3090, `samples/` (4 train, 1 val synthetic images), ImageNet encoder, batch 4, 30 epochs (1 step per epoch): train loss 1.56 → 1.27, val lane IoU 0 → 0.90 (best, epoch 22). `Predictor` returns a 360×640 uint8 {0,1} mask and a float32 probability. This only shows that the pipeline learns; synthetic results say nothing about real roads.

- 2026-12-27, RTX 3090, first real photos (`unet-5k`): 4,390 train and 610 validation photos, half BDD100K and half CULane, from the S1-05 5,000-frame cleaning selection (upstream train/val splits, no test photos). `configs/baseline.yaml` unchanged, ImageNet encoder, about 45 s per epoch.
  - Best val lane IoU **0.290** at epoch 21 (0.283 at epoch 40). Lowest val loss 0.683 at epoch 13.
  - Train loss kept falling (1.10 → 0.14) while val loss stayed near 0.70: the model overfits.
  - Causes are not yet tested. To check in S3: thin lane masks, training set size, light augmentation, different lane marking rules in BDD100K and CULane.
  - This is a pipeline check, not the baseline result (S2-01). The photos were prepared with one-off scripts that are not in the repo, so the run cannot be reproduced from the repo alone.

### Prediction format and mapping to INTERFACES C5
`src/infer.py`: letterbox the input to 640×360 (`src.masks.letterbox`), preprocess, run the model, sigmoid, crop the padding away, resize back to the input size. `predict_proba` returns that float32 HxW map; `predict` = probability ≥ threshold as uint8 {0,1}.

---

## YOLO26n-Sem (comparison model)

Verified in the installed source (Ultralytics 8.4.250, 2026-12-20):
- Dataset: PNG class-index masks found by swapping `images/` for `masks_dir`; 255 = ignore.
- With 2 classes (`background`, `lane`) the loss is cross-entropy with `ignore_index=255` plus Dice, which also skips 255. With 1 class it would switch to BCE, so keep 2 classes.
- Prediction: `result.semantic_mask.data` is an argmax class map already resized to the original image. There are no probabilities, so `predict_proba` returns None (D12).

Checked on the RTX 3090 (2026-12-27): `configs/yolo26n-sem.yaml` trains on `samples/` through `src.train`, and `Predictor` loads the result (`predict` gives a 0/1 mask at the input size, `predict_proba` gives None). YOLO26n-sem (fused): 73 layers, 1,625,612 parameters, 4.3 GFLOPs.

### Architecture
From `yolo26-sem.yaml`, scale `n`:
- **Backbone:** strided 3×3 convolutions down to 1/32 size with `C3k2` blocks between them, then `SPPF` (pooling at several sizes) and `C2PSA` (attention).
- **Neck:** upsample and concatenate with the 1/16 backbone features, then with the 1/8 features (`C3k2` after each).
- **Head** (`SemanticSegment`): a 3×3 convolution and a 1×1 convolution giving one score per class at 1/8 size. A second head on the 1/16 features is used only in training.

### Input, normalisation and defaults
Checked by running one epoch on `samples/` (Mac, Ultralytics 8.4.250; the RTX 3090 has 8.4.59 and was not probed):
- Pixels are scaled to [0,1], without ImageNet mean/std.
- **Training batches are 640×640**, not 640×360, because of mosaic and scaling augmentation. **Validation batches are 384×640**. Mask values stay 0, 1 and 255 (ignore).
- `optimizer: auto` **ignores `lr0`** and picks the optimiser and learning rate from the run length. The `samples/` run used AdamW, lr 0.0017. Read the training log for the real values.
- Default augmentation is much stronger than the U-Net's: mosaic (off for the last 10 epochs), scale ±50%, translate, horizontal flip and HSV colour jitter. State this difference in the comparison.

---

## Comparison
TODO(Rith with Phak, S3): U-Net vs YOLO26n-Sem on validation: lane IoU, Dice, precision, recall, latency, parameters, training time.
