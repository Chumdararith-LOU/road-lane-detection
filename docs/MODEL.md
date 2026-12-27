# Model notes

Owner: Rith (S1-02). Fill every section from the code we actually run, not from assumptions.

- **Main baseline model:** U-Net with a ResNet-18 encoder (D14). Plain PyTorch + torchvision (no extra dependency).
- **Comparison model:** Ultralytics YOLO26n-Sem, native `semantic` task. Same data, splits and metrics as the U-Net.

## Verified environments
- Mac (development, CPU/MPS): Python 3.12.13, torch 2.16.0, torchvision 0.29.2, ultralytics 8.4.250 (2026-12-20)
- RTX 3090, WSL2 (training): TODO(Rith)

---

## U-Net + ResNet-18 (main baseline)

### Architecture and feature extraction
TODO(Rith): encoder stages taken from torchvision `resnet18` (which layers, channels, downsampling), decoder blocks (upsampling method, skip connections, convolutions), final 1×1 convolution.

### Activation and output
TODO(Rith): internal activations, number of output channels, output activation (e.g. sigmoid), how `predict` turns probabilities into the {0,1} mask (threshold 0.5 by default).

### Loss function
TODO(Rith): loss actually used (e.g. BCE, Dice or a combination) and how pixels with value 255 are excluded.

### Input normalisation and augmentation
TODO(Rith): ImageNet mean/std (required by the pretrained encoder), BGR→RGB, input size 640×360, augmentations applied identically to image and mask.

### Optimiser and training defaults
TODO(Rith)

### Weights and offline use
- ImageNet encoder weights are downloaded by torchvision only when a training run starts from scratch.
- Saved checkpoints (`models/<run_id>.pt`) hold the full model, so `Predictor` must build the network **without** downloading weights. This keeps the app working offline (S4-07).

### Prediction format and mapping to INTERFACES C5
TODO(Rith): `predict_proba` returns the float32 lane probability resized to the input image; `predict` = probability ≥ threshold.

---

## YOLO26n-Sem (comparison model)

Verified in the installed source (Ultralytics 8.4.250, 2026-12-20):
- Dataset: PNG class-index masks found by swapping `images/` for `masks_dir`; 255 = ignore.
- With 2 classes (`background`, `lane`) the loss is cross-entropy with `ignore_index=255` plus Dice, which also skips 255. With 1 class it would switch to BCE, so keep 2 classes.
- Prediction: `result.semantic_mask.data` is an argmax class map already resized to the original image. There are no probabilities, so `predict_proba` returns None (D12).

TODO(Rith): backbone/neck/head summary, normalisation and defaults, and whether a 640×360 training image is padded to a square (and with which mask value).

---

## Comparison
TODO(Rith with Phak, S3): U-Net vs YOLO26n-Sem on validation: lane IoU, Dice, precision, recall, latency, parameters, training time.
