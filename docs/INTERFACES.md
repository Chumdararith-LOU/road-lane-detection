# Interface contracts (v2)
Changing anything here needs a comment on the affected card, Rith's approval and an entry in docs/DECISIONS.md.

## C1. Standard annotation file — annotations.jsonl (Seyla → Phayuk, build_dataset)
One JSON object per line. Coordinates are in ORIGINAL image pixels.
{"image_id": "bdd_0a0a0b1a-7c39d841", "source": "bdd100k" | "culane",
 "orig_path": "<path relative to the raw data root>", "sequence_id": "<video or clip id>",
 "width": 1280, "height": 720,
 "lanes": [[[x, y], [x, y], ...], ...],          # one polyline per lane marking, may be []
 "label_status": "labeled" | "missing",
 "time": "day" | "night" | "dawn_dusk" | "unknown",
 "weather": "clear" | "rain" | "snow" | "fog" | "overcast" | "unknown",
 "raw_category": "<original source attribute/category text>"}
"unknown" is used ONLY when the source gives no information.

## C2. Processed dataset layout (Ultralytics semantic PNG-mask format; verify in S1-02)
data/processed/
  data.yaml
  images/{train,val,test}/<image_id>.jpg     640x360 BGR/RGB JPEG, letterboxed
  masks/{train,val,test}/<image_id>.png      640x360 single-channel uint8 PNG, same stem
  train_oversampled.txt                      optional training list (repeats allowed); never used for val/test
Mask values: 0 = background, 1 = lane marking, 255 = ignore (letterbox padding only).
data.yaml:
  # no `path:` key: Ultralytics then resolves the splits next to this data.yaml, from any working folder (D13)
  train: images/train          # or train_oversampled.txt
  val: images/val
  test: images/test
  masks_dir: masks
  names: {0: background, 1: lane}

## C3. manifest.csv (data/processed/manifest.csv)
image_id,split,source,sequence_id,time,weather,has_lanes,label_status,raw_category,orig_w,orig_h,scale,pad_x,pad_y
- split: train | val | test | excluded (excluded = label_status missing or failed quality check, with reason in raw_category)
- has_lanes: 1 or 0 (valid empty-mask images are KEPT)
- scale, pad_x, pad_y: letterbox parameters, so masks can be mapped back to the original image

## C4. Image processing (Phayuk)
render_mask(lanes, src_wh, dst_wh=(640, 360), thickness=5) -> np.ndarray  # uint8 HxW, values {0,1,255}
letterbox(img, dst_wh=(640, 360), pad_value=114) -> (img_out, scale, pad_x, pad_y)
enhance(img_bgr, method="none"|"clahe"|"gamma"|"denoise"|"combined", **params) -> np.ndarray  # same shape/dtype
histogram(img_bgr) -> dict[str, np.ndarray]   # channel name -> 256-bin counts

## C5. Model (Rith)
Predictor(weights_path: str, device: str = "cpu", imgsz: int = 640)
Predictor.predict(img_bgr) -> np.ndarray   # uint8 HxW class map {0,1}, same size as the input image
Predictor.predict_proba(img_bgr) -> np.ndarray | None   # float32 HxW lane probability ONLY if the model exposes it
Main model (D14): U-Net + ResNet-18. predict_proba returns the lane probability (same size as the input) and
predict(img) == (predict_proba(img) >= 0.5). The app and pipeline use the U-Net Predictor.
Comparison model: YOLO26n-Sem, loaded by the same Predictor class from its .pt weights.
For YOLO26n-Sem only: native Ultralytics 8.4.250 returns a class map only: `result.semantic_mask.data` is the per-pixel argmax,
already resized to the input image. It gives no probabilities, so `predict_proba` returns None unless S1-02 documents
a supported way to read the raw logits (D12). Callers must handle None.
MockPredictor (src/mock.py) has the same methods and is used until a real model exists.

## C6. Pipeline (Seyla)
run(img_bgr, method, params, predictor, threshold=0.5) -> dict with keys:
  "enhanced": np.ndarray, "mask": np.ndarray uint8 {0,1}, "overlay": np.ndarray BGR,
  "prob": np.ndarray | None, "timings_ms": {"enhance": float, "inference": float, "post": float, "total": float}
`threshold` is applied only when predictor.predict_proba() returns an array. When it returns None, "mask" comes from
predict(), "prob" is None, and the app hides or disables the confidence-threshold control (D12).

## C7. Metrics (Phak)
confusion(pred, gt, ignore=255) -> (tp, fp, fn)      # lane class = 1; pixels where gt == 255 are excluded
Metrics for a group are computed from SUMMED tp/fp/fn (micro average):
  lane_iou = tp/(tp+fp+fn); dice = f1 = 2tp/(2tp+fp+fn); precision = tp/(tp+fp); recall = tp/(tp+fn)
Ultralytics mIoU (background + lane) may be reported for reference, but lane_iou is the primary metric.

## C8. Evaluation output
results/eval/<run_id>_<split>[_<method>].csv
group_type,group,n_images,low_n,lane_iou,dice,precision,recall,latency_ms_mean,latency_ms_p95
- group_type: all | source | time | weather | has_lanes
- Conditions may overlap (one image can be night AND rain).
- low_n = 1 when n_images < 50: such results are indicative only; do not draw strong conclusions.

## C9. Training runs
configs/<run_id>.yaml (run_id, model: unet_resnet18 | yolo26n-sem.pt, training arguments, notes)
results/runs/<run_id>/results.csv  loss curves come from here:
  U-Net runs (src/train.py): epoch,train_loss,val_loss,val_lane_iou,val_dice,lr
  YOLO26n-Sem runs: the Ultralytics run folder and its own results.csv columns
models/<run_id>.pt      local only (gitignored); final weights published as a GitHub Release asset

## C10. Experiment log — results/experiments.csv (maintained by Phak from S2)
run_id,date,owner,config,model,imgsz,epochs,batch,lr0,optimizer,enhance,val_lane_iou,val_dice,val_miou,notes

## C11. Predictions
results/preds/<run_id>/<split>/<image_id>.png   uint8 {0,1}, 640x360 (same frame as the processed mask)

## C12. Rules
- Validation is used for model selection, tuning and development-stage error analysis.
- The test split is used ONCE, in S4-05, after the configuration is frozen (not before 15 Jan).
- Oversampling affects training only. Val/test keep their natural distribution.
- No dataset images, masks or weights in Git. samples/ contains synthetic images only.
