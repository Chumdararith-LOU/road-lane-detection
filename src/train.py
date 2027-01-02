"""Train the U-Net + ResNet-18 baseline, or the YOLO26n-Sem comparison model, from configs/<run_id>.yaml (C9, D14).

Owner: Rith — card S1-02 / S2-01. Contracts: docs/INTERFACES.md.

    python -m src.train --config configs/baseline.yaml
    python -m src.train --config configs/baseline.yaml --data samples/data.yaml --epochs 2 --encoder-weights none
"""
import argparse
import csv
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from src.unet import ARCH, UNetResNet18, preprocess

COLUMNS = ["epoch", "train_loss", "val_loss", "val_lane_iou", "val_dice", "lr"]
IGNORE = 255
THIRD_PARTY_LOGGERS = {"clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wb"}  # Ultralytics callback modules


def torch_device(device: str) -> str:
    """Map the config value (cpu | mps | 0) to a torch device string."""
    return f"cuda:{device}" if str(device).isdigit() else str(device)


def zoom_shift_tilt(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move photo and mask together, as if the camera were mounted differently. New area is ignored (255)."""
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-5, 5), random.uniform(0.8, 1.25))
    matrix[:, 2] += random.uniform(-0.1, 0.1) * w, random.uniform(-0.1, 0.1) * h
    img = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    mask = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=IGNORE)
    return img, mask


def local_device(default: str = "cpu") -> str:
    path = Path("configs/local.yaml")
    local = yaml.safe_load(path.read_text()) if path.is_file() else None
    return str((local or {}).get("device", default))


class LaneDataset(Dataset):
    """C2 layout: images/<split>/<id>.jpg with masks/<split>/<id>.png (0 bg, 1 lane, 255 ignore)."""

    def __init__(self, data_yaml: Path, split: str, augment: bool, geometric: bool = False) -> None:
        root = data_yaml.parent
        spec = yaml.safe_load(data_yaml.read_text())
        entry = root / spec[split]
        if entry.suffix == ".txt":  # e.g. train_oversampled.txt; repeats allowed
            self.images = [root / line.strip() for line in entry.read_text().splitlines() if line.strip()]
        else:
            self.images = sorted(p for p in entry.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not self.images:
            raise ValueError(f"No images for split {split!r} in {entry}")
        masks = root / spec.get("masks_dir", "masks")
        self.masks = [masks / p.relative_to(root / "images").with_suffix(".png") for p in self.images]
        self.augment, self.geometric = augment, geometric

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = cv2.imread(str(self.images[i]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.masks[i]), cv2.IMREAD_UNCHANGED)
        if img is None or mask is None or img.shape[:2] != mask.shape:
            raise ValueError(f"Missing or mismatched image/mask: {self.images[i]}")
        if self.augment:
            if self.geometric:
                img, mask = zoom_shift_tilt(img, mask)
            if random.random() < 0.5:  # a mirrored road is still a valid road
                img, mask = img[:, ::-1], mask[:, ::-1]
            # Brightness/contrast jitter on the image only.
            img = np.clip(img * random.uniform(0.8, 1.2) + random.uniform(-20, 20), 0, 255).astype(np.uint8)
        return preprocess(img), torch.from_numpy(np.ascontiguousarray(mask)).long()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy + soft Dice on the lane class, skipping pixels marked 255."""
    logits = logits[:, 0].float()
    valid = target != IGNORE
    lane = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits[valid], lane[valid])
    prob = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (prob * lane).sum() + 1) / (prob.sum() + lane.sum() + 1)
    return bce + dice


def counts(logits: torch.Tensor, target: torch.Tensor, threshold: float) -> torch.Tensor:
    """Summed (tp, fp, fn) for the lane class, ignoring 255 (C7 micro average)."""
    valid = target != IGNORE
    pred = (torch.sigmoid(logits[:, 0].float()) >= threshold) & valid
    gt = (target == 1) & valid
    return torch.stack([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()])


def train_unet(cfg: dict, output_root: Path) -> Path:
    """Train, log results.csv per epoch (C9) and keep the best val lane IoU as models/<run_id>.pt."""
    if cfg.get("optimizer", "adamw") != "adamw" or cfg.get("loss", "bce+dice") != "bce+dice":
        raise ValueError("Only optimizer=adamw and loss=bce+dice are implemented")
    seed = int(cfg.get("seed", 0))
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    device = torch.device(torch_device(cfg["device"]))
    cuda = device.type == "cuda"
    data = Path(cfg["data"])
    workers = int(cfg.get("workers", 4))
    loaders = {
        split: DataLoader(
            LaneDataset(data, split, augment=split == "train", geometric=bool(cfg.get("augment_geometric"))),
            batch_size=int(cfg["batch"]),
            shuffle=split == "train", num_workers=workers, pin_memory=cuda, persistent_workers=workers > 0,
        )
        for split in ("train", "val")
    }
    model = UNetResNet18(pretrained=cfg.get("encoder_weights") == "imagenet").to(device)
    epochs = int(cfg["epochs"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr0"]), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    threshold = float(cfg.get("threshold", 0.5))

    run_dir = output_root / "results" / "runs" / cfg["run_id"]
    weights = output_root / "models" / f"{cfg['run_id']}.pt"
    run_dir.mkdir(parents=True, exist_ok=True)
    weights.parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    best = -1.0
    with (run_dir / "results.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(COLUMNS)
        for epoch in range(1, epochs + 1):
            start, lr = time.time(), optimizer.param_groups[0]["lr"]
            model.train()
            train_loss = 0.0
            for x, y in loaders["train"]:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                # bf16 autocast on CUDA (Ampere supports it, no grad scaler needed); full precision elsewhere.
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                    loss = bce_dice_loss(model(x), y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(x)
            scheduler.step()

            model.eval()
            val_loss, tally = 0.0, torch.zeros(3, dtype=torch.long, device=device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                for x, y in loaders["val"]:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    logits = model(x)
                    val_loss += bce_dice_loss(logits, y).item() * len(x)
                    tally += counts(logits, y, threshold)
            tp, fp, fn = tally.tolist()
            iou, dice = tp / max(tp + fp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)
            row = [epoch, train_loss / len(loaders["train"].dataset), val_loss / len(loaders["val"].dataset), iou, dice, lr]
            log.writerow([row[0]] + [f"{v:.6g}" for v in row[1:]])
            file.flush()
            if iou > best:
                best = iou
                torch.save({
                    "arch": ARCH, "state_dict": model.state_dict(), "imgsz": list(cfg["imgsz"]),
                    "threshold": threshold, "epoch": epoch, "config": cfg,
                }, weights)
            print(f"epoch {epoch}/{epochs}  train {row[1]:.4f}  val {row[2]:.4f}  "
                  f"lane IoU {iou:.4f}  dice {dice:.4f}  lr {lr:.2e}  {time.time() - start:.0f}s", flush=True)
    print(f"best val lane IoU {best:.4f} -> {weights}")
    return weights


def train_yolo(cfg: dict, output_root: Path) -> Path:
    """Comparison run through Ultralytics' native semantic task; weights copied to models/<run_id>.pt."""
    from ultralytics import YOLO

    def local_logging_only(trainer) -> None:
        # Shared envs may enable MLflow/W&B/etc. (e.g. an MLflow server that is not running); keep runs local.
        for event in list(trainer.callbacks):
            trainer.callbacks[event] = [f for f in trainer.callbacks[event]
                                        if f.__module__.rsplit(".", 1)[-1] not in THIRD_PARTY_LOGGERS]

    keys = ("data", "epochs", "imgsz", "batch", "lr0", "optimizer", "seed")
    model = YOLO(cfg["model"])
    model.add_callback("on_pretrain_routine_start", local_logging_only)
    results = model.train(
        **{k: cfg[k] for k in keys if k in cfg}, device=cfg["device"],
        project=str((output_root / "results" / "runs").resolve()), name=cfg["run_id"], exist_ok=True,
    )
    weights = output_root / "models" / f"{cfg['run_id']}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(results.save_dir) / "weights" / "best.pt", weights)
    print(f"-> {weights}")
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", help="Override the config's data.yaml (e.g. samples/data.yaml)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", help="cpu | mps | 0 (default: configs/local.yaml, else cpu)")
    parser.add_argument("--encoder-weights", choices=("imagenet", "none"), help="none = no download (Mac checks)")
    parser.add_argument("--run-id")
    parser.add_argument("--output-root", type=Path, default=Path("."), help="Where results/runs and models/ go")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    overrides = {"data": args.data, "epochs": args.epochs, "batch": args.batch, "workers": args.workers,
                 "encoder_weights": args.encoder_weights, "run_id": args.run_id}
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["device"] = args.device or local_device()
    todo = [k for k, v in cfg.items() if v == "TODO"]
    if todo:
        parser.error(f"Fill these config values first: {', '.join(todo)}")
    (train_unet if cfg["model"] == ARCH else train_yolo)(cfg, args.output_root)


if __name__ == "__main__":
    main()
