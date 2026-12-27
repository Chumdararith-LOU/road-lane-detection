"""Tests for reading both C9 results.csv formats and drawing the loss curves."""
from pathlib import Path

import cv2
import pytest

from src.plot_curves import plot_losses, read_losses

CURVES = Path(__file__).resolve().parents[1] / "samples" / "curves"


def write(path, text):
    path.write_text(text)
    return path


def test_unet_columns(tmp_path):
    path = write(tmp_path / "results.csv", "epoch,train_loss,val_loss,val_lane_iou,val_dice,lr\n"
                                           "1,1.5,1.6,0.1,0.2,0.0003\n2,1.25,1.4,0.2,0.3,0.0002\n")
    assert read_losses(path) == {"epoch": [1, 2], "train": [1.5, 1.25], "val": [1.6, 1.4]}


def test_yolo_losses_are_summed_without_aux(tmp_path):
    path = write(tmp_path / "results.csv",
                 "epoch,time,train/ce_loss,train/dice_loss,train/aux_loss,metrics/mIoU,metrics/pixel_acc,"
                 "val/ce_loss,val/dice_loss,val/aux_loss,lr/pg0\n1,9.5,0.5,0.25,0.125,0.5,0.9,0.75,0.5,0,0.01\n")
    assert read_losses(path) == {"epoch": [1], "train": [0.75], "val": [1.25]}


def test_padded_headers_are_accepted(tmp_path):
    path = write(tmp_path / "results.csv", "  epoch,  train_loss,  val_loss\n  1,  1.5,  1.6\n")
    assert read_losses(path) == {"epoch": [1], "train": [1.5], "val": [1.6]}


@pytest.mark.parametrize("text, message", [
    ("epoch,train_loss,val_loss\n", "No epochs"),
    ("epoch,train/box_loss,val/box_loss\n1,1,1\n", "No known loss columns"),
])
def test_unusable_files_are_rejected(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_losses(write(tmp_path / "results.csv", text))


@pytest.mark.parametrize("name", ["unet_results.csv", "yolo_results.csv"])
def test_plots_the_sample_files(tmp_path, name):
    output = tmp_path / "plots" / "curves.png"
    plot_losses(read_losses(CURVES / name), output, "Synthetic sample")
    assert cv2.imread(str(output)) is not None


def test_plots_one_epoch_and_nan_validation_loss(tmp_path):
    plot_losses({"epoch": [1], "train": [1.0], "val": [float("nan")]}, tmp_path / "one.png", "One epoch")
    assert (tmp_path / "one.png").is_file()
