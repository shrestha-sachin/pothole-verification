"""Faster R-CNN (ResNet-50-FPN) detector wrapper and YOLO-format dataset loader.

Provides:
  - Torchvision `fasterrcnn_resnet50_fpn` (COCO-pretrained backbone/FPN, 2-class head:
    0=background, 1=pothole) with longest-edge scaling aligned to YOLO `imgsz`.
  - `YOLODetectionDataset` reading processed YOLO detector folders (`images/<split>`,
    `labels/<split>`) so YOLO11n and Faster R-CNN train and validate on identical images,
    ROIs, and split manifests.
  - `FasterRCNNWrapper` / `load_faster_rcnn_checkpoint` compatible with the shared
    `predict_frame_detections(...)` ROI / tiling / NMS pipeline in `src/detector/inference.py`.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import nms
from torchvision.transforms import ColorJitter
import torchvision.transforms.functional as TF

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def yolo_to_xyxy_pixels(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Convert normalized YOLO `(cx, cy, w, h)` box to clamped pixel `(x1, y1, x2, y2)`."""
    x1 = max(0.0, min(float(img_w), (float(cx) - float(bw) / 2.0) * img_w))
    y1 = max(0.0, min(float(img_h), (float(cy) - float(bh) / 2.0) * img_h))
    x2 = max(0.0, min(float(img_w), (float(cx) + float(bw) / 2.0) * img_w))
    y2 = max(0.0, min(float(img_h), (float(cy) + float(bh) / 2.0) * img_h))
    if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
        return None
    return (x1, y1, x2, y2)


class YOLODetectionDataset(Dataset):
    """Dataset reading YOLO-format images + label `.txt` files for Torchvision detection."""

    def __init__(
        self,
        images_dir: Path | str,
        labels_dir: Path | str,
        is_training: bool = False,
        hflip_prob: float = 0.5,
        color_jitter: bool = True,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.is_training = is_training
        self.hflip_prob = float(hflip_prob)
        self.jitter = ColorJitter(brightness=0.20, contrast=0.20, saturation=0.20, hue=0.01) if (is_training and color_jitter) else None

        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Detector images directory does not exist: {self.images_dir}")

        self.image_paths: list[Path] = sorted(
            p for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not self.image_paths:
            raise ValueError(f"No images found in {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_boxes(self, lbl_path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
        boxes: list[tuple[float, float, float, float]] = []
        if not lbl_path.exists():
            return boxes
        for raw in lbl_path.read_text(encoding="utf-8").splitlines():
            ln = raw.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id != 0:
                continue
            conv = yolo_to_xyxy_pixels(float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), width, height)
            if conv is not None:
                boxes.append(conv)
        return boxes

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        img_path = self.image_paths[idx]
        lbl_path = self.labels_dir / f"{img_path.stem}.txt"

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        width, height = rgb.size
        boxes_list = self._load_boxes(lbl_path, width, height)

        if self.is_training:
            if self.jitter is not None:
                rgb = self.jitter(rgb)
            if random.random() < self.hflip_prob:
                rgb = TF.hflip(rgb)
                boxes_list = [(width - x2, y1, width - x1, y2) for (x1, y1, x2, y2) in boxes_list]

        tensor_img = TF.to_tensor(rgb)
        if boxes_list:
            boxes_t = torch.tensor(boxes_list, dtype=torch.float32)
            labels_t = torch.ones((len(boxes_list),), dtype=torch.int64)
            area_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)

        target: dict[str, Any] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area_t,
            "iscrowd": torch.zeros((len(boxes_list),), dtype=torch.int64),
            "stem": img_path.stem,
            "orig_size": (height, width),
        }
        return tensor_img, target


def detection_collate_fn(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Collate variable-sized images and box target dicts for Torchvision Faster R-CNN."""
    return [item[0] for item in batch], [item[1] for item in batch]


def build_faster_rcnn_resnet50_fpn(
    *,
    pretrained: bool = True,
    num_classes: int = 2,
    min_size: int = 960,
    max_size: int = 960,
    box_score_thresh: float = 0.001,
    box_nms_thresh: float = 0.70,
    box_detections_per_img: int = 300,
    trainable_backbone_layers: int | None = None,
) -> torch.nn.Module:
    """Build Torchvision Faster R-CNN ResNet-50-FPN adapted for single-class pothole detection.

    Class 0 is reserved by Torchvision for background; class 1 is `pothole`.
    """
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    kwargs: dict[str, Any] = {
        "weights": weights,
        "min_size": int(min_size),
        "max_size": int(max_size),
        "box_score_thresh": float(box_score_thresh),
        "box_nms_thresh": float(box_nms_thresh),
        "box_detections_per_img": int(box_detections_per_img),
    }
    if trainable_backbone_layers is not None:
        kwargs["trainable_backbone_layers"] = int(trainable_backbone_layers)
    model = fasterrcnn_resnet50_fpn(**kwargs)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


class FasterRCNNWrapper:
    """Inference adapter exposing `.predict_bgr()` for the unified detector pipeline."""

    architecture = "fasterrcnn_resnet50_fpn"

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str = "cpu",
        imgsz: int = 960,
        pothole_class_idx: int = 1,
    ) -> None:
        self.model = model
        self.device = device
        self.imgsz = int(imgsz)
        self.pothole_class_idx = int(pothole_class_idx)
        self.names = {0: "pothole"}
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_bgr(
        self,
        frame_bgr: np.ndarray,
        *,
        conf: float = 0.25,
        iou: float = 0.70,
        target_class_id: int = 0,
    ) -> list[dict[str, Any]]:
        """Run Faster R-CNN inference on a single BGR numpy array."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0).to(self.device)
        outputs = self.model([tensor])
        if not outputs:
            return []
        out = outputs[0]
        boxes = out["boxes"]
        scores = out["scores"]
        labels = out["labels"]

        keep_mask = (labels == self.pothole_class_idx) & (scores >= float(conf))
        boxes = boxes[keep_mask]
        scores = scores[keep_mask]
        if boxes.numel() == 0:
            return []

        if iou < 1.0 and boxes.shape[0] > 1:
            keep_idx = nms(boxes, scores, float(iou))
            boxes = boxes[keep_idx]
            scores = scores[keep_idx]

        boxes_np = boxes.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy()
        preds: list[dict[str, Any]] = []
        for (x1, y1, x2, y2), sc in zip(boxes_np, scores_np):
            preds.append(
                {
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                    "conf": float(sc),
                    "class_id": int(target_class_id),
                }
            )
        return preds


def is_faster_rcnn_checkpoint(checkpoint_path: Path | str, ckpt_meta: dict[str, Any] | None = None) -> bool:
    """Detect whether a `.pt` checkpoint stores our Faster R-CNN model state dict."""
    if ckpt_meta and ckpt_meta.get("architecture") == "fasterrcnn_resnet50_fpn":
        return True
    p = Path(checkpoint_path)
    if not p.is_file():
        return False
    try:
        state = torch.load(str(p), map_location="cpu", weights_only=False)
        return isinstance(state, dict) and state.get("architecture") == "fasterrcnn_resnet50_fpn"
    except Exception:
        return False


def _normalize_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if str(device).isdigit():
        return f"cuda:{device}"
    return str(device)


def load_faster_rcnn_checkpoint(
    checkpoint_path: Path | str,
    *,
    device: str = "auto",
    conf_floor: float = 0.001,
    nms_iou: float = 0.70,
    imgsz: int | None = None,
) -> FasterRCNNWrapper:
    """Load a trained Faster R-CNN ResNet-50-FPN `.pt` checkpoint into `FasterRCNNWrapper`."""
    p = Path(checkpoint_path)
    state = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model_state_dict" not in state:
        raise ValueError(f"Unsupported Faster R-CNN checkpoint format at {p}")

    resolved_imgsz = int(imgsz or state.get("input_imgsz", 960))
    model = build_faster_rcnn_resnet50_fpn(
        pretrained=False,
        num_classes=int(state.get("num_classes", 2)),
        min_size=resolved_imgsz,
        max_size=resolved_imgsz,
        box_score_thresh=float(conf_floor),
        box_nms_thresh=float(nms_iou),
        box_detections_per_img=int(state.get("box_detections_per_img", 300)),
    )
    model.load_state_dict(state["model_state_dict"])
    resolved_dev = _normalize_device(device)
    return FasterRCNNWrapper(model, device=resolved_dev, imgsz=resolved_imgsz, pothole_class_idx=1)
