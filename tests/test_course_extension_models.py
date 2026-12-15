"""Unit tests for Faster R-CNN and ViT-Small/16 course-extension components."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.detector.faster_rcnn import (
    FasterRCNNWrapper,
    YOLODetectionDataset,
    build_faster_rcnn_resnet50_fpn,
    is_faster_rcnn_checkpoint,
    load_faster_rcnn_checkpoint,
    yolo_to_xyxy_pixels,
)
from src.detector.inference import predict_frame_detections
from src.verifier.interface import VerifierInterface
from src.verifier.train import build_verifier_model


class TestCourseExtensionModels(unittest.TestCase):
    def test_yolo_to_xyxy_conversion_clamps_and_rejects_degenerate(self):
        box = yolo_to_xyxy_pixels(0.5, 0.5, 0.2, 0.4, 1000, 500)
        self.assertIsNotNone(box)
        x1, y1, x2, y2 = box
        self.assertAlmostEqual(x1, 400.0)
        self.assertAlmostEqual(y1, 150.0)
        self.assertAlmostEqual(x2, 600.0)
        self.assertAlmostEqual(y2, 350.0)
        self.assertIsNone(yolo_to_xyxy_pixels(0.5, 0.5, 0.0, 0.2, 100, 100))

    def test_yolo_detection_dataset_reads_positives_and_empty_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            lbl_dir = root / "labels"
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)

            Image.new("RGB", (200, 100), color=(120, 120, 120)).save(img_dir / "img_pos.jpg")
            (lbl_dir / "img_pos.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

            Image.new("RGB", (200, 100), color=(90, 90, 90)).save(img_dir / "img_neg.jpg")
            (lbl_dir / "img_neg.txt").write_text("", encoding="utf-8")

            ds = YOLODetectionDataset(img_dir, lbl_dir, is_training=False)
            self.assertEqual(len(ds), 2)

            _im_neg, tgt_neg = ds[0]
            self.assertEqual(tgt_neg["stem"], "img_neg")
            self.assertEqual(tuple(tgt_neg["boxes"].shape), (0, 4))
            self.assertEqual(tuple(tgt_neg["labels"].shape), (0,))

            im_pos, tgt_pos = ds[1]
            self.assertEqual(tuple(im_pos.shape), (3, 100, 200))
            self.assertEqual(tgt_pos["stem"], "img_pos")
            self.assertEqual(tuple(tgt_pos["boxes"].shape), (1, 4))
            self.assertEqual(tgt_pos["labels"].tolist(), [1])

    def test_faster_rcnn_checkpoint_roundtrip_and_predict_frame_detections(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "frcnn_test.pt"
            model = build_faster_rcnn_resnet50_fpn(pretrained=False, num_classes=2, min_size=128, max_size=128)
            torch.save(
                {
                    "architecture": "fasterrcnn_resnet50_fpn",
                    "model_state_dict": model.state_dict(),
                    "num_classes": 2,
                    "input_imgsz": 128,
                },
                str(ckpt_path),
            )
            self.assertTrue(is_faster_rcnn_checkpoint(ckpt_path))
            wrapper = load_faster_rcnn_checkpoint(ckpt_path, device="cpu", conf_floor=0.05, imgsz=128)
            self.assertIsInstance(wrapper, FasterRCNNWrapper)

            frame_bgr = np.zeros((160, 200, 3), dtype=np.uint8)
            preds = predict_frame_detections(wrapper, frame_bgr, conf=0.05, imgsz=128, device="cpu")
            self.assertIsInstance(preds, list)

    def test_vit_small_dino_verifier_save_and_interface_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "vit_test.pt"
            model = build_verifier_model("vit_small_patch16_224_dino", pretrained=False, num_classes=2, device="cpu")
            torch.save(
                {
                    "architecture": "vit_small_patch16_224_dino",
                    "timm_model_name": "vit_small_patch16_224.dino",
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": {"non_pothole": 0, "pothole": 1},
                    "classes": ["non_pothole", "pothole"],
                },
                str(ckpt_path),
            )
            verifier = VerifierInterface(ckpt_path, threshold=0.5, device="cpu")
            self.assertTrue(verifier.is_configured())
            self.assertEqual(verifier.architecture, "vit_small_patch16_224_dino")
            res = verifier.score_crop(np.full((64, 64, 3), 128, dtype=np.uint8))
            self.assertGreaterEqual(res.pothole_score, 0.0)
            self.assertLessEqual(res.pothole_score, 1.0)


if __name__ == "__main__":
    unittest.main()
