"""Core detection logic: detect vehicles in a highway image, classify them
as car / bus / truck and count each category."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class ids that the pretrained YOLO model knows about
COCO_TO_CATEGORY = {2: "car", 5: "bus", 7: "truck"}

# Friendly names shown on the image / in reports
DISPLAY_NAME = {
    "car": "Car (light)",
    "bus": "Bus",
    "truck": "Truck (heavy)",
}

# BGR colours for drawing
COLORS = {
    "car": (60, 180, 75),     # green
    "bus": (0, 140, 255),     # orange
    "truck": (50, 50, 230),   # red
}


@dataclass
class Detection:
    category: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = DISPLAY_NAME[self.category]
        return d


def load_model(weights: str = "yolov8m.pt") -> YOLO:
    """Load a YOLO model. Weights are downloaded automatically on first use."""
    return YOLO(weights)


def detect_vehicles(
    image_bgr: np.ndarray,
    model: YOLO,
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 1280,
) -> List[Detection]:
    """Run the model and keep only car / bus / truck detections."""
    results = model.predict(
        image_bgr,
        conf=conf,
        iou=iou,
        imgsz=imgsz,        # large size helps with small, distant vehicles
        classes=list(COCO_TO_CATEGORY.keys()),
        agnostic_nms=True,  # one box per vehicle even if classes are confused
        verbose=False,
    )[0]

    detections: List[Detection] = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in COCO_TO_CATEGORY:
            continue
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        detections.append(
            Detection(
                category=COCO_TO_CATEGORY[cls_id],
                confidence=round(float(box.conf[0]), 3),
                x1=x1, y1=y1, x2=x2, y2=y2,
            )
        )
    return detections


def count_by_category(detections: List[Detection]) -> dict:
    counts = Counter(d.category for d in detections)
    return {
        "car": counts.get("car", 0),
        "bus": counts.get("bus", 0),
        "truck": counts.get("truck", 0),
        "total": len(detections),
    }


def draw_detections(
    image_bgr: np.ndarray, detections: List[Detection], counts: dict
) -> np.ndarray:
    """Return a copy of the image with boxes, labels and a count summary."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.5, min(w, h) / 1200)       # scale text with image size
    thick = max(1, int(round(2 * scale)))

    for d in detections:
        color = COLORS[d.category]
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), color, thick)
        text = f"{d.category} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1
        )
        ty = max(d.y1, th + base + 2)
        cv2.rectangle(out, (d.x1, ty - th - base - 2), (d.x1 + tw + 4, ty), color, -1)
        cv2.putText(
            out, text, (d.x1 + 2, ty - base),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (255, 255, 255), 1, cv2.LINE_AA,
        )

    # Summary panel (top-left)
    lines = [
        f"Total vehicles: {counts['total']}",
        f"Cars (light): {counts['car']}",
        f"Buses: {counts['bus']}",
        f"Trucks (heavy): {counts['truck']}",
    ]
    fs = 0.7 * scale
    line_h = int(28 * scale)
    pad = int(10 * scale)
    box_w = int(max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)[0][0]
                    for l in lines) + 2 * pad)
    box_h = line_h * len(lines) + pad
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.6, out, 0.4, 0)
    for i, l in enumerate(lines):
        cv2.putText(
            out, l, (pad, pad + line_h * (i + 1) - int(8 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA,
        )
    return out


def analyse_image(
    image_bgr: np.ndarray,
    model: YOLO,
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 1280,
) -> Tuple[np.ndarray, List[Detection], dict]:
    """Full pipeline: detect -> count -> annotate."""
    detections = detect_vehicles(image_bgr, model, conf, iou, imgsz)
    counts = count_by_category(detections)
    annotated = draw_detections(image_bgr, detections, counts)
    return annotated, detections, counts
