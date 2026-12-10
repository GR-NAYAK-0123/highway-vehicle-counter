"""Command line interface.

Examples:
    python main.py highway.jpg
    python main.py images/ --model yolov8x.pt --conf 0.3 --out results
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from vehicle_counter.detector import analyse_image, load_model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}


def read_image(path: Path):
    """Read any image Pillow supports (JPG, PNG, WebP, AVIF...) as a BGR array."""
    try:
        rgb = np.array(Image.open(path).convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"[error] {path}: {e}")
        return None


def collect_images(source: Path):
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [source]


def main():
    ap = argparse.ArgumentParser(description="Highway vehicle classifier and counter")
    ap.add_argument("source", type=Path, help="Image file or folder of images")
    ap.add_argument("--model", default="yolov8m.pt",
                    help="YOLO weights (yolov8n/s/m/l/x.pt). Larger = more accurate, slower")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    ap.add_argument("--imgsz", type=int, default=1280, help="Inference image size")
    ap.add_argument("--out", type=Path, default=Path("outputs"), help="Output folder")
    args = ap.parse_args()

    images = collect_images(args.source)
    if not images:
        raise SystemExit(f"No images found in {args.source}")

    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model)

    summary_rows = []
    for path in images:
        img = read_image(path)
        if img is None:
            print(f"[skip] cannot read {path}")
            continue

        annotated, detections, counts = analyse_image(
            img, model, conf=args.conf, iou=args.iou, imgsz=args.imgsz
        )

        cv2.imwrite(str(args.out / f"{path.stem}_annotated.jpg"), annotated)
        with open(args.out / f"{path.stem}_detections.json", "w") as f:
            json.dump(
                {"image": path.name, "counts": counts,
                 "detections": [d.to_dict() for d in detections]},
                f, indent=2,
            )

        summary_rows.append({"image": path.name, **counts})
        print(f"{path.name}: total={counts['total']}  "
              f"cars={counts['car']}  buses={counts['bus']}  trucks={counts['truck']}")

    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "car", "bus", "truck", "total"])
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nResults saved in: {args.out.resolve()}")


if __name__ == "__main__":
    main()