# Highway Vehicle Classifier & Counter

Takes a highway image, detects every vehicle with a YOLOv8 deep-learning model,
classifies it as **Car (light vehicle)**, **Bus** or **Truck (heavy vehicle)**,
and reports how many of each there are.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The YOLO weights (`yolov8m.pt`) download automatically on the first run.

## Run

**Command line** (single image or a whole folder):

```bash
python main.py highway.jpg
python main.py my_images/ --model yolov8x.pt --conf 0.3
```

Outputs go to `outputs/`:

| File | Content |
|---|---|
| `<name>_annotated.jpg` | Image with coloured boxes and a count panel |
| `<name>_detections.json` | Every detection: class, confidence, box |
| `summary.csv` | Counts per image |

**Web app:**

```bash
streamlit run app.py
```

Upload an image, adjust the model and threshold in the sidebar, view counts and download the result.

## Use it in your own code

```python
import cv2
from vehicle_counter.detector import load_model, analyse_image

model = load_model("yolov8m.pt")
img = cv2.imread("highway.jpg")
annotated, detections, counts = analyse_image(img, model)
print(counts)   # {'car': 12, 'bus': 1, 'truck': 4, 'total': 17}
```

## How it works

1. A YOLOv8 model pretrained on COCO detects vehicles. Only the COCO classes
   `car`, `bus` and `truck` are kept.
2. Inference runs at 1280 px with class-agnostic NMS, which helps with small,
   distant vehicles and avoids double boxes on the same vehicle.
3. Detections are counted per category and drawn on the image.

## Tips for accuracy

- Missing far-away vehicles: use a bigger model (`yolov8l.pt` / `yolov8x.pt`), raise `--imgsz`, or lower `--conf`.
- False detections: raise `--conf`.
- Vans, pickups and SUVs are treated as "car" or "truck" depending on how the pretrained model sees them. For exact Indian highway classes (LCV, HCV, multi-axle, tempo, auto-rickshaw), fine-tune on a labelled dataset: `model.train(data="your_data.yaml", epochs=50)`.
- This counts vehicles in a single image. For counting across video you would add tracking (e.g. `model.track(...)`) to avoid counting the same vehicle twice.
