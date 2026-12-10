"""Web UI. Run with:  streamlit run app.py"""

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from vehicle_counter.detector import analyse_image, load_model

st.set_page_config(page_title="Highway Vehicle Counter", layout="wide")
st.title("Highway Vehicle Classifier & Counter")
st.caption("Detects cars (light), buses and trucks (heavy) and counts them.")


@st.cache_resource
def get_model(name: str):
    return load_model(name)


with st.sidebar:
    weights = st.selectbox(
        "Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
        index=2,
    )
    conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
    imgsz = st.select_slider("Inference size", [640, 960, 1280, 1600], value=1280)

file = st.file_uploader(
    "Upload a highway image",
    type=["jpg", "jpeg", "png", "bmp", "webp", "avif"],
)

if file:
    pil_img = Image.open(file).convert("RGB")
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    with st.spinner("Detecting vehicles..."):
        annotated, detections, counts = analyse_image(
            img, get_model(weights), conf=conf, imgsz=imgsz
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total vehicles", counts["total"])
    c2.metric("Cars (light)", counts["car"])
    c3.metric("Buses", counts["bus"])
    c4.metric("Trucks (heavy)", counts["truck"])

    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    ok, buf = cv2.imencode(".jpg", annotated)
    if ok:
        st.download_button("Download annotated image", buf.tobytes(),
                           "annotated.jpg", "image/jpeg")
    with st.expander("Detection details"):
        st.dataframe([d.to_dict() for d in detections])
