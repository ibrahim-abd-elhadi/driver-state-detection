"""Streamlit demo: detect the driver's state in a photo or a video."""

import tempfile
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image
from ultralytics import YOLO

WEIGHTS = Path(__file__).parent / "weights" / "best.pt"

st.set_page_config(page_title="Driver State Detector", page_icon="🚗")
st.title("Driver State Detector")
st.caption("YOLO11n trained to spot four driver states: Distracted, Drowsy, SafeDriving and Smartphone.")


@st.cache_resource
def load_model():
    return YOLO(str(WEIGHTS))


model = load_model()
conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)

uploaded = st.file_uploader(
    "Upload a photo or a video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
)

if uploaded:
    if uploaded.type.startswith("image"):
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Original photo")

        result = model.predict(img, imgsz=320, conf=conf, verbose=False)[0]
        st.image(result.plot()[:, :, ::-1], caption="Detection result")

        for box in result.boxes:
            st.write(f"**{model.names[int(box.cls)]}**: {float(box.conf):.2f}")

    elif uploaded.type.startswith("video"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
            tfile.write(uploaded.read())
            video_path = tfile.name

        st.video(video_path)
        st.write("Running detection frame by frame...")

        cap = cv2.VideoCapture(video_path)
        frame_holder = st.empty()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(frame, imgsz=320, conf=conf, verbose=False)[0]
            frame_holder.image(result.plot(), channels="BGR")
        cap.release()
        Path(video_path).unlink(missing_ok=True)
        st.success("Done")
