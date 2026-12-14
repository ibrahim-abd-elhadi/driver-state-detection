"""Streamlit demo: detect the driver's state in a photo or a video."""

import tempfile
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from driver_monitor import DriverMonitor

WEIGHTS = Path(__file__).parent / "weights" / "best.pt"

st.set_page_config(page_title="Driver State Detector", page_icon="🚗")
st.title("Driver State Detector")
st.caption("YOLO11n trained to spot four driver states: Distracted, Drowsy, SafeDriving and Smartphone.")


@st.cache_resource
def load_model():
    return YOLO(str(WEIGHTS))


model = load_model()
conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
st.slider("Video alert after (seconds in a risky state)", 0.5, 5.0, 2.0, 0.5, key="alert_seconds")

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

        alert_seconds = st.session_state.get("alert_seconds", 2.0)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        monitor = DriverMonitor(fps=fps, alert_seconds=alert_seconds, conf_threshold=conf)
        frame_holder = st.empty()
        state_holder = st.empty()
        alerts = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(frame, imgsz=320, conf=conf, verbose=False)[0]
            update = monitor.update(DriverMonitor.from_result(result, model.names))
            frame_idx += 1
            if update.alert:
                alerts.append((frame_idx / fps, update.alert))
            frame_holder.image(result.plot(), channels="BGR")
            state_holder.markdown(f"Current state: **{update.state}** for {update.seconds_in_state:.1f} s")
        cap.release()
        Path(video_path).unlink(missing_ok=True)
        if alerts:
            for t, state in alerts:
                st.warning(f"Alert at {t:.1f} s: driver {state} for {alert_seconds:.0f}+ seconds")
        else:
            st.info("No alerts: no risky state lasted long enough.")
        st.success("Done")
