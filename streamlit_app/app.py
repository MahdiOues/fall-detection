import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import pipeline                      # noqa: E402
from src.tracking import FallTracker          # noqa: E402
from utils import annotate_video              # noqa: E402

MODEL_DIR = ROOT / "streamlit_app" / "models"
POSE_WEIGHTS = str(MODEL_DIR / "yolo11s-pose.pt")
MAIN_MODE = "Main person (same input as training)"
TRACK_MODE = "Each tracked person (not yet validated)"



@st.cache_resource
def load_classifier(device, name):
    return pipeline.Classifier(MODEL_DIR, device, name)

st.set_page_config(page_title="Fall Detection and Tracking", layout="wide")
st.title("Fall Detection and Tracking")

device = "cuda" if torch.cuda.is_available() else "cpu"


with st.sidebar:
    st.header("Settings")
    model_name = st.radio("Model", ["GRU", "TCN"])
    classifier = load_classifier(device, model_name)
    config = classifier.config
    mode = st.radio("Prediction for", [MAIN_MODE, TRACK_MODE])
    threshold = st.slider("Fall probability threshold", 0.05, 0.95,
                          float(config["threshold"]), 0.05)
    k = st.slider("High windows in a row", 1, 5, int(config["consecutive_windows"]))
    cooldown = st.slider("Seconds between repeated alerts", 0, 60, int(config["cooldown_s"]))
    st.caption(f"Model: {model_name}. Running on: {device.upper()}.")

upload = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])

if upload and st.button("Analyse", type="primary"):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / ("input" + Path(upload.name).suffix.lower())
        source.write_bytes(upload.getbuffer())

        with st.spinner("Tracking people..."):
            # new tracker per video so IDs restart at 1
            tracker = FallTracker(POSE_WEIGHTS, device=device)
            tracking = tracker.process(source)
        with st.spinner("Scoring windows..."):
            if mode == MAIN_MODE:
                scores = pipeline.main_person_scores(source, YOLO(POSE_WEIGHTS),
                                                     classifier, device)
            else:
                scores = pipeline.per_track_scores(tracking, classifier)
        alerts = {person: pipeline.find_alerts(t, p, threshold, k, cooldown)
                  for person, (t, p) in scores.items()}
        with st.spinner("Writing the annotated video..."):
            main = mode == MAIN_MODE
            drawn = alerts
            if main:      # the alert is for the scene, so highlight every box
                times = alerts[pipeline.MAIN_PERSON]
                drawn = {track_id: times for track_id in tracking.track_ids()} or alerts
            output, mime = annotate_video(source, folder, tracking, drawn, main)

        st.session_state.result = {
            "model": model_name,
            "name": upload.name, "video": output.read_bytes(), "mime": mime, "scores": scores,
            "alerts": alerts, "threshold": threshold, "k": k,
            "frames": len(tracking.frame_status), "ids": len(tracking.track_ids()),
            "missed": int((tracking.frame_status.n_tracked == 0).sum()),
        }

result = st.session_state.get("result")
if result:
    st.subheader(f"{result['name']} ({result['model']})")
    st.caption(f"Settings used: threshold {result['threshold']:.2f}, "
               f"{result['k']} window(s) in a row. Press Analyse again after changing them.")
    total = sum(len(times) for times in result["alerts"].values())
    if total:
        st.error(f"Fall detected: {total} alert(s)")
    else:
        st.success("No fall detected")
    a, b, c = st.columns(3)
    a.metric("Frames", result["frames"])
    b.metric("Track IDs", result["ids"])
    c.metric("Frames with nobody tracked", result["missed"])
    st.video(result["video"], format=result["mime"])

    for person, (times, probs) in result["scores"].items():
        title = "Main person" if person == pipeline.MAIN_PERSON else f"ID {person}"
        alert_times = ", ".join(f"{t:.1f} s" for t in result["alerts"][person]) or "none"
        st.markdown(f"**{title}**: highest probability {probs.max():.2f}, alerts: {alert_times}")
        st.line_chart(pd.DataFrame({"fall probability": probs}, index=pd.Index(times, name="seconds")))
    if not result["scores"]:
        st.warning("Nobody was tracked in this video.")
