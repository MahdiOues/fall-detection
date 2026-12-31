# -*- coding: utf-8 -*-
"""Streamlit demo app — test the FallGRU model on an uploaded video or with a local webcam.

Run from the project root:

    streamlit run app/streamlit_app.py

Pipeline (identical to notebooks/02_pose_gru.ipynb):
    YOLO Pose -> primary person keypoints -> 66 features / frame -> 30-frame windows (stride 5)
    -> FallGRU -> P(fall); alert when P(fall) >= threshold (0.40, tuned on validation F1).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyzer import (  # noqa: E402
    DEFAULT_GRU_DIR,
    TARGET_FPS,
    LiveFallSession,
    PoseGruAnalyzer,
    default_gru_threshold,
    default_pose_weights,
    draw_overlay,
    open_camera,
    pose_weight_options,
    resolve_device,
)
from src import pipeline  # noqa: E402
from src.tracking import FallTracker  # noqa: E402
from utils import annotate_video  # noqa: E402

MAIN_MODE = "Main person (same input as training)"
TRACK_MODE = "Each tracked person (not yet validated)"

try:
    import torch
    HAS_CUDA = bool(torch.cuda.is_available())
    GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else ""
except Exception:                                            # pragma: no cover
    HAS_CUDA, GPU_NAME = False, ""

st.set_page_config(page_title="Fall Detection & Tracking — GRU/TCN tester", page_icon="🚨", layout="wide")

# ---------------------------------------------------------------------------
# cached model loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_analyzer(pose_weights: str, device: str, imgsz: int, pose_conf: float, kpt_conf: float,
                 model_name: str):
    """Load YOLO Pose + GRU/TCN once per settings combination."""
    return PoseGruAnalyzer(pose_weights=pose_weights, device=device, imgsz=imgsz,
                           pose_conf=pose_conf, kpt_conf=kpt_conf, model_name=model_name)


# ---------------------------------------------------------------------------
# sidebar: settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model settings")

    model_name = st.selectbox("Classifier model", ["GRU", "TCN"], index=0,
                              help="GRU (Majid) and TCN (Mahdi) use the same 66 features and preprocessing.")

    _opts = pose_weight_options()
    _labels = [lbl for lbl, _ in _opts]
    _values = [val for _, val in _opts]
    _default_w = default_pose_weights()
    _idx = _values.index(_default_w) if _default_w in _values else 0
    _sel = st.selectbox("Pose weights", range(len(_labels)), index=_idx,
                        format_func=lambda i: _labels[i],
                        help="yolo11s-pose.pt @ 640 was used to create the training data (best parity). "
                             "yolo11n-pose.pt is much faster on CPU for a live demo.")
    pose_weights = _values[_sel]

    _dev_opts = ["Auto", "CPU"] + ([f"GPU 0 — {GPU_NAME}"] if HAS_CUDA else [])
    _dev_lbl = st.selectbox("Device for YOLO Pose", _dev_opts, index=0,
                            help="Auto uses the GPU when CUDA is available, else CPU. The GRU is tiny and always runs on CPU.")
    device = "auto" if _dev_lbl == "Auto" else ("cpu" if _dev_lbl == "CPU" else "0")

    imgsz = st.selectbox("Pose image size (imgsz)", [640, 512, 480], index=0,
                         help="Training used 640. Lower = faster, slightly less accurate pose.")
    pose_conf = st.slider("Person detection confidence", 0.10, 0.60, 0.25, 0.05,
                          help="Training extraction used 0.25.")
    kpt_conf = st.slider("Keypoint visibility threshold", 0.10, 0.60, 0.30, 0.05,
                         help="Training used 0.30 (a keypoint below this is interpolated over time).")

    _thr_default = float(default_gru_threshold(model_name=model_name))
    threshold = st.slider("FALL threshold on P(fall)", 0.05, 0.95, _thr_default, 0.01,
                          key=f"threshold_{model_name}",
                          help=f"Validation-tuned threshold is {_thr_default:.2f}. Lower = more sensitive (fewer missed "
                               "falls, more false alarms); higher = stricter.")
    alert_hold = st.slider("Webcam alert hold (seconds)", 0.5, 5.0, 2.0, 0.5,
                           help="After the last window above threshold, keep the red alert on screen for this long.")
    with st.expander("Tracking settings (Each tracked person mode)"):
        track_k = st.slider("High windows in a row", 1, 5, 2, 1, key="track_k")
        track_cooldown = st.slider("Seconds between repeated alerts", 0, 60, 10, 1, key="track_cooldown")

    st.divider()
    st.caption("**Contract** — 30 frames @ 30 FPS per window · stride 5 · 66 features · "
               "left zero-padding for short clips · video score = max window P(fall).")
    st.caption(f"Model artifacts: `{DEFAULT_GRU_DIR.relative_to(ROOT)}`")
    if HAS_CUDA:
        st.success(f"CUDA available: {GPU_NAME}")
    else:
        st.info("No CUDA on this machine — using CPU. Tip: pick yolo11n-pose.pt, imgsz 480/512 for a smoother webcam.")

# ---------------------------------------------------------------------------
# header + artifact check
# ---------------------------------------------------------------------------
st.title(f"🚨 Fall Detection & Tracking — {model_name} model tester")
st.caption(f"**{model_name}** + **YOLO Pose** → upload a video **or** use your webcam to see window-level "
           "P(fall), the decision threshold and the alert.")

_required = ["feature_mean.npy", "feature_std.npy", "alert_config.json"]
_required += ["tcn_best.pt", "tcn_threshold.json"] if model_name == "TCN" else ["gru_best.pt", "gru_config.json"]
_missing = [n for n in _required if not (DEFAULT_GRU_DIR / n).exists()]
if _missing:
    st.error(f"{model_name} artifacts are missing in `streamlit_app/models/`: " + ", ".join(_missing))
    st.stop()


def build_analyzer() -> PoseGruAnalyzer:
    """Load (cached) analyzer for the current sidebar settings and apply the chosen threshold."""
    with st.spinner(f"Loading YOLO Pose + {model_name}..."):
        an = get_analyzer(pose_weights, device, int(imgsz), float(pose_conf), float(kpt_conf), model_name)
    an.gru_threshold = float(threshold)
    return an


# ---------------------------------------------------------------------------
# upload result rendering
# ---------------------------------------------------------------------------
def render_upload_result(res: dict, current_token: str):
    thr = float(res["threshold"])
    df = res["windows_df"]

    st.subheader(f"Results — `{res['video_name']}`")
    if res.get("_token") != current_token:
        st.info("Sidebar settings changed after this analysis — click **Analyze video** again to recompute.")

    coverage = float(res["detection_coverage"])
    no_person = coverage <= 0.0
    if no_person:
        st.warning(f"### ⚠️ NO PERSON DETECTED — the pose model found no person in any of the "
                   f"{res['n_frames_analyzed']} analyzed frames. The raw {res.get('model_name', model_name)} score "
                   f"(P(fall) = {res['video_prob']:.3f}) is not meaningful here and **no fall alert is raised**. "
                   f"Try a closer / higher-resolution clip, or lower the person detection confidence in the sidebar.")
    elif coverage < 0.5:
        st.warning(f"⚠️ A person was detected in only {coverage * 100:.0f}% of the analyzed frames — "
                   f"treat the scores with care.")

    if not no_person:
        if res["video_pred"] == "FALL":
            st.error(f"### 🚨 FALL DETECTED — max P(fall) = **{res['video_prob']:.3f}** ≥ threshold {thr:.2f}   "
                     f"({res['n_alert_windows']} of {res['n_windows']} windows flagged)")
        else:
            st.success(f"### ✅ NO FALL — max P(fall) = **{res['video_prob']:.3f}** < threshold {thr:.2f}   "
                       f"({res['n_alert_windows']} of {res['n_windows']} windows flagged)")

    m = st.columns(6)
    m[0].metric("Verdict (video)",
                "NO PERSON" if no_person else ("FALL" if res["video_pred"] == "FALL" else "NO FALL"))
    m[1].metric("Max P(fall)", f"{res['video_prob']:.3f}")
    m[2].metric("Mean P(fall)", f"{res['mean_prob']:.3f}")
    m[3].metric("Alert windows", f"{res['n_alert_windows']} / {res['n_windows']}")
    m[4].metric("Person visible", f"{res['detection_coverage'] * 100:.0f}%")
    m[5].metric("Speed", f"{res['total_ms_per_frame']:.0f} ms/frame")

    st.caption(
        f"Duration {res['duration_s']:.2f} s · analyzed {res['n_frames_analyzed']} frames "
        f"(source {res['fps']:.1f} FPS, step {res['step']} → {res['fps_eff']:.1f} FPS, {res['width']}×{res['height']}) · "
        f"window = 30 frames = {30.0 / max(res['fps_eff'], 1e-6):.1f} s · "
        f"pose {res['pose_ms_per_frame']:.1f} ms/frame · {res.get('model_name', model_name)} {res['gru_ms_per_window']:.3f} ms/window · "
        f"total {res['total_s']:.1f} s"
    )

    # ---- probability timeline -------------------------------------------
    chart_df = pd.DataFrame({
        "start_s": df["start_s"].to_numpy(),
        "P(fall)": df["prob_fall"].to_numpy(),
        "threshold": thr,
    }).set_index("start_s")
    st.markdown("**P(fall) per 30-frame window** — grey line = decision threshold")
    st.line_chart(chart_df[["P(fall)", "threshold"]], height=260)

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("**Annotated preview frames**")
        prev = res.get("previews") or []
        if prev:
            for start in range(0, len(prev), 2):
                cols = st.columns(2)
                for col, item in zip(cols, prev[start:start + 2]):
                    col.image(item["rgb"], caption=f"t = {item['t']:.2f} s · P(fall) = {item['prob']:.2f}"
                                                    f"{' · ALERT' if item['alert'] else ''}", width=300)
        else:
            st.write("No preview frames available.")

        st.markdown("**Downloads**")
        ann_path = res.get("annotated_path")
        if ann_path and Path(ann_path).exists():
            ap = Path(ann_path)
            st.download_button("⬇ Annotated video (.mp4)", data=ap.read_bytes(),
                               file_name=f"{Path(res['video_name']).stem}_annotated.mp4",
                               mime="video/mp4", key="dl_ann_video")
        elif res.get("annotated_error"):
            st.warning("Annotated video was not created: " + res["annotated_error"])
        elif not res.get("annotate_requested", True):
            st.caption("Annotated video was disabled for this run.")
        st.download_button("⬇ Window scores (.csv)", data=df.to_csv(index=False).encode("utf-8"),
                           file_name=f"{Path(res['video_name']).stem}_windows.csv",
                           mime="text/csv", key="dl_window_csv")

    with right:
        st.markdown("**Window scores** (P(fall) ≥ threshold → FALL)")
        st.dataframe(df, hide_index=True, height=320)
        top = df.sort_values("prob_fall", ascending=False).head(1).iloc[0]
        st.caption(f"Highest-risk window: {top['start_s']:.2f}–{top['end_s']:.2f} s · P(fall) = {top['prob_fall']:.3f} "
                   f"→ {top['prediction']}")


def render_track_result(res: dict, current_token: str):
    st.subheader(f"Results — `{res['video_name']}` · {res['model']} · each tracked person")
    if res.get("_token") != current_token:
        st.info("Sidebar settings changed after this analysis — click **Analyze video** again to recompute.")

    total = sum(len(times) for times in res["alerts"].values())
    if total:
        st.error(f"### 🚨 Fall detected — {total} alert(s)")
    else:
        st.success("### ✅ No fall detected")

    c = st.columns(4)
    c[0].metric("Frames", res["frames"])
    c[1].metric("Track IDs", res["ids"])
    c[2].metric("Frames with nobody tracked", res["missed"])
    c[3].metric("Threshold", f"{res['threshold']:.2f}")

    ann = res.get("annotated_path")
    if ann and Path(ann).exists():
        ap = Path(ann)
        st.download_button("⬇ Annotated video", data=ap.read_bytes(),
                           file_name=Path(res["video_name"]).stem + "_annotated" + ap.suffix,
                           mime=res["mime"], key="dl_track_video")
        st.video(str(ap))
    elif res.get("annotated_error"):
        st.warning("Annotated video was not created: " + res["annotated_error"])

    if not res["scores"]:
        st.warning("Nobody was tracked in this video.")
    for person, (times, probs) in res["scores"].items():
        alert_times = ", ".join(f"{t:.1f} s" for t in res["alerts"][person]) or "none"
        st.markdown(f"**ID {person}**: highest probability {float(probs.max()):.2f}, alerts: {alert_times}")
        st.line_chart(pd.DataFrame({"fall probability": probs}, index=pd.Index(times, name="seconds")))


# ---------------------------------------------------------------------------
# tabs
# ---------------------------------------------------------------------------
tab_upload, tab_cam, tab_about = st.tabs(["🎞️ Upload video", "📷 Webcam (this PC)", "ℹ️ How it works"])

# ============================ TAB 1: upload ================================
with tab_upload:
    up = st.file_uploader("Choose a video file (mp4, avi, mov, mkv, webm, m4v)",
                          type=["mp4", "avi", "mov", "mkv", "webm", "m4v"], key="video_upload")
    mode = st.radio("Prediction for", [MAIN_MODE, TRACK_MODE], horizontal=True, key="upload_mode")
    c1, c2, c3 = st.columns([1, 1, 1.4])
    max_seconds = c1.number_input("Max seconds to analyze (0 = full video)", min_value=0, max_value=600,
                                  value=0, step=5,
                                  help="Caps the number of frames sent to YOLO Pose. On CPU, 10 s of video at 30 FPS "
                                       "takes ~15–60 s depending on the pose weights and imgsz.")
    annotate = c2.checkbox("Create annotated video", value=True,
                           help="Writes an annotated video with skeleton + P(fall) banner for download.")

    token = json.dumps({
        "model": model_name,
        "weights": Path(pose_weights).name, "device": device, "imgsz": int(imgsz),
        "pose_conf": float(pose_conf), "kpt_conf": float(kpt_conf),
        "threshold": float(threshold), "max_seconds": int(max_seconds), "annotate": bool(annotate),
        "mode": mode, "track_k": int(track_k), "track_cooldown": int(track_cooldown),
    }, sort_keys=True)

    with c3:
        st.write("")
        run_clicked = st.button("▶ Analyze video", type="primary", disabled=up is None, key="btn_analyze")

    if run_clicked and up is not None:
        tmpdir = Path(tempfile.mkdtemp(prefix="fall_app_"))
        safe_name = Path(up.name).name
        src_path = tmpdir / safe_name
        src_path.write_bytes(up.getbuffer())

        analyzer = build_analyzer()
        if mode == MAIN_MODE:
            progress = st.progress(0.0, text="Running YOLO Pose on the video...")

            def _cb(done, total):
                frac = 0.0 if not total else min(done / max(total, 1), 1.0)
                progress.progress(frac, text=f"YOLO Pose: {done}/{total if total else '?'} frames analyzed")

            try:
                max_frames = int(max_seconds) * TARGET_FPS if int(max_seconds) > 0 else None
                res = analyzer.analyze_video(src_path, max_frames=max_frames, annotate=bool(annotate),
                                             output_dir=tmpdir, progress_cb=_cb, max_preview_frames=6)
                res["original_path"] = str(src_path)
                res["_token"] = token
                res["annotate_requested"] = bool(annotate)
                st.session_state["upload_result"] = res
                st.session_state.pop("track_result", None)
            except Exception as exc:                          # show a friendly error, keep the app alive
                st.session_state.pop("upload_result", None)
                st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
            finally:
                progress.empty()
        else:
            try:
                with st.spinner("Tracking people..."):
                    tracker = FallTracker(pose_weights, device=resolve_device(device))
                    tracking = tracker.process(src_path)
                with st.spinner(f"Scoring windows with {model_name}..."):
                    scores = pipeline.per_track_scores(tracking, analyzer.gru)
                alerts = {person: pipeline.find_alerts(t, p, threshold, int(track_k), int(track_cooldown))
                          for person, (t, p) in scores.items()}
                annotated_path, annotated_error, mime = None, None, "video/mp4"
                if annotate:
                    with st.spinner("Writing the annotated video..."):
                        try:
                            out, mime = annotate_video(src_path, tmpdir, tracking, alerts, False)
                            annotated_path = str(out)
                        except Exception as exc:
                            annotated_error = f"{type(exc).__name__}: {exc}"
                st.session_state["track_result"] = {
                    "video_name": up.name, "model": model_name, "threshold": float(threshold),
                    "k": int(track_k), "cooldown": int(track_cooldown), "scores": scores, "alerts": alerts,
                    "frames": len(tracking.frame_status), "ids": len(tracking.track_ids()),
                    "missed": int((tracking.frame_status.n_tracked == 0).sum()),
                    "annotated_path": annotated_path, "annotated_error": annotated_error,
                    "mime": mime, "_token": token,
                }
                st.session_state.pop("upload_result", None)
            except Exception as exc:
                st.session_state.pop("track_result", None)
                st.error(f"Analysis failed: {type(exc).__name__}: {exc}")

    if mode == MAIN_MODE:
        _res = st.session_state.get("upload_result")
        if _res is not None:
            st.divider()
            render_upload_result(_res, token)
        elif up is None:
            st.info("Upload a video clip (for example a short fall or no-fall clip) and click **Analyze video**. "
                    "Works best on clips similar to the dataset: one person visible, 1–10 seconds long.")
    else:
        _track_res = st.session_state.get("track_result")
        if _track_res is not None:
            st.divider()
            render_track_result(_track_res, token)
        elif up is None:
            st.info("Upload a video clip and click **Analyze video**. Each tracked person is scored separately.")

# ============================ TAB 2: webcam ================================
with tab_cam:
    st.markdown("Live inference with the **camera attached to this computer** (OpenCV `VideoCapture`). Every frame goes "
                "through YOLO Pose; the last **30 frames** of keypoints are converted to the same 66 features and scored "
                f"by the {model_name}. The banner turns **red** and an alert appears while P(fall) ≥ threshold.")
    if not HAS_CUDA:
        st.caption("CPU mode: pick `yolo11n-pose.pt` + imgsz 480/512 in the sidebar for the smoothest preview. "
                   "Lower FPS also lowers the velocity features, so a real fall may look slower than in training data — "
                   "on GPU the loop runs near 30 FPS like the training videos.")

    cc1, cc2, cc3 = st.columns([1, 1, 2])
    cam_index = cc1.number_input("Camera index (0 = default)", min_value=0, max_value=8, value=0, step=1,
                                 key="cam_index")
    with cc2:
        st.write("")
        run_cam = st.toggle("▶ Start camera", key="cam_run")
    if run_cam and not HAS_CUDA:
        cc3.caption("Tip: while the camera runs, closing this tab / toggling off stops it and frees the webcam.")

    if run_cam:
        try:
            cap = open_camera(int(cam_index))
            cam_err = None
        except Exception as exc:                              # last-resort guard: never crash the whole app
            cap, cam_err = None, f"{type(exc).__name__}: {exc}"
        if cap is None:
            st.error(f"Could not open camera index {cam_index}" + (f" ({cam_err})." if cam_err else ".") +
                     " Check that a webcam is connected, close other apps using it (Teams/Zoom/Camera), "
                     "allow camera access in Windows privacy settings, and try another camera index.")
        else:
            analyzer = build_analyzer()
            session = LiveFallSession(analyzer, alert_hold_s=float(alert_hold))
            alert_ph = st.empty()
            frame_ph = st.empty()
            m1, m2, m3, m4 = st.columns(4)
            mph = [m1.empty(), m2.empty(), m3.empty(), m4.empty()]
            chart_ph = st.empty()
            try:
                while st.session_state.get("cam_run", False):
                    try:
                        ok, frame = cap.read()
                    except Exception as exc:
                        st.warning(f"The camera failed while reading a frame ({type(exc).__name__}: {exc}). "
                                   "Try another camera index or reconnect the webcam.")
                        break
                    if not ok or frame is None:
                        st.warning("The camera returned no frame (unplugged or in use by another app?).")
                        break
                    state = session.update(frame)
                    ann = draw_overlay(frame, state["xy"], state["conf"], state["prob"], threshold,
                                       state["alert"], kpt_conf, warming=state["warming"], fps=state["fps"])
                    frame_ph.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB")

                    if state["alert"] and state["prob"] is not None:
                        alert_ph.error(f"🚨 **FALL DETECTED** — P(fall) = {state['prob']:.2f} ≥ threshold {threshold:.2f}. "
                                       "Alert triggered!")
                    elif state["no_person"]:
                        alert_ph.info("No person detected — step into the camera view to start scoring.")
                    elif state["prob"] is not None and state["prob"] >= 0.8 * threshold:
                        alert_ph.warning(f"Elevated risk — P(fall) = {state['prob']:.2f} (threshold {threshold:.2f})")
                    else:
                        alert_ph.empty()

                    mph[0].metric("Current P(fall)", "—" if state["prob"] is None else f"{state['prob']:.2f}")
                    mph[1].metric("Session max P(fall)", "—" if session.max_prob is None else f"{session.max_prob:.2f}")
                    mph[2].metric("Alert frames", int(session.n_alert_frames))
                    mph[3].metric("Processing rate", f"{state['fps']:.1f} FPS")

                    if session.history and (state["n_frames"] % 3 == 0 or state["alert"]):
                        cdf = pd.DataFrame(session.history).set_index("t")
                        chart_ph.line_chart(cdf[["P(fall)", "threshold"]], height=220)
            finally:
                try:
                    cap.release()
                except Exception:
                    pass

            st.session_state["cam_summary"] = {
                "max_prob": session.max_prob,
                "n_alert_frames": int(session.n_alert_frames),
                "n_frames": int(session.n_frames),
                "seconds": round(time.time() - (session.t_start or time.time()), 1),
                "threshold": float(threshold),
            }
            st.info("Camera stopped — webcam released.")

    _summary = st.session_state.get("cam_summary")
    if _summary is not None and not run_cam:
        if _summary["max_prob"] is None:
            st.caption(f"Last session: {_summary['n_frames']} frames processed, no prediction yet "
                       f"(need ≥ 8 frames).")
        else:
            verdict = "FALL detected" if _summary["max_prob"] >= _summary["threshold"] else "No fall detected"
            st.markdown(f"**Last session:** {_summary['seconds']:.1f} s · {_summary['n_frames']} frames · "
                        f"max P(fall) = **{_summary['max_prob']:.2f}** (threshold {_summary['threshold']:.2f}) · "
                        f"{_summary['n_alert_frames']} alert frames → **{verdict}**")

# ============================ TAB 3: about =================================
with tab_about:
    a, b = st.columns([1.2, 1])
    with a:
        st.markdown(
            """
**Pipeline used by this app** — GRU and TCN use the same preprocessing:

1. **Pose** — YOLO Pose on each frame; the *primary person* is the detection with the highest mean keypoint
   confidence. 17 COCO keypoints + confidences.
2. **Features (66 dims / frame)** — 34 normalized xy (centred on mid-hip, divided by torso length),
   17 confidences, 6 joint angles, torso angle from vertical, 4 hip/shoulder velocities, mean keypoint speed,
   bbox aspect, visibility ratio, `is_real_frame`.
3. **Missing keypoints** — keypoints with confidence < threshold are linearly interpolated over time.
4. **Window** — 30 frames at 30 FPS (1 s), stride 5. Short clips are left zero-padded and `is_real_frame = 0`
   on the padding. Every window inherits the video label (weak supervision).
5. **Classifier** — selectable **GRU** (`FallGRU`) or **TCN** (`FallTCN`). Feature standardization uses the
   training-only mean/std in `streamlit_app/models/`.
6. **Decision** — `P(fall) = sigmoid(logit)`. A window is FALL if `P(fall) >= threshold` (validation-tuned:
   GRU 0.40, TCN 0.50).
   Video score = **max** window probability.
            """
        )
    with b:
        st.markdown(
            """
**Reported results (test split, threshold 0.40)**

| Level | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| Window (8,644) | 0.895 | 0.909 | 0.902 | 0.970 |
| Video (950) | 0.815 | 0.998 | 0.897 | 0.993 |

**Things to know when testing**

- The model was trained with **clip-level labels** (not fall-frame annotations): it recognises motion
  patterns of clips that contain a fall, not the exact moment of impact.
- A **lying / sitting-down** person can trigger a false alarm (the no-fall classes include similar activities).
  Raise the threshold to make it stricter; lower it to catch more falls.
- **CPU webcam** runs at a lower FPS than 30, which changes the velocity features. For faithful behaviour run on
  a CUDA machine (or accept it as a rough demo).
- This is a **course prototype**, not a medical or safety-certified device.
            """
        )

st.divider()
st.caption("Fall Detection & Tracking · Majid (Pose + GRU) & Mahdi (Tracking + TCN) · "
           "test app for Model 1 — for research / coursework only.")
