# -*- coding: utf-8 -*-
"""Headless core of the Streamlit demo app: YOLO Pose -> 66 features -> GRU.

It keeps the EXACT preprocessing used to train the GRU in ``notebooks/02_pose_gru.ipynb``:

* video sampled at ``TARGET_FPS = 30`` (``step = round(fps / 30)`` when the clip is faster);
* primary person = detection with the highest mean keypoint confidence (same as Cell 9);
* 66 frame features via ``src.features.pose_features.video_to_frame_features``;
* sliding windows ``WINDOW = 30`` frames, ``STRIDE = 5``, left zero-padding for short clips;
* P(fall) from ``models/gru`` via ``src.classification.gru_inference.GRUPredictor``;
* alert when P(fall) >= threshold (validation-tuned value = 0.40).

This module depends only on numpy / pandas / cv2 / torch / ultralytics, not on Streamlit,
so it can be tested headless.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import features as F
from src.pipeline import Classifier, dense_starts

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]
TARGET_FPS = F.TARGET_FPS
DEFAULT_GRU_DIR = ROOT / "streamlit_app" / "models"
POSE_DIR = ROOT / "streamlit_app" / "models"
DEFAULT_POSE_WEIGHTS = "yolo11s-pose.pt"
N_KEYPOINTS = 17
DEFAULT_KPT_CONF_THRESH = F.KPT_CONF_THRESH


def _video_to_frame_features(xy, conf, width, height, fps_eff, kpt_conf):
    """Call the shared feature code with the selected keypoint confidence threshold."""
    old = F.KPT_CONF_THRESH
    F.KPT_CONF_THRESH = float(kpt_conf)
    try:
        return F.video_to_frame_features(xy, conf, width, height, fps_eff)
    finally:
        F.KPT_CONF_THRESH = old


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def resolve_device(device=None) -> str:
    """'auto' / None -> '0' on a CUDA machine else 'cpu'; otherwise return str(device)."""
    if device is None or str(device).lower() in ("auto", ""):
        return "0" if torch.cuda.is_available() else "cpu"
    if str(device).lower() == "cpu":
        return "cpu"
    s = str(device)
    if s.startswith("cuda:"):
        s = s.split(":", 1)[1]
    return s


def pose_weight_options():
    """Selectable YOLO Pose weights for the sidebar -> list of (label, value) for existing local files only."""
    opts = []
    for name, label in (("yolo11s-pose.pt", "yolo11s-pose.pt (training parity, slower)"),
                        ("yolo11n-pose.pt", "yolo11n-pose.pt (fast, recommended on CPU)")):
        local = POSE_DIR / name
        if local.exists():
            opts.append((f"{label} - local", str(local)))
    return opts


def default_pose_weights() -> str:
    """Prefer a local weights file: yolo11s-pose.pt, then yolo11n-pose.pt, else auto-download s."""
    for name in ("yolo11s-pose.pt", "yolo11n-pose.pt"):
        if (POSE_DIR / name).exists():
            return str(POSE_DIR / name)
    return DEFAULT_POSE_WEIGHTS


def default_gru_threshold(gru_dir=DEFAULT_GRU_DIR, model_name="GRU") -> float:
    """Chosen threshold stored in the model artifacts (fallback 0.40)."""
    try:
        import json
        if str(model_name).upper() == "TCN":
            cfg = json.loads((Path(gru_dir) / "tcn_threshold.json").read_text(encoding="utf-8"))
            return float(cfg["threshold"])
        cfg = json.loads((Path(gru_dir) / "alert_config.json").read_text(encoding="utf-8"))
        return float(cfg["threshold"])
    except Exception:
        return 0.40


def open_camera(index: int = 0, width: int = 640, height: int = 480):
    """Open a local webcam with the best backend available; returns cv2.VideoCapture or None.

    Opening and resolution setting are wrapped in try/except because some camera drivers
    (OpenCV 5 + DirectShow/MSMF on Windows) raise "Unknown C++ exception" from
    ``cap.set(CAP_PROP_FRAME_WIDTH/HEIGHT, ...)`` even though the capture itself works.
    If setting the resolution fails we simply keep the camera's native resolution.
    """
    import os
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        try:
            cap = cv2.VideoCapture(int(index), backend)
        except Exception:
            continue
        try:
            opened = bool(cap.isOpened())
        except Exception:
            opened = False
        if opened:
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height)):
                try:
                    cap.set(prop, value)
                except Exception:
                    pass                              # driver quirk: keep native resolution, never crash
            return cap
        try:
            cap.release()
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# overlay drawing (OpenCV, BGR frames)
# ---------------------------------------------------------------------------
def draw_overlay(frame_bgr, xy=None, conf=None, prob=None, threshold=0.40, alert=False,
                 kpt_conf=DEFAULT_KPT_CONF_THRESH, warming=False, fps=None):
    """Draw skeleton + status banner + probability gauge on a copy of the frame (BGR -> BGR)."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    s = float(np.clip(min(w, h) / 720.0, 0.5, 1.8))          # UI scale
    thick = max(1, int(round(2 * s)))

    # --- skeleton -----------------------------------------------------------
    visible = None
    if xy is not None and conf is not None:
        xy = np.asarray(xy, dtype=np.float32)
        conf = np.asarray(conf, dtype=np.float32)
        visible = np.isfinite(xy).all(axis=1) & (conf >= kpt_conf)
        safe = np.where(np.isfinite(xy), xy, 0.0)               # NaN keypoints are not drawn
        pts = [tuple(np.round(safe[k]).astype(int)) for k in range(len(xy))]

        for a, b in SKELETON_EDGES:
            if visible[a] and visible[b]:
                cv2.line(out, pts[a], pts[b], (0, 230, 0), thick, cv2.LINE_AA)
        for k in range(len(xy)):
            if visible[k]:
                cv2.circle(out, pts[k], max(3, int(round(4 * s))), (0, 190, 255), -1, cv2.LINE_AA)

        if visible.sum() >= 2:
            vx = xy[visible, 0]
            vy = xy[visible, 1]
            pad = int(round(10 * s))
            p1 = (int(np.clip(vx.min() - pad, 0, w - 1)), int(np.clip(vy.min() - pad, 0, h - 1)))
            p2 = (int(np.clip(vx.max() + pad, 0, w - 1)), int(np.clip(vy.max() + pad, 0, h - 1)))
            color = (0, 0, 235) if alert else (255, 170, 0)
            cv2.rectangle(out, p1, p2, color, thick, cv2.LINE_AA)

    # --- top status banner ------------------------------------------------
    no_person = bool(visible is not None and not visible.any())
    if warming:
        title = "WARMING UP - collecting frames..."
        banner = (70, 70, 70)
    elif no_person:
        # never show FALL/NO FALL when the pose model sees nobody in this frame
        title = "NO PERSON DETECTED"
        banner = (70, 70, 70)
    elif prob is None:
        title = "NO PREDICTION YET"
        banner = (70, 70, 70)
    elif alert:
        title = f"FALL DETECTED   P(fall)={prob:.2f}  (threshold {threshold:.2f})"
        banner = (0, 0, 205)
    else:
        title = f"NO FALL   P(fall)={prob:.2f}  (threshold {threshold:.2f})"
        banner = (35, 110, 35)

    font = cv2.FONT_HERSHEY_SIMPLEX
    bar_h = max(34, int(round(42 * s)))
    blend = out.copy()
    cv2.rectangle(blend, (0, 0), (w, bar_h), banner, -1)
    cv2.addWeighted(blend, 0.80, out, 0.20, 0, out)

    fs = max(0.45, 0.62 * s)
    (tw, th), _ = cv2.getTextSize(title, font, fs, max(1, thick - 1))
    while tw > w - int(16 * s) and fs > 0.30:                  # shrink long titles to fit
        fs *= 0.9
        (tw, th), _ = cv2.getTextSize(title, font, fs, max(1, thick - 1))
    cv2.putText(out, title, (int(10 * s), int((bar_h + th) / 2)), font, fs, (255, 255, 255),
                max(1, thick - 1), cv2.LINE_AA)

    # --- bottom probability gauge ------------------------------------------
    if prob is not None and not no_person:
        gx0, gy0 = int(14 * s), h - int(22 * s)
        gx1, gy1 = w - int(14 * s), h - int(14 * s)
        if gx1 > gx0 + 40 and gy1 > gy0:
            cv2.rectangle(out, (gx0, gy0), (gx1, gy1), (40, 40, 40), -1)
            fill_x = gx0 + int(round((gx1 - gx0) * float(np.clip(prob, 0.0, 1.0))))
            gcolor = (0, 0, 230) if alert else (40, 190, 40)
            cv2.rectangle(out, (gx0, gy0), (fill_x, gy1), gcolor, -1)
            tx = gx0 + int(round((gx1 - gx0) * float(np.clip(threshold, 0.0, 1.0))))
            cv2.line(out, (tx, gy0 - int(4 * s)), (tx, gy1 + int(4 * s)), (255, 255, 255),
                     max(1, int(round(2 * s))), cv2.LINE_AA)

    if fps is not None:
        txt = f"{fps:.1f} FPS"
        (fw, fh), _ = cv2.getTextSize(txt, font, 0.5 * s, 1)
        cv2.putText(out, txt, (w - fw - int(10 * s), bar_h + fh + int(10 * s)), font, 0.5 * s,
                    (240, 240, 240), 1, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# offline video analyzer
# ---------------------------------------------------------------------------
class PoseGruAnalyzer:
    """YOLO Pose + GRU/TCN. Use :meth:`analyze_video` for uploaded files, :class:`LiveFallSession` for a webcam."""

    def __init__(self, pose_weights=None, gru_dir=DEFAULT_GRU_DIR, device="auto", imgsz=640,
                 pose_conf=0.25, max_det=5, target_fps=TARGET_FPS,
                 kpt_conf=DEFAULT_KPT_CONF_THRESH, gru_threshold=None, gru_device="cpu",
                 model_name="GRU"):
        from ultralytics import YOLO

        self.pose_weights = str(pose_weights or default_pose_weights())
        self.device = resolve_device(device)
        self.imgsz = int(imgsz)
        self.pose_conf = float(pose_conf)
        self.max_det = int(max_det)
        self.target_fps = int(target_fps)
        self.kpt_conf = float(kpt_conf)
        self.model_name = str(model_name).upper()
        if self.model_name not in ("GRU", "TCN"):
            raise ValueError(f"Unknown model: {model_name}")

        self.gru = Classifier(gru_dir, device=gru_device, name=self.model_name)
        self.gru_threshold = float(self.gru.config["threshold"] if gru_threshold is None else gru_threshold)
        self.window = int(F.WINDOW)
        self.feature_dim = int(F.FEATURE_DIM)
        self.detector = YOLO(self.pose_weights)

    def predict_windows(self, raw_windows):
        """Raw (N, window, 66) windows -> (N,) P(fall)."""
        arr = np.asarray(raw_windows, dtype=np.float16)
        return np.asarray(self.gru.predict(arr), dtype=np.float64)

    # -- single frame pose --------------------------------------------------
    def pose_step(self, frame_bgr):
        """Run YOLO Pose on one BGR frame -> (xy (17,2) pixels or NaN, conf (17,))."""
        res = self.detector.predict(frame_bgr, imgsz=self.imgsz, conf=self.pose_conf, iou=0.7,
                                    max_det=self.max_det, verbose=False, device=self.device)
        person = F.extract_primary_person(res[0]) if res else None
        if person is None:
            return (np.full((N_KEYPOINTS, 2), np.nan, dtype=np.float32),
                    np.zeros(N_KEYPOINTS, dtype=np.float32))
        xy, conf = person
        return np.asarray(xy, dtype=np.float32), np.asarray(conf, dtype=np.float32)

    # -- offline analysis ---------------------------------------------------
    def analyze_video(self, video_path, max_frames=None, annotate=True, output_dir=None,
                      progress_cb=None, max_preview_frames=6):
        """Run the full pipeline over a video file and return a result dict (see README)."""
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path.name} (unsupported codec or corrupt file)")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (0.0 < fps < 240.0):
            fps = 30.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / self.target_fps))) if fps > self.target_fps else 1
        fps_eff = fps / step
        max_sampled = None if (max_frames is None or int(max_frames) <= 0) else int(max_frames)
        est_total = int(np.ceil(n_total / step)) if n_total > 0 else 0
        if max_sampled is not None:
            est_total = min(est_total, max_sampled) if est_total > 0 else max_sampled

        xy_list, conf_list = [], []
        width = height = 0
        frame_i = 0
        t_start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_i % step == 0:
                if height == 0:
                    height, width = frame.shape[:2]
                if max_sampled is not None and len(xy_list) >= max_sampled:
                    break
                xy, conf = self.pose_step(frame)
                xy_list.append(xy)
                conf_list.append(conf)
                if progress_cb is not None:
                    progress_cb(len(xy_list), est_total)
            frame_i += 1
        cap.release()
        if not xy_list or width == 0:
            raise ValueError("No frames could be decoded from this video.")

        T = len(xy_list)
        XY = np.stack(xy_list).astype(np.float32)          # (T, 17, 2) pixels
        CF = np.stack(conf_list).astype(np.float32)        # (T, 17)
        pose_s = time.perf_counter() - t_start

        # ---- same feature + window code as the training notebook -----------
        feats = _video_to_frame_features(XY, CF, width, height, fps_eff, self.kpt_conf)
        starts = dense_starts(T)
        windows = np.stack([F.make_window(feats, s) for s in starts]).astype(np.float16)
        t_gru = time.perf_counter()
        probs = self.predict_windows(windows)
        gru_ms = (time.perf_counter() - t_gru) * 1000.0 / max(len(starts), 1)

        # ---- per-frame score (max prob of windows covering the frame) ------
        frame_score = np.zeros(T, dtype=np.float32)
        rows = []
        for k, (s, p) in enumerate(zip(starts, probs)):
            if s < 0:                                       # short clip -> left padded single window
                i0, i1 = 0, T
            else:
                i0, i1 = s, min(s + self.window, T)
            frame_score[i0:i1] = np.maximum(frame_score[i0:i1], float(p))
            rows.append({
                "window_id": k,
                "start_frame": i0,
                "end_frame": i1,
                "start_s": round(i0 / fps_eff, 3),
                "end_s": round(i1 / fps_eff, 3),
                "n_real_frames": i1 - i0,
                "prob_fall": round(float(p), 6),
                "prediction": "FALL" if p >= self.gru_threshold else "NO_FALL",
            })
        win_df = pd.DataFrame(rows)

        video_prob = float(probs.max())
        video_pred = "FALL" if video_prob >= self.gru_threshold else "NO_FALL"
        pos = np.isfinite(XY).any(axis=(1, 2))             # frames with a detected person
        coverage = float(pos.mean()) if T else 0.0

        # ---- preview frames (annotated) -----------------------------------
        previews = []
        if max_preview_frames and max_preview_frames > 0:
            peak_t = int(np.argmax(frame_score))
            even = [int(round(x)) for x in np.linspace(0, T - 1, int(max_preview_frames))]
            want_t = sorted(set(even) | {peak_t})
            wanted_frames = {t * step: t for t in want_t}
            cap = cv2.VideoCapture(str(video_path))
            fi = 0
            got = {}
            while len(got) < len(wanted_frames):
                ok, frame = cap.read()
                if not ok:
                    break
                if fi in wanted_frames:
                    got[fi] = frame
                fi += 1
            cap.release()
            for fi, t in wanted_frames.items():
                if fi not in got:
                    continue
                p = float(frame_score[t])
                ann = draw_overlay(got[fi], XY[t], CF[t], p, self.gru_threshold,
                                   p >= self.gru_threshold, self.kpt_conf,
                                   warming=False, fps=None)
                previews.append({
                    "t": t / fps_eff,
                    "frame": t * step,
                    "prob": p,
                    "alert": bool(p >= self.gru_threshold),
                    "rgb": cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                })

        # ---- annotated output video (optional) ----------------------------
        annotated_path, annotated_error = None, None
        if annotate:
            out_dir = Path(output_dir) if output_dir else video_path.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{video_path.stem}_annotated.mp4"
            try:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("OpenCV could not open an mp4v VideoWriter")
                cap = cv2.VideoCapture(str(video_path))
                fi = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t = fi // step
                    if t >= T:
                        break
                    p = float(frame_score[t])
                    ann = draw_overlay(frame, XY[t], CF[t], p, self.gru_threshold,
                                       p >= self.gru_threshold, self.kpt_conf,
                                       warming=False, fps=None)
                    writer.write(ann)
                    fi += 1
                cap.release()
                writer.release()
                annotated_path = str(out_path)
            except Exception as exc:                       # never fail the analysis because of the export
                annotated_error = f"{type(exc).__name__}: {exc}"
                annotated_path = None

        total_s = time.perf_counter() - t_start
        return {
            "video_name": video_path.name,
            "model_name": self.model_name,
            "source_path": str(video_path),
            "fps": fps,
            "fps_eff": fps_eff,
            "step": step,
            "width": width,
            "height": height,
            "duration_s": T / fps_eff,
            "n_frames_file": n_total,
            "n_frames_analyzed": T,
            "threshold": float(self.gru_threshold),
            "video_prob": video_prob,
            "video_pred": video_pred,
            "mean_prob": float(probs.mean()),
            "n_windows": int(len(starts)),
            "n_alert_windows": int((probs >= self.gru_threshold).sum()),
            "detection_coverage": coverage,
            "pose_ms_per_frame": pose_s * 1000.0 / T,
            "gru_ms_per_window": gru_ms,
            "total_ms_per_frame": total_s * 1000.0 / T,
            "total_s": total_s,
            "windows_df": win_df,
            "previews": previews,
            "annotated_path": annotated_path,
            "annotated_error": annotated_error,
            "gru_threshold": float(self.gru_threshold),
        }


# ---------------------------------------------------------------------------
# live webcam session
# ---------------------------------------------------------------------------
class LiveFallSession:
    """Rolling 30-frame buffer for live webcam inference.

    Feed every webcam frame to :meth:`update`; it runs YOLO Pose on the frame, keeps the last
    ``WINDOW`` frames of keypoints, computes the 66 features on that rolling buffer and scores
    the latest 30-frame window with the GRU.
    """

    def __init__(self, analyzer, alert_hold_s=2.0, min_frames=8, min_visible_frac=0.2):
        self.analyzer = analyzer
        self.window = int(analyzer.window)
        self.alert_hold_s = float(alert_hold_s)
        self.min_frames = int(min_frames)
        self.min_visible_frac = float(min_visible_frac)
        self._xy = deque(maxlen=self.window)
        self._conf = deque(maxlen=self.window)
        self._person = deque(maxlen=self.window)
        self.reset()

    def reset(self):
        self._xy.clear()
        self._conf.clear()
        self._person.clear()
        self.n_frames = 0
        self.last_prob = None
        self.last_alert_t = None
        self.fps_eff = float(self.analyzer.target_fps)
        self._last_t = None
        self.t_start = None
        self.history = []            # [{"t": seconds since start, "P(fall)": p, "threshold": thr}, ...]
        self.max_prob = None
        self.n_alert_frames = 0

    def update(self, frame_bgr, t=None):
        t = time.perf_counter() if t is None else float(t)
        if self.t_start is None:
            self.t_start = t
        if self._last_t is not None:
            dt = t - self._last_t
            if 0.001 <= dt <= 2.0:
                inst = float(np.clip(1.0 / dt, 1.0, 120.0))
                if self.n_frames <= 1:
                    self.fps_eff = inst
                else:
                    self.fps_eff = 0.9 * self.fps_eff + 0.1 * inst
        self._last_t = t

        h, w = frame_bgr.shape[:2]
        xy, conf = self.analyzer.pose_step(frame_bgr)
        self._xy.append(xy)
        self._conf.append(conf)
        self._person.append(bool(np.isfinite(xy).all(axis=1).any()))
        self.n_frames += 1

        n = len(self._xy)
        warming = n < self.min_frames
        visible_frac = float(np.mean(self._person)) if n else 0.0
        prob = None
        no_person = False
        if not warming:
            if visible_frac < self.min_visible_frac:
                # nobody tracked in the recent buffer -> the all-zero window is meaningless (the raw
                # GRU score for all-zero input is ~0.47, which would otherwise raise false alerts)
                no_person = True
            else:
                fps_feat = float(np.clip(self.fps_eff, 5.0, float(self.analyzer.target_fps)))
                feats = _video_to_frame_features(
                    np.stack(self._xy), np.stack(self._conf), w, h, fps_feat, self.analyzer.kpt_conf
                )
                win = F.make_window(feats, -1)                  # left pad while buffer < window
                prob = float(self.analyzer.predict_windows(win[None])[0])
                self.last_prob = prob
                self.history.append({
                    "t": round(t - self.t_start, 3),
                    "P(fall)": round(prob, 5),
                    "threshold": float(self.analyzer.gru_threshold),
                })
                self.max_prob = prob if self.max_prob is None else max(self.max_prob, prob)
                if prob >= self.analyzer.gru_threshold:
                    self.last_alert_t = t
                    self.n_alert_frames += 1

        hold = (self.last_alert_t is not None) and ((t - self.last_alert_t) <= self.alert_hold_s)
        alert = bool(hold and prob is not None)
        return {
            "prob": prob,
            "alert": alert,
            "raw_alert": bool(prob is not None and prob >= self.analyzer.gru_threshold),
            "warming": warming,
            "no_person": bool(no_person),
            "visible_frac": visible_frac,
            "xy": xy,
            "conf": conf,
            "fps": self.fps_eff,
            "n_frames": self.n_frames,
            "t_rel": t - self.t_start,
        }
