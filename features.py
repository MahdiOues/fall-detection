"""Feature extraction copied from Majid's 02_pose_gru.ipynb. Do not edit the functions."""
import cv2
import numpy as np

KPT_CONF_THRESH  = 0.30
IMGSZ            = 640
POSE_CONF        = 0.25
MAX_DET          = 5
TARGET_FPS            = 30
WINDOW                = 30
STRIDE                = 5
MAX_WINDOWS_PER_VIDEO = 12
POSE_CHUNK            = 32
COCO_KPT_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
                  "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                  "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle"]
ANGLE_JOBS = [("angle_elbow_l", 5, 7, 9), ("angle_elbow_r", 6, 8, 10),
              ("angle_knee_l", 11, 13, 15), ("angle_knee_r", 12, 14, 16),
              ("angle_hip_l", 5, 11, 13), ("angle_hip_r", 6, 12, 14)]
FEATURE_NAMES = (
    [f"xy_norm_{n}_{c}" for n in COCO_KPT_NAMES for c in ("x", "y")]
    + [f"conf_{n}" for n in COCO_KPT_NAMES]
    + [job[0] for job in ANGLE_JOBS]
    + ["torso_angle_from_vertical"]
    + ["vel_hip_x", "vel_hip_y", "vel_shoulder_x", "vel_shoulder_y"]
    + ["mean_keypoint_speed", "bbox_aspect", "visibility_ratio", "is_real_frame"]
)
FEATURE_DIM = len(FEATURE_NAMES)
VELOCITY_CLIP = 10.0


def extract_primary_person(res):
    """Return (xy (17,2) in pixels, conf (17,)) of the primary person in an Ultralytics Results, or None.
    Primary person = detection with the highest mean keypoint confidence (tie-break: first)."""
    kps = getattr(res, "keypoints", None)
    if kps is None or kps.xy is None or len(kps.xy) == 0:
        return None
    xy = kps.xy.detach().cpu().numpy().astype(np.float32)          # (n, 17, 2) original-image pixels
    if kps.conf is not None:
        conf = kps.conf.detach().cpu().numpy().astype(np.float32)   # (n, 17)
    else:
        conf = np.ones(xy.shape[:2], dtype=np.float32)
    j = int(np.argmax(conf.mean(axis=1)))
    return xy[j], conf[j]


def interpolate_over_time(arr, valid):
    """arr: (T, K) float with NaNs; valid: (T, K) bool. Fill missing values per column by linear
    interpolation over time, clamping to the nearest observed value (ffill/bfill). Columns with no
    observation stay 0. Returns (filled, observed_mask)."""
    arr = np.asarray(arr, dtype=np.float32)
    obs = np.asarray(valid, dtype=bool) & np.isfinite(arr)
    T, K = arr.shape
    out = np.zeros((T, K), dtype=np.float32)
    if T == 0:
        return out, obs
    t = np.arange(T)
    for k in range(K):
        m = obs[:, k]
        if m.all():
            out[:, k] = arr[:, k]
        elif m.any():
            out[:, k] = np.interp(t, t[m], arr[m, k])
    return out, obs


def prepare_landmarks(xy_px, conf, width, height):
    """Missing-point handling + normalization for ONE video.
    Input : xy_px (T,17,2) pixels (NaN when no person), conf (T,17), frame width/height.
    Step 1: observed = finite xy & conf >= KPT_CONF_THRESH; convert to image-normalized coords (x/W, y/H);
            linearly interpolate missing keypoints over time; confidence feature = 0 for imputed points.
    Step 2: center every frame at mid-hip and divide by torso length (mid-hip -> mid-shoulder distance).
            Frames with a degenerate torso (< 0.02 of the image) or no observed keypoint get norm_xy = 0."""
    xy = np.asarray(xy_px, dtype=np.float32)
    cf = np.asarray(conf, dtype=np.float32)
    T = xy.shape[0]
    valid = np.isfinite(xy).all(axis=-1) & (cf >= KPT_CONF_THRESH)

    img = xy.copy()
    img[..., 0] /= max(float(width), 1.0)
    img[..., 1] /= max(float(height), 1.0)
    img[~valid] = np.nan
    flat, obs = interpolate_over_time(img.reshape(T, 34), valid.reshape(T, 17).repeat(2, axis=1))
    pts_img = flat.reshape(T, 17, 2)
    conf_used = np.where(valid, cf, 0.0).astype(np.float32)

    mid_hip = 0.5 * (pts_img[:, 11] + pts_img[:, 12])
    mid_sh  = 0.5 * (pts_img[:, 5] + pts_img[:, 6])
    scale = np.linalg.norm(mid_sh - mid_hip, axis=1)
    frame_ok = (scale > 0.02) & valid.any(axis=1)
    scale_safe = np.where(scale > 0.02, scale, 1.0)
    norm_xy = (pts_img - mid_hip[:, None, :]) / scale_safe[:, None, None]
    norm_xy[~frame_ok] = 0.0

    return {"pts_img": pts_img.astype(np.float32), "norm_xy": norm_xy.astype(np.float32),
            "valid": valid, "conf_used": conf_used, "frame_ok": frame_ok,
            "mid_hip": mid_hip.astype(np.float32), "mid_shoulder": mid_sh.astype(np.float32),
            "torso_scale": scale.astype(np.float32), "observed": obs}


def _angle(a, b, c, ok, eps=1e-8):
    """Angle at b between a-b and c-b, divided by pi; 0 where the involved points are not observed."""
    v1 = a - b
    v2 = c - b
    denom = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + eps
    cos = np.clip((v1 * v2).sum(-1) / denom, -1.0, 1.0)
    return np.where(ok, np.arccos(cos) / np.pi, 0.0).astype(np.float32)


def video_to_frame_features(xy_px, conf, width, height, fps_eff):
    """Per-frame feature matrix (T, FEATURE_DIM) for ONE video (see feature list above)."""
    xy_px = np.asarray(xy_px, dtype=np.float32)
    T = len(xy_px)
    feats = np.zeros((T, FEATURE_DIM), dtype=np.float32)
    if T == 0:
        return feats
    L = prepare_landmarks(xy_px, conf, width, height)
    pts, norm, valid = L["pts_img"], L["norm_xy"], L["valid"]
    col = 0

    # 1) normalized skeleton (34) + 2) confidence (17)
    feats[:, col:col + 34] = norm.reshape(T, 34); col += 34
    feats[:, col:col + 17] = L["conf_used"];       col += 17

    # 3) joint angles (6), only when all three points are observed
    for name, a, b, c in ANGLE_JOBS:
        ok = valid[:, a] & valid[:, b] & valid[:, c]
        feats[:, col] = _angle(norm[:, a], norm[:, b], norm[:, c], ok)
        col += 1

    # 4) torso angle from vertical, measured in the image plane
    d = L["mid_shoulder"] - L["mid_hip"]                      # y grows downward in images
    torso_ang = np.arctan2(np.abs(d[:, 0]), -d[:, 1]) / np.pi
    feats[:, col] = np.where(L["frame_ok"], torso_ang, 0.0); col += 1

    # 5) motion: per-second velocities in image-normalized coordinates
    vel_all = np.diff(pts, axis=0, prepend=pts[:1]) * float(fps_eff)                # (T, 17, 2)
    vel_hip = np.diff(L["mid_hip"], axis=0, prepend=L["mid_hip"][:1]) * float(fps_eff)
    vel_sh = np.diff(L["mid_shoulder"], axis=0, prepend=L["mid_shoulder"][:1]) * float(fps_eff)
    speed = np.linalg.norm(vel_all, axis=-1).mean(axis=1)
    feats[:, col:col + 4] = np.column_stack([vel_hip, vel_sh]).clip(-VELOCITY_CLIP, VELOCITY_CLIP); col += 4
    feats[:, col] = np.clip(speed, 0.0, VELOCITY_CLIP); col += 1

    # 6) skeleton bounding-box aspect ratio (wide body = lying)
    w = np.ptp(norm[..., 0], axis=1)
    h = np.ptp(norm[..., 1], axis=1)
    feats[:, col] = np.clip(w / (h + 1e-6), 0.0, 3.0) / 3.0; col += 1

    # 7) visibility ratio + 8) real-frame marker
    feats[:, col] = valid.mean(axis=1); col += 1
    feats[:, col] = 1.0;                col += 1
    assert col == FEATURE_DIM

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(feats, -50.0, 50.0).astype(np.float32)


def window_starts(T):
    """Sliding-window start indices for a clip with T frames.
    - T < WINDOW          -> [-1] (single left zero-padded window, handled by make_window)
    - otherwise           -> starts every STRIDE frames + a final window aligned to the clip end
    - more than MAX_WINDOWS_PER_VIDEO -> evenly spaced subset (first and last kept)."""
    if T <= 0:
        return []
    if T < WINDOW:
        return [-1]
    starts = list(range(0, T - WINDOW + 1, STRIDE))
    if starts[-1] != T - WINDOW:
        starts.append(T - WINDOW)
    if len(starts) > MAX_WINDOWS_PER_VIDEO:
        keep = np.unique(np.linspace(0, len(starts) - 1, MAX_WINDOWS_PER_VIDEO).round().astype(int))
        starts = [starts[i] for i in keep]
    return starts


def make_window(feats, start):
    """(WINDOW, FEATURE_DIM) float32 window. start < 0 -> left zero-pad the clip (short clip).
    is_real_frame (last feature) = 1 on real frames and 0 on padded frames."""
    out = np.zeros((WINDOW, FEATURE_DIM), dtype=np.float32)
    if start < 0:
        take = min(len(feats), WINDOW)
        out[WINDOW - take:] = feats[-take:]
        out[WINDOW - take:, -1] = 1.0
    else:
        out[:] = feats[start:start + WINDOW]
    return out


def extract_video(video_path, model, device="0"):
    """Primary-person keypoints for every sampled frame (NaN / 0 where nobody is detected)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not (0 < fps < 240):
        fps = 30.0
    step = max(1, int(round(fps / TARGET_FPS))) if fps > TARGET_FPS else 1
    fps_eff = fps / step

    xs, cs, buf = [], [], []
    width = height = 0
    frame_i = 0

    def flush():
        if not buf:
            return
        results = model.predict(buf, imgsz=IMGSZ, conf=POSE_CONF, iou=0.7, max_det=MAX_DET,
                                verbose=False, device=device)
        for r in results:
            xy = np.full((17, 2), np.nan, dtype=np.float32)
            cf = np.zeros(17, dtype=np.float32)
            person = extract_primary_person(r)
            if person is not None:
                xy, cf = person
            xs.append(xy)
            cs.append(cf)
        buf.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % step == 0:
            if height == 0:
                height, width = frame.shape[:2]
            buf.append(frame)
            if len(buf) >= POSE_CHUNK:
                flush()
        frame_i += 1
    flush()
    cap.release()
    if not xs or width == 0:
        raise RuntimeError("no frames decoded")
    xy = np.stack(xs).astype(np.float32)
    conf = np.stack(cs).astype(np.float16).astype(np.float32)   # float16 round trip, as in training
    return xy, conf, width, height, fps_eff


def video_features(video_path, model, device="0"):
    xy, conf, width, height, fps_eff = extract_video(video_path, model, device)
    return video_to_frame_features(xy, conf, width, height, fps_eff)
