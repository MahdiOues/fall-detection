
from dataclasses import dataclass
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

COLUMNS = ["frame", "track_id", "confidence", "x1", "y1", "x2", "y2"]


def nested_keep(boxes, conf, threshold):
    """Indices to keep; drops a box almost entirely inside a higher-confidence one."""
    keep = []
    for i in np.argsort(-conf):
        nested = False
        for j in keep:
            w = max(0, min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0]))
            h = max(0, min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1]))
            area = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            if area > 0 and w * h / area >= threshold:
                nested = True
                break
        if not nested:
            keep.append(i)
    return sorted(keep)


@dataclass
class TrackingResult:
    detections: pd.DataFrame      # one row per detection; track_id -1 = not tracked
    keypoints: np.ndarray         # (N, 17, 2) pixels, same row order
    keypoint_conf: np.ndarray     # (N, 17)
    frame_status: pd.DataFrame    # frame, status, n_tracked
    fps: float
    width: int
    height: int

    def track_ids(self):
        return sorted(int(t) for t in self.detections.track_id.unique() if t >= 0)

    def history(self, track_id):
        rows = np.flatnonzero(self.detections.track_id.to_numpy() == track_id)
        return self.detections.iloc[rows], self.keypoints[rows], self.keypoint_conf[rows]

    def missing_frames(self, track_id):
        """Frames without this ID between its first and last appearance."""
        seen = set(self.history(track_id)[0].frame)
        return sorted(set(range(min(seen), max(seen) + 1)) - seen) if seen else []


class FallTracker:
    def __init__(self, weights="yolo11s-pose.pt", device=0, nested_threshold=None):
        self.model = YOLO(weights)
        self.device = device
        self.nested_threshold = nested_threshold      # None = filter off

    def process(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        rows, kpts, kconf, status = [], [], [], []
        results = self.model.track(
            source=str(video_path), stream=True, persist=False, tracker="bytetrack.yaml",
            imgsz=640, conf=0.25, iou=0.30, max_det=5, device=self.device, verbose=False)
        for frame, r in enumerate(results, start=1):
            n = 0 if r.boxes is None else len(r.boxes)
            if n == 0:
                status.append((frame, "no_track", 0))
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            tracked = r.boxes.id is not None
            ids = r.boxes.id.int().cpu().numpy() if tracked else np.full(n, -1)
            xy = r.keypoints.xy.cpu().numpy()
            kc = r.keypoints.conf.cpu().numpy()
            keep = range(n)
            if self.nested_threshold is not None:
                keep = nested_keep(boxes, conf, self.nested_threshold)
            for i in keep:
                rows.append((frame, int(ids[i]), float(conf[i]), *map(float, boxes[i])))
                kpts.append(xy[i])
                kconf.append(kc[i])
            status.append((frame, "tracked" if tracked else "untracked",
                           len(keep) if tracked else 0))

        return TrackingResult(
            pd.DataFrame(rows, columns=COLUMNS),
            np.array(kpts, dtype=np.float32).reshape(-1, 17, 2),
            np.array(kconf, dtype=np.float32).reshape(-1, 17),
            pd.DataFrame(status, columns=["frame", "status", "n_tracked"]),
            fps, width, height)
