"""Drawing the annotated output video."""
import sys
from pathlib import Path

import cv2

GREEN, RED = (80, 200, 80), (40, 40, 230)
BANNER_SECONDS = 3.0


def open_writer(folder, fps, size):
    """H.264 through Windows Media Foundation (fast); WebM/VP8 elsewhere (slow)."""
    if sys.platform == "win32":
        path = Path(folder) / "annotated.mp4"
        writer = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
        if writer.isOpened():
            return writer, path, "video/mp4"
    path = Path(folder) / "annotated.webm"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("This OpenCV build cannot write a browser-playable video.")
    return writer, path, "video/webm"


def annotate_video(video_path, output_folder, tracking, alerts, main_person):
    """Write a video with boxes and IDs; alerts = {person: [alert times in seconds]}.
    Returns (path, mime type)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = tracking.fps if 0 < tracking.fps < 240 else 30.0
    width, height = tracking.width, tracking.height
    scale = min(1.0, 960 / max(width, height))
    size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
    writer, output_path, mime = open_writer(output_folder, fps, size)

    boxes = {f: g for f, g in tracking.detections.groupby("frame")}
    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_number += 1
        now = (frame_number - 1) / fps
        active = {p for p, times in alerts.items()
                  if any(t <= now <= t + BANNER_SECONDS for t in times)}
        frame = cv2.resize(frame, size)
        for row in (boxes[frame_number].itertuples() if frame_number in boxes else []):
            if row.track_id < 0:
                continue
            color = RED if row.track_id in active else GREEN
            p1 = (int(row.x1 * scale), int(row.y1 * scale))
            p2 = (int(row.x2 * scale), int(row.y2 * scale))
            cv2.rectangle(frame, p1, p2, color, 2)
            cv2.putText(frame, f"ID {row.track_id}", (p1[0], max(18, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if active:
            label = "FALL DETECTED" if main_person else \
                "FALL: ID " + ", ".join(str(p) for p in sorted(active))
            cv2.putText(frame, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, RED, 3)
        writer.write(frame)
    cap.release()
    writer.release()
    return output_path, mime
