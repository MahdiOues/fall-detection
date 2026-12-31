"""Video -> per-person window probabilities -> alerts."""
import json
from pathlib import Path

import numpy as np
import torch

from . import features
from .alerts import AlertLogic
from .gru_model import FallGRU
from .tcn_model import FallTCN
MAIN_PERSON = "main"


class Classifier:
    def __init__(self, model_dir, device="cpu", name="GRU"):
        model_dir = Path(model_dir)
        self.device, self.name = device, name
        self.mean = np.load(model_dir / "feature_mean.npy").astype(np.float32)
        self.std = np.load(model_dir / "feature_std.npy").astype(np.float32)
        self.config = json.loads((model_dir / "alert_config.json").read_text())
        if name == "TCN":
            self.model = FallTCN()
            weights = "tcn_best.pt"
            tcn = json.loads((model_dir / "tcn_threshold.json").read_text())
            self.config["threshold"] = tcn["threshold"]
        else:
            self.model = FallGRU(features.FEATURE_DIM, hidden_dim=96, num_layers=2, dropout=0.2)
            weights = "gru_best.pt"
        ckpt = torch.load(model_dir / weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
    @torch.no_grad()
    def predict(self, windows):
        x = windows.astype(np.float32)
        mask = (x[..., -1] > 0.5).astype(np.float32)          # from raw values
        x = (x - self.mean) / self.std
        logits = self.model(torch.from_numpy(x).to(self.device),
                            torch.from_numpy(mask).to(self.device))
        return torch.sigmoid(logits).cpu().numpy()


def dense_starts(n_frames):
    """A window every STRIDE frames plus one aligned to the end; -1 = padded short clip."""
    if n_frames < features.WINDOW:
        return [-1]
    starts = list(range(0, n_frames - features.WINDOW + 1, features.STRIDE))
    if starts[-1] != n_frames - features.WINDOW:
        starts.append(n_frames - features.WINDOW)
    return starts


def score(frame_features, classifier, fps_eff, offset_s=0.0):
    """Window end times (seconds) and fall probabilities for one person."""
    starts = dense_starts(len(frame_features))
    # float16 round trip, as in the training arrays
    batch = np.stack([features.make_window(frame_features, s) for s in starts]).astype(np.float16)
    ends = [len(frame_features) - 1 if s < 0 else s + features.WINDOW - 1 for s in starts]
    times = [offset_s + e / fps_eff for e in ends]
    return np.array(times), classifier.predict(batch)


def find_alerts(times, probs, threshold, k, cooldown_s):
    # a clip with fewer than k windows needs all of its windows
    logic = AlertLogic(threshold=threshold, k=min(k, len(probs)), cooldown_s=cooldown_s)
    return [float(t) for t, p in zip(times, probs) if logic.update(float(p), float(t))]


def sampling(fps):
    """Frame step and effective FPS, as in training."""
    if not (0 < fps < 240):
        fps = 30.0
    step = max(1, int(round(fps / features.TARGET_FPS))) if fps > features.TARGET_FPS else 1
    return step, fps / step, fps


def main_person_scores(video_path, pose_model, classifier, device):
    """Same input as training: the most confident person in each frame."""
    xy, conf, width, height, fps_eff = features.extract_video(video_path, pose_model, device)
    feats = features.video_to_frame_features(xy, conf, width, height, fps_eff)
    return {MAIN_PERSON: score(feats, classifier, fps_eff)}


def track_sequence(tracking, track_id):
    """Keypoints of one ID over its sampled frames; frames without the ID stay NaN / 0."""
    step, fps_eff, fps = sampling(tracking.fps)
    rows, keypoints, confidences = tracking.history(track_id)
    by_frame = {int(f) - 1: i for i, f in enumerate(rows.frame)}     # 0-based video frame
    sampled = [f for f in range(min(by_frame), max(by_frame) + 1) if f % step == 0]
    xy = np.full((len(sampled), 17, 2), np.nan, dtype=np.float32)
    conf = np.zeros((len(sampled), 17), dtype=np.float32)
    for n, frame in enumerate(sampled):
        if frame in by_frame:
            xy[n] = keypoints[by_frame[frame]]
            conf[n] = confidences[by_frame[frame]].astype(np.float16)
    offset_s = sampled[0] / fps if sampled else 0.0
    return xy, conf, fps_eff, offset_s


def per_track_scores(tracking, classifier):
    scores = {}
    for track_id in tracking.track_ids():
        xy, conf, fps_eff, offset_s = track_sequence(tracking, track_id)
        if len(xy) == 0:
            continue
        feats = features.video_to_frame_features(xy, conf, tracking.width, tracking.height, fps_eff)
        scores[track_id] = score(feats, classifier, fps_eff, offset_s)
    return scores
