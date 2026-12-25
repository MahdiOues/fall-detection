
# Technical Interface — Fall Detection & Tracking

## 1. Project Overview

This document defines the shared technical interface between Student A and Student B (Mahdi).

The system detects falls using human pose estimation, multi-object tracking and temporal deep learning.

Both students must follow the same data formats, preprocessing conventions and evaluation protocol.

## 2. System Architecture

The processing pipeline is:

1. Video input
2. YOLO pose estimation
3. Multi-person tracking
4. Keypoint extraction per track ID
5. Keypoint preprocessing and normalization
6. Temporal classification (GRU / TCN)
7. Fall probability per person
8. Alert generation

## 3. Pose Estimation Interface

**Model:**
- Primary: YOLO26n-pose
- Comparison: YOLO11n-pose

**Keypoint format:**

Each person has 17 body keypoints.

Each keypoint contains:

- X: horizontal coordinate
- Y: vertical coordinate
- Confidence: keypoint detection confidence

The keypoint array for one tracked person has the shape:

    [frames, 17, 3]

The 17 keypoints follow the COCO human pose convention.

Coordinates must use the same convention throughout the project. The normalization procedure must be documented and shared.

## 4. Tracking Interface

**Responsible: Student B (Mahdi)**

Primary tracker: ByteTrack

Comparison tracker: BoT-SORT

Each detected person must receive a tracking ID.

For every track ID, the system maintains:

- Tracking ID
- Keypoint history
- Fall prediction history
- Current alert state

Keypoint histories must remain separate for different people.

The tracker must handle multiple people in the same video.

## 5. Dataset and Annotation Interface

Dataset: Le2i / ImViA (Kaggle mirror).

The dataset is divided by video, never by individual frames.

Test video: Home_02 (held out).

Both students must use the same train, validation and test split.

Fall annotations contain:

- Video identifier
- Fall start frame
- Fall end frame

Each student's own recorded videos must also be annotated with fall start and end frames.

Video FPS must be read from the actual video metadata.

Time-based windows must be calculated using the corresponding video FPS.

## 6. Temporal Window Interface

Both models use approximately 2-second keypoint sequences.

Input format:

    [batch_size, sequence_length, 17, 3]

For the TCN, the implementation may reshape or transpose this input as required by the model architecture.

The final model input must preserve the same information and preprocessing conventions as the GRU.

Sequences are created independently for each track ID.

Windows must not combine keypoints from different people.

## 7. Model Interface

Two temporal models are evaluated:

| Model | Responsible student |
|---|---|
| GRU | Student A |
| TCN | Student B (Mahdi) |

Both models perform binary classification:

- 0: Normal activity
- 1: Fall

The inference interface must return a fall probability for each tracked person.

Expected conceptual output:

    {
        "track_id": 1,
        "fall_probability": 0.92
    }

The actual output format must be consistent between both models.

## 8. Fall Alert Interface

The application generates an alert when:

1. A person's fall probability exceeds the selected threshold.
2. The condition remains satisfied for the configured duration.

Threshold and alert duration must be selected using validation data.

Each track ID has an independent alert state.

## 9. Model Export and Local Inference

Student A exports the GRU model weights and normalization values.

Student B exports the TCN model weights and normalization values.

Both models must be usable locally without retraining.

The application must load:

- Model weights
- Model configuration
- Normalization parameters

Inference must support CPU execution.

## 10. Evaluation Interface

Both students must use the same evaluation implementation.

Metrics:

- Fall-level precision
- Fall-level recall
- Fall-level F1-score
- False alarms per minute
- Detection delay
- ID switches on own recordings
- Local inference FPS

Results must be saved as JSON files:

- results/rules.json
- results/gru.json
- results/tcn.json

The comparison notebook must use the saved metric files.

## 11. Responsibilities

### Student A
- Dataset download and annotation parsing
- Pose extraction implementation
- Feature engineering
- GRU training
- Rule-based baseline
- Shared evaluation implementation
- GRU model export

### Student B (Mahdi)
- Own video recording and annotation
- Tracking implementation
- TCN training
- Streamlit application
- Local inference integration
- Tracker and pose model comparisons
- Robustness testing
- Demo video

## 12. Shared Development Rules

1. Both students use the same dataset split.
2. Both students use the same keypoint format.
3. Both students use the same normalization conventions.
4. Both students use the same evaluation function.
5. Every model must produce a fall probability per track ID.
6. No train/test leakage between videos.
7. All major changes must be pushed to GitHub.
8. Both students must review each other's code.
