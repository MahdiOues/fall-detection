
# Dataset Documentation

## 1. Dataset Source

This project uses the Le2i / ImViA Fall Detection Dataset.

The dataset contains videos recorded in different environments:

- Coffee room
- Home
- Office
- Lecture room

Some environments have annotations, while others do not.

Home_02 is reserved for final testing and must not be used during training or validation.

## 2. Local Directory Structure

The dataset is stored locally and is not uploaded to GitHub.

Organize it as follows:

```text
data/
│
├── raw/
│   ├── Coffee_room/
│   ├── Home/
│   ├── Office/
│   └── Lecture_room/
│
├── processed/
│   └── keypoints/
│
├── splits.json
└── README.md
```

The exact folder and video names should follow the downloaded dataset.

## 3. Dataset Handling Rules

1. Keep the original videos unchanged.
2. Do not upload the raw dataset to GitHub.
3. Split the dataset by video, never by individual frames.
4. Keep Home_02 exclusively for final testing.
5. Use the same dataset split for both GRU and TCN experiments.
6. Record any missing, corrupted, or unusable videos.

## 4. Dataset Splits

The dataset is divided into:

- Training set: used to train the models.
- Validation set: used for model selection and threshold tuning.
- Test set: used for final evaluation.

Home_02 is reserved for testing.

The exact video assignments are recorded in `splits.json`.

## 5. Keypoint Data

Pose estimation produces 17 body keypoints per person.

Each keypoint contains:

- X coordinate
- Y coordinate
- Confidence score

The expected keypoint structure is:

```text
[frames, 17, 3]
```

Keypoints are organized by video and tracked person ID.

Processed keypoints should be saved locally and should not be uploaded to GitHub if the files are large.

## 6. Annotations

Use the available dataset annotations to identify fall events.

Annotations should preserve the original video identifiers and the corresponding frame ranges.

Do not invent labels for videos without annotations.

## 7. Reproducibility

Both students must use:

- The same dataset version.
- The same train/validation/test split.
- The same annotation interpretation.
- The same keypoint extraction settings.

Any changes to the dataset or splits must be documented.
