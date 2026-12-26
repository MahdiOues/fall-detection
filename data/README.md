
# Dataset Documentation

## 1. Dataset

We use the Le2i / ImViA Fall Detection Dataset.

The dataset contains videos recorded in different environments:
- Coffee room
- Home
- Office
- Lecture room

Some environments contain annotations, while others do not.

Home_02 is reserved for final testing.

## 2. Dataset Environment

The original dataset is accessed through Kaggle.

Both students use their own Kaggle notebooks and work independently.

The original videos do not need to be downloaded to personal computers.

## 3. Shared Dataset Rules

Both students must use:

- The same dataset version.
- The same video identifiers.
- The same train/validation/test split.
- The same annotation interpretation.
- The same keypoint extraction settings.

Dataset splitting must be performed by video, never by frame.

Home_02 must remain excluded from training and validation.

## 4. Kaggle Workflow

Each student:

1. Adds the agreed Kaggle dataset as notebook input.
2. Inspects the available videos and annotations.
3. Uses the shared dataset split.
4. Runs pose estimation and keypoint extraction.
5. Saves processed outputs as Kaggle notebook outputs.
6. Exports the necessary artifacts for the project.

Student A uses the extracted keypoints for the rule-based baseline and GRU model.

Student B uses the extracted keypoints for the TCN model and tracking experiments.

Each student performs their own extraction using the shared implementation and configuration.

## 5. Local Directory Structure

The following structure describes the project's logical data organization:

```text
data/
├── raw/                 # Original dataset (not committed)
├── processed/
│   └── keypoints/       # Extracted keypoints (not committed)
├── splits.json          # Shared video assignments
└── README.md
```

The raw and processed directories are local/Kaggle working directories.
They are not uploaded to GitHub.

## 6. Dataset Splits

The split assignments are maintained in `splits.json`.

- Training: model training.
- Validation: model selection and threshold tuning.
- Testing: final evaluation.

Both students must use identical assignments.

## 7. Reproducibility

Record the following for every experiment:

- Dataset version.
- Split version.
- Pose model and version.
- Pose extraction settings.
- Keypoint normalization method.
- Sequence duration.
- Model configuration.
- Random seed.

Do not silently change shared preprocessing settings.
