# CENG313 – MABe Challenge

## Project
Social Action Recognition in Mice

## Competition
https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/overview

## Group
GROUP19

## Members
- Efe Zeybek – 24118080089  GitHub username: EfeZeybek05
- Aytuğ Güler – 24118080077 GitHub username: aytug-guler

## Assignment 1
Assignment 1 focuses on exploratory data analysis (EDA) and the development of baseline models for mouse social behavior recognition using the MABe Challenge dataset.

### Dataset and Exploratory Analysis

The dataset contains 8,789 training videos with tracking data and associated metadata. Behavior annotation files are available for 847 videos.

The EDA investigates missing values, laboratory distributions, video durations, frame rates, behavior frequencies, and mouse movement patterns.

### Baseline Classification Task

For Assignment 1, we selected a focused binary classification task: detecting **mouse 1 → mouse 2 sniffbody behavior** at the frame level.

We selected 60 eligible videos from the `CalMS21_task1` dataset and divided them into independent video-level splits:

| Split        | Videos | Valid Frames |
|--------------|-------:|-------------:|
| Training     |   42   |    242,132   |
| Validation   |   9    |    41,451    |
| Test         |   9    |    54,192    |

Seven tracking-based features were extracted, including inter-mouse distances, movement speeds, and changes in relative distance. Invalid tracking coordinates and incomplete feature rows were excluded.

### Baseline Models

We evaluated two models:

- **Dummy Classifier:** A majority-class baseline.
- **Random Forest:** A classification model using 80 estimators, maximum depth 12, minimum leaf size 20, and balanced subsample class weights.

The classification threshold was optimized using the validation set only. The independent test set was reserved for final evaluation.

### Results

| Metric | Random Forest |
|---|---:|
| Validation F1-score (threshold 0.5) | 0.4793 |
| Optimized validation F1-score | 0.4883 |
| Selected threshold | 0.5896 |
| Test accuracy | 0.7918 |
| Test precision | 0.3707 |
| Test recall | 0.7520 |
| Test F1-score | 0.4966 |
| Test average precision | 0.4403 |

The model detects a substantial proportion of positive sniffbody frames, although false-positive predictions remain a limitation.

**Note:** These results represent a focused binary classification baseline, not an official Kaggle competition score.

### Repository structure

    GROUP19_CENG313/
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    ├── assignment1_eda_baseline.ipynb
    ├── assignment2_solution.ipynb
    ├── src/
    │   ├── __init__.py
    │   ├── data.py
    │   ├── models.py
    │   └── utils.py
    ├── data/             local competition input
    └── submissions/      official score evidence

### Run Assignment 1 locally

1. Accept the competition rules and download the data from the [competition Data tab](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data).
2. Extract it to data/ so train.csv, test.csv, train_tracking/ and train_annotation/ are immediately under data/. Alternatively, set MABE_DATA_DIR to the extracted directory before launching Jupyter.
3. In a Python 3.12 environment, run the following from the project folder.

       python -m pip install -r requirements.txt
       python -m jupyter lab

4. Open assignment1_eda_baseline.ipynb and select Restart Kernel and Run All Cells. The checked-in notebook includes the original saved EDA, plots and model results. New summary cells populate on execution.

### Run in Colab

1. Accept the [MABe competition rules](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/rules) with the Kaggle account that owns your API token.
2. Upload the local `assignment1_eda_baseline.ipynb` to a fresh Colab CPU runtime. Under Secrets (the key icon), add `KAGGLE_API_TOKEN` and enable notebook access.
3. Select **Runtime → Run all**. The notebook installs the required libraries, downloads and locates the official competition data using KaggleHub, and loads the embedded `src/` snapshot. Allow space for the download and extraction.
4. The EDA, plots, 42/9/9 split and sniffbody evaluation run automatically.

### Run on Kaggle

1. Import the same local `assignment1_eda_baseline.ipynb` as a Kaggle notebook.
2. Under **Add Input**, attach the official [MABe competition data](https://www.kaggle.com/competitions/MABe-mouse-behavior-detection/data).
3. Set **Accelerator** to **None** (CPU) and **Internet** to **Off**.
4. Use **Save Version → Save & Run All** and check that the run finishes. Inspect the EDA and evaluation in the saved notebook, and find `submission.csv` under **Output**. It is written to `/kaggle/working/submission.csv`.

### Competition model extension

The extension reuses the Assignment 1 Random Forest settings and the distance and motion feature ideas. Averaging available keypoints gives a per-mouse center across different laboratory tracking configurations. One binary forest per action trains on real annotation intervals and sampled frames within the labeling scope listed in `train.csv`. Sampling is capped per video, pair, action and class to limit CPU and memory use.

For each video, `test.csv` defines eligible mouse IDs and actions through `behaviors_labeled`. The pipeline intersects that scope with tracking coverage and merges consecutive predicted frames into half-open intervals. It validates the header against the provided sample and checks allowed triples, tracking coverage, interval validity and row IDs before reporting the CSV. The public input exposes a preview test set. The hidden set is provided by Kaggle during official scoring.

Set `RUN_EXTENSION_VALIDATION = True` in the setup cell to run the optional video-level holdout and per-action frame F1 evaluation. This adds a separate training pass. Set `RUN_SUBMISSION = True` in Colab or locally to exercise the CSV path against the public test input. The historical sniffbody test F1 of 0.4966 belongs to the original experiment. The extended model achieved an official Kaggle Public Score of **0.19871** and Private Score of **0.18551** through a successful late submission.

The notebook embeds exact copies of `src/__init__.py`, `src/data.py`, `src/models.py` and `src/utils.py`. Keep the setup cell's `MODULE_SOURCES` snapshot synchronized when updating these files.

### Limitations and Future Work

The historical baseline considers one directed social behavior and does not cover the full multi-behavior Kaggle prediction task. The frame-level samples are also temporally correlated within each video.

Assignment 2 uses independent video partitions to extend the competition-wide baseline.

## Assignment 2 – Improved Solution

The analysis establishes the annotated data coverage and laboratory-level video partitions for multi-behavior learning.

### Data preparation

Only videos with both tracking and annotation files are eligible for supervised learning. Entire videos are partitioned within each laboratory into training, calibration and independent evaluation sets using a fixed random seed (42). Laboratories with few eligible videos may not contribute to all three sets. The use of independent videos prevents frames from the same recording from appearing in different sets. Counts by laboratory and declared behavior describe the coverage of the training data.

The supervised dataset contains 847 annotated videos
covering 37 behavior categories.

| Split | Videos |
|---|---:|
| Training | 511 |
| Calibration | 168 |
| Evaluation | 168 |
| Total | 847 |

CalMS21_supplemental is the largest annotated source,
with 297 videos. The distribution of available annotations
differs across laboratories and behavior categories.

### Feature engineering

The five centroid-based competition features are expanded to 35 features, including anatomical distances, relative velocity, acceleration, body orientation and trailing movement statistics over 0.25 and 1 second. Spatial measurements are normalized using the recording metadata. Missing anatomical landmarks remain missing rather than being interpreted as zero distances.

Feature extraction was examined on video 705948978, containing four tracked mice and 18,011 frames for the selected mouse pair.

The nose-to-neck distance had 86.25% missing values in this example. Missing landmark measurements vary across body parts, and unusually high speed and acceleration values indicate limitations in tracking quality. These observations describe the selected example, not the entire dataset.

### Model training

Two classification approaches were trained using the same
sampled training data: Random Forest with five baseline
features and Histogram Gradient Boosting with 35 extended
features.

| Model | Features | Classifiers |
|---|---:|---:|
| Random Forest | 5 | 37 |
| Histogram Gradient Boosting | 35 | 37 |

The training data was collected from 511 annotated videos.

| Training samples | Count |
|---|---:|
| Positive | 229,085 |
| Negative | 402,327 |
| Total | 631,412 |

Both approaches use class balancing to address the unequal
distribution of positive and negative samples.

Feature collection and model training took approximately
9.69 minutes on the Kaggle CPU runtime.

### Model calibration

The enhanced model was calibrated using 168 videos
that were excluded from model training.

Action-specific probability thresholds and minimum event
durations were selected using the calibration set.
Calibration settings were obtained for 34 behavior categories.
Actions without positive calibration support use a default
threshold of 0.5 and no minimum duration filter.

### Independent evaluation

Both models were evaluated on 168 independent videos
that were not used for training or calibration.

| Model | Local Macro Frame F1 |
|---|---:|
| Random Forest | 0.242186 |
| Histogram Gradient Boosting | 0.383037 |

The enhanced model improved the local macro F1-score
by approximately 58.16%, with an absolute increase
of 0.140851.

The enhanced model achieved higher average F1-scores
across all 19 evaluated laboratories.

The largest action-level improvement was observed for
shepherd behavior (+0.3106), while intromit showed
the largest decrease (-0.0622).

Performance remains limited by rare behavior categories,
class imbalance, and differences in laboratory tracking
configurations.

The complete training, calibration, and evaluation
experiment took approximately 13.5 minutes on Kaggle.

These local evaluation results are distinct from the
official Kaggle competition scores.

### Final model and submission

Following independent evaluation, the enhanced model
was retrained using samples from all three video partitions,
covering 847 annotated training videos.

Action-specific calibration settings were retained
for final inference.

The public preview test video produced 1,281 predicted
behavior intervals across seven behavior categories.

The generated submission.csv was validated according
to the competition's required format and interval constraints.

### Environment and execution

The Assignment 2 notebook supports Kaggle, Google Colab and local Jupyter. The official MABe dataset is the input. On Kaggle, the competition data is attached to a CPU runtime (Accelerator: None, Internet: Off). In Colab, the dataset is downloaded with the `KAGGLE_API_TOKEN` secret or located through `MABE_DATA_DIR`. Local execution uses the packages in `requirements.txt` and the data directory.

The source modules embedded in the notebook match the accompanying `src/` files.

### Results

| Assignment   | Public Score | Private Score |
|--------------|-------------:|--------------:|
| Assignment 1 |      0.19871 |       0.18551 |
| Assignment 2 |      0.31493 |       0.28425 |
| Improvement  |       58.49% |        53.23% |

Both assignments were successfully evaluated by Kaggle.

Kaggle notebook:
https://www.kaggle.com/code/zeybekefe/group19-assignment2.

## Progress Log
- 2026-10-11: Created the GitHub repository and initialized the project.
- 2026-11-07: Set up Google Colab and downloaded the MABe dataset.
- 2026-11-07: Inspected 8,789 training records and 38 metadata columns.
- 2026-11-07: Identified 8,789 training tracking files and 847 annotation files.
- 2026-11-07: Completed missing-value analysis of 38 metadata columns.
- 2026-11-07: Analyzed the distribution of 8,789 training videos across 21 laboratories.
- 2026-11-07: Found that MABe22_keypoints and MABe22_movies account for approximately 90.2% of training videos.
- 2026-11-07: Examined video durations and frame rates, identifying 404 recordings longer than 600 seconds and 43 recordings above 60 FPS.
- 2026-11-07: Added EDA visualizations and interpretations to the assignment notebook.
- 2026-11-08: Inspected tracking coordinates and behavior annotation intervals.
- 2026-11-08: Analyzed 83,620 annotated behavior events across 37 behavior categories.
- 2026-11-08: Identified substantial class imbalance, with sniff accounting for approximately 45.2% of annotated events.
- 2026-11-08: Explored mouse tracking data and visualized movement trajectories.
- 2026-11-08: Calculated inter-mouse distances and compared tracking measurements with a labeled chase event.
- 2026-11-08: Analyzed annotation coverage across 21 data sources, identifying two large sources without training annotation files.
- 2026-11-08: Completed the initial EDA stage of Assignment 1.
- 2026-11-08: Selected 60 CalMS21_task1 videos for directed sniffbody detection and created a 42/9/9 video-level split.
- 2026-11-08: Implemented frame-level labels, tracking-coordinate cleaning, and seven motion-related features.
- 2026-11-08: Trained Dummy and Random Forest baselines on 242,132 valid training frames.
- 2026-11-08: Random Forest achieved 0.4793 validation F1-score and 0.3976 average precision.
- 2026-11-08: Compared Dummy and Random Forest baselines using validation metrics and precision-recall analysis.
- 2026-11-08: Optimized the Random Forest decision threshold to 0.5896, achieving a validation F1-score of 0.4883.
- 2026-11-08: Analyzed feature importance and found that spatial distance features accounted for approximately 92.75% of impurity-based importance.
- 2026-11-08: Evaluated the fixed Random Forest on 9 independent test videos (54,192 valid frames), achieving F1-score 0.4966 and average precision 0.4403.
- 2026-11-08: Refactored reusable data processing and baseline model functions into src/data.py and src/models.py.
- 2026-11-08: Integrated GitHub modules into Google Colab and successfully reproduced the original training, validation, and independent test results.
- 2026-11-13: Added offline Kaggle execution and automatic Colab setup to the original Assignment 1 notebook.
- 2026-11-13: Replaced the annotation-prior submission with supervised action models shared with Assignment 1 and added held-out behavior evaluation.
- 2026-11-13: Successfully submitted Assignment 1 to Kaggle as a late submission, achieving a Public Score of 0.19871 and Private Score of 0.18551.
- 2026-12-26: Started Assignment 2 using the Assignment 1 baseline.
- 2026-12-26: Analyzed the coverage of 847 annotated videos and 37 behavior categories.
- 2026-12-26: Created laboratory-based training, calibration, and evaluation splits containing 511, 168, and 168 videos, respectively.
- 2026-12-26: Verified data preparation and split distributions in Kaggle.
- 2026-12-26: Expanded the baseline representation from 5 to 35 features.
- 2026-12-26: Added anatomical distances, relative motion, acceleration, and orientation features.
- 2026-12-26: Calculated temporal movement statistics over 0.25-second and 1-second windows.
- 2026-12-26: Analyzed feature availability and missing values using a four-mouse recording.
- 2026-12-26: Verified feature extraction and visualizations in Kaggle.
- 2026-12-26: Collected 631,412 training samples from 511 annotated videos.
- 2026-12-26: Trained 37 Random Forest classifiers using five baseline features.
- 2026-12-26: Trained 37 Histogram Gradient Boosting classifiers using 35 extended features.
- 2026-12-26: Analyzed positive and negative training sample distributions across all behavior categories.
- 2026-12-26: Calibrated action-specific probability thresholds and minimum event durations using 168 videos.
- 2026-12-26: Evaluated both models on 168 independent videos.
- 2026-12-26: Achieved local macro frame F1-scores of 0.242186 with Random Forest and 0.383037 with Histogram Gradient Boosting.
- 2026-12-26: Observed a relative F1 improvement of approximately 58.16%.
- 2026-12-26: Compared model performance across behavior categories and 19 laboratories.
- 2026-12-27: Verified the final enhanced model on the official competition dataset.
- 2026-12-27: Generated and validated submission.csv containing 1,281 predicted intervals for the public preview video.
- 2026-12-27: Successfully submitted Assignment 2 to Kaggle, achieving a Public Score of 0.31493 and Private Score of 0.28425.
- 2026-12-27: Documented the final model improvements and official competition results.
## Kaggle submission status

The Assignment 1 notebook was successfully submitted to the **MABe Challenge – Social Action Recognition in Mice** as a late submission.


| Submission             | Public Score | Private Score | Status                     |
|------------------------|-------------:|--------------:|----------------------------|
| Group19(2) - Version 2 |      0.19871 |       0.18551 | Succeeded (after deadline) |


The submitted notebook performs exploratory data analysis, trains baseline models, and generates `submission.csv` using the competition's required format.

These scores are official Kaggle competition results and are distinct from the local binary `sniffbody` Random Forest test F1-score of approximately 0.4966.

Evidence: `submissions/kaggle_score_assignment1.png`.

Course requirements are documented in the [official CENG313 project guide](https://github.com/ceng313-2026/.github/blob/main/profile/README.md).

The Assignment 1 notebook embeds src/utils.py, src/data.py and src/models.py in that order, omitting relative imports because the cells share one namespace. Keep the embedded code in sync when changing the modules.

### Assignment 2 submission

| Submission                      | Public Score | Private Score |           Status           |
|---------------------------------|-------------:|--------------:|----------------------------|
| GROUP19 Assignment2 - Version 2 | 0.31493      | 0.28425       | Succeeded (after deadline) |

Evidence: [Assignment 2 score screenshot](submissions/kaggle_score_assignment2.png).