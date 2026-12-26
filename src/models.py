
"""
Baseline models for CENG313 - MABe Challenge.

This module contains reusable functions for training
and evaluating frame-level binary behavior classifiers.
"""

import numpy as np
import pandas as pd

from collections import Counter, defaultdict
from pathlib import Path

from .data import TRACK_COLUMNS, annotation_events, interval_labels, pair_features, video_features
from .utils import SUBMISSION_COLUMNS, consecutive_intervals, parse_behaviors, save_submission

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)


def train_dummy_model(X_train, y_train):
    """Train a majority-class Dummy Classifier."""

    model = DummyClassifier(
        strategy="most_frequent"
    )

    model.fit(X_train, y_train)

    return model


def train_random_forest(X_train, y_train):
    """Train the Assignment 1 Random Forest baseline."""

    model = RandomForestClassifier(
        n_estimators=80,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X, y, threshold=0.5):
    """
    Evaluate a binary classifier at a fixed threshold.

    Returns evaluation metrics and predictions.
    """

    class_probabilities = model.predict_proba(X)
    positive = np.flatnonzero(model.classes_ == 1)
    probabilities = (
        class_probabilities[:, positive[0]] if positive.size else np.zeros(len(X))
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y, predictions, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y, probabilities
        ),
    }

    matrix = confusion_matrix(
        y, predictions, labels=[0, 1]
    )

    return {
        "metrics": metrics,
        "predictions": predictions,
        "probabilities": probabilities,
        "confusion_matrix": matrix,
    }


def find_best_threshold(y_true, probabilities):
    """
    Find the threshold maximizing validation F1-score.

    This function should only be used on validation data,
    never on the independent test set.
    """

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true, probabilities
        )
    )

    if len(thresholds) == 0:
        raise ValueError(
            "No valid decision thresholds found."
        )

    precision_t = precision[:-1]
    recall_t = recall[:-1]

    f1_values = (
        2 * precision_t * recall_t
        / (precision_t + recall_t + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    return {
        "threshold": best_threshold,
        "f1_score": float(f1_values[best_index]),
        "thresholds": thresholds,
        "f1_values": f1_values,
    }


def get_feature_importance(model, feature_names):
    """
    Return feature importance values in descending order.
    """

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    })

    return importance.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)


def annotated_videos(metadata, root):
    """Keep videos with both inputs needed for supervised learning."""
    records = []
    for row in metadata.itertuples(index=False):
        filename = f"{row.video_id}.parquet"
        if all((root / folder / row.lab_id / filename).is_file()
               for folder in ("train_tracking", "train_annotation")):
            records.append(row)
    return records


def split_behavior_videos(records):
    """Hold out approximately 20% of videos per lab, keeping singleton labs for training."""
    by_lab = defaultdict(list)
    for row in records:
        by_lab[row.lab_id].append(row)
    rng = np.random.default_rng(42)
    fit, heldout = [], []
    for rows in by_lab.values():
        rows.sort(key=lambda row: row.video_id)
        count = max(1, round(0.2 * len(rows))) if len(rows) > 1 else 0
        for index, position in enumerate(rng.permutation(len(rows))):
            (heldout if index < count else fit).append(rows[position])
    return fit, heldout


def read_video_mice(root, folder, row):
    path = root / folder / row.lab_id / f"{row.video_id}.parquet"
    tracking = pd.read_parquet(path, columns=TRACK_COLUMNS)
    return video_features(tracking, row.pix_per_cm_approx, row.frames_per_second)


def allowed_pairs(row, mice, actions):
    pairs = defaultdict(list)
    for agent, target, action in sorted(parse_behaviors(row.behaviors_labeled)):
        if action in actions and agent in mice and (target == "self" or target in mice):
            pairs[agent, target].append(action)
    return pairs


def train_behavior_models(records, root, actions):
    """Fit one forest per action using bounded positive/negative samples per video."""
    scopes = [
        {label for label in parse_behaviors(row.behaviors_labeled) if label[2] in actions}
        for row in records
    ]
    counts = Counter(label[2] for scope in scopes for label in scope)
    rng = np.random.default_rng(42)
    samples = defaultdict(list)
    for row, scope in zip(records, scopes):
        if not scope:
            continue
        mice = read_video_mice(root, "train_tracking", row)
        events = annotation_events(root / "train_annotation" / row.lab_id / f"{row.video_id}.parquet")
        for (agent, target), pair_actions in allowed_pairs(row, mice, actions).items():
            features = pair_features(mice, agent, target, row.frames_per_second)
            for action in pair_actions:
                labels = interval_labels(features.index.to_numpy(), events.get((agent, target, action), []))
                quota = max(4, min(400, 10000 // counts[action]))
                for positive in (False, True):
                    candidates = np.flatnonzero(labels == positive)
                    if len(candidates):
                        indices = rng.choice(candidates, min(quota, len(candidates)), replace=False)
                        samples[action].append(features.iloc[indices].assign(label=int(positive)))
    forests = {}
    for action, batches in samples.items():
        training = pd.concat(batches, ignore_index=True)
        if training["label"].nunique() == 2:
            forests[action] = train_random_forest(training.drop(columns="label"), training["label"])
    return forests


def predict_behaviors(row, mice, models):
    """Choose at most one action per pair and frame at a fixed 0.5 threshold."""
    events = []
    for (agent, target), actions in allowed_pairs(row, mice, models).items():
        features = pair_features(mice, agent, target, row.frames_per_second)
        if features.empty:
            continue
        probabilities = np.column_stack([models[action].predict_proba(features)[:, 1] for action in actions])
        winner = probabilities.argmax(axis=1)
        confident = probabilities.max(axis=1) >= 0.5
        frames = features.index.to_numpy()
        for index, action in enumerate(actions):
            events.extend(
                (agent, target, action, start, stop)
                for start, stop in consecutive_intervals(frames[confident & (winner == index)])
            )
    return events


def evaluate_behaviors(records, root, actions, models):
    """Micro frame F1 per action over observed frames in held-out labeled pairs."""
    counts = {action: np.zeros(3, dtype=np.int64) for action in sorted(actions)}
    for row in records:
        if not any(label[2] in actions for label in parse_behaviors(row.behaviors_labeled)):
            continue
        mice = read_video_mice(root, "train_tracking", row)
        truth = annotation_events(root / "train_annotation" / row.lab_id / f"{row.video_id}.parquet")
        predicted = defaultdict(list)
        for agent, target, action, start, stop in predict_behaviors(row, mice, models):
            predicted[agent, target, action].append((start, stop))
        for (agent, target), pair_actions in allowed_pairs(row, mice, actions).items():
            frames = pair_features(mice, agent, target, row.frames_per_second).index.to_numpy()
            for action in pair_actions:
                key = agent, target, action
                actual = interval_labels(frames, truth.get(key, []))
                result = interval_labels(frames, predicted[key])
                counts[action] += [(actual & result).sum(), actual.sum(), result.sum()]
    return pd.DataFrame([
        (action, action in models, actual, predicted, 2 * tp / (actual + predicted) if actual + predicted else np.nan)
        for action, (tp, actual, predicted) in counts.items()
    ], columns=["action", "trained", "positive_frames", "predicted_frames", "frame_f1"])


def generate_submission(root, output):
    """Train from public annotations, infer on attached test files, and validate CSV."""
    root, output = Path(root), Path(output)
    train, test = (pd.read_csv(root / name) for name in ("train.csv", "test.csv"))
    if test["video_id"].duplicated().any():
        raise ValueError("Duplicate test video IDs")
    if pd.read_csv(root / "sample_submission.csv", nrows=0).columns.tolist() != SUBMISSION_COLUMNS:
        raise ValueError("Unexpected competition CSV header")
    actions = {label[2] for value in test["behaviors_labeled"] for label in parse_behaviors(value)}
    forests = train_behavior_models(annotated_videos(train, root), root, actions)
    if not forests:
        raise RuntimeError("No requested action has both positive and negative annotated training frames.")
    print("Trained actions:", sorted(forests), "| No two-class training support:", sorted(actions - forests.keys()))
    events = []
    for row in test.itertuples(index=False):
        mice = read_video_mice(root, "test_tracking", row)
        allowed = parse_behaviors(row.behaviors_labeled)
        predictions = predict_behaviors(row, mice, forests)
        previous_stop = {}
        frame_sets = {}
        for agent, target, action, start, stop in sorted(predictions, key=lambda event: (event[0], event[1], event[3])):
            pair = agent, target
            if pair not in frame_sets:
                frame_sets[pair] = pair_features(mice, agent, target, row.frames_per_second).index.to_numpy()
            frames = frame_sets[pair]
            left, right = np.searchsorted(frames, [start, stop])
            if ((agent, target, action) not in allowed or not 0 <= start < stop
                    or right - left != stop - start or start < previous_stop.get(pair, 0)):
                raise ValueError(f"Invalid prediction for video {row.video_id}")
            previous_stop[pair] = stop
            events.append((int(row.video_id), agent, target, action, start, stop))
    output.parent.mkdir(parents=True, exist_ok=True)
    submission = save_submission(events, output)
    saved = pd.read_csv(output)
    if (saved.columns.tolist() != SUBMISSION_COLUMNS or saved.isna().any().any()
            or not np.array_equal(saved["row_id"], np.arange(len(saved)))
            or (len(saved) and not all(pd.api.types.is_integer_dtype(saved[column])
                                       for column in ("row_id", "video_id", "start_frame", "stop_frame")))):
        raise ValueError("Saved submission failed schema validation")
    print(f"Validated {len(saved):,} intervals for {saved.video_id.nunique()} of {len(test)} test videos.")
    return submission


# Assignment 2: comparable supervised experiments and calibrated interval inference.
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from .data import PAIR_FEATURES, SOLUTION_FEATURES, solution_video_features, solution_pair_features
from .utils import solution_prediction_grid, clean_short_runs, validate_solution_submission

SOLUTION_THRESHOLDS = np.array([.15, .25, .35, .45, .50, .55, .65, .75, .85, .95])
SOLUTION_MIN_SECONDS = (0., .10, .20)


def solution_split(records, seed=42):
    """Separate fit, calibration and untouched evaluation by video within each lab."""
    labs = defaultdict(list)
    for row in records:
        labs[row.lab_id].append(row)
    rng = np.random.default_rng(seed)
    fit, calibration, evaluation = [], [], []
    for lab in sorted(labs):
        rows = sorted(labs[lab], key=lambda r: r.video_id)
        rows = [rows[i] for i in rng.permutation(len(rows))]
        n = len(rows)
        n_eval = min(n-1, max(1, round(.2*n))) if n >= 2 else 0
        n_cal = min(n-n_eval-1, max(1, round(.2*n))) if n >= 3 else 0
        evaluation.extend(rows[:n_eval])
        calibration.extend(rows[n_eval:n_eval+n_cal])
        fit.extend(rows[n_eval+n_cal:])
    groups = [{(r.lab_id, r.video_id) for r in group} for group in (fit, calibration, evaluation)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    return fit, calibration, evaluation


def solution_video(root, folder, row):
    path = Path(root) / folder / row.lab_id / f"{row.video_id}.parquet"
    return solution_video_features(pd.read_parquet(path, columns=TRACK_COLUMNS),
                                  row.pix_per_cm_approx, row.frames_per_second)


def solution_action_set(records):
    return {a for row in records for _, _, a in parse_behaviors(row.behaviors_labeled)}


def solution_quotas(records, actions, budget=24000):
    counts = Counter(a for r in records for _, _, a in parse_behaviors(r.behaviors_labeled))
    return {a: min(500, max(4, budget // max(1, counts[a]))) for a in actions}


def solution_sample_pair(samples, features, actions, events, agent, target, quotas, rng):
    frames = features.index.to_numpy()
    if not len(frames):
        return
    matrix = features.to_numpy(dtype="float32")
    for action in actions:
        labels = interval_labels(frames, events.get((agent, target, action), []))
        for positive in (False, True):
            choices = np.flatnonzero(labels == positive)
            if len(choices):
                idx = rng.choice(choices, min(quotas[action], len(choices)), replace=False)
                samples[action].append((matrix[idx].copy(), np.full(len(idx), positive, dtype="uint8")))


def solution_training_samples(records, root, actions, quotas, seed=42):
    samples = defaultdict(list)
    rng = np.random.default_rng(seed)
    for index, row in enumerate(records, 1):
        if solution_action_set([row]) & actions:
            mice = solution_video(root, "train_tracking", row)
            events = annotation_events(Path(root) / "train_annotation" / row.lab_id / f"{row.video_id}.parquet")
            for (agent, target), pair_actions in allowed_pairs(row, mice, actions).items():
                features = solution_pair_features(mice, agent, target, row.frames_per_second)
                solution_sample_pair(samples, features, pair_actions, events, agent, target, quotas, rng)
        if index % 25 == 0 or index == len(records):
            print(f"Training features: {index}/{len(records)} videos", flush=True)
    return samples


def solution_fit(samples, kind, seed=42):
    """Same sampled rows for the old RF and new gradient-boosted trees."""
    models = {}
    for action, batches in sorted(samples.items()):
        X = np.concatenate([x for x, _ in batches])
        y = np.concatenate([y for _, y in batches])
        if np.unique(y).size < 2:
            continue
        if kind == "baseline":
            model = RandomForestClassifier(n_estimators=80, max_depth=12, min_samples_leaf=20,
                                          class_weight="balanced_subsample", random_state=seed, n_jobs=4)
            model.fit(X[:, :len(PAIR_FEATURES)], y)
        elif kind == "enhanced":
            model = HistGradientBoostingClassifier(max_iter=120, learning_rate=.08,
                      max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=1.,
                      early_stopping=False, random_state=seed)
            with threadpool_limits(limits=4):
                model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            raise ValueError(kind)
        models[action] = model
    print(f"{kind}: {len(models)} classifiers", flush=True)
    return models


def solution_probabilities(features, actions, models, kind, fps):
    frames = features.index.to_numpy()
    chosen, inverse = solution_prediction_grid(frames, fps)
    if not len(chosen):
        return np.zeros((0, len(actions)), dtype="float32")
    matrix = features.iloc[chosen].to_numpy(dtype="float32")
    if kind == "baseline":
        matrix = matrix[:, :len(PAIR_FEATURES)]
    probs = np.zeros((len(chosen), len(actions)), dtype="float32")
    with threadpool_limits(limits=4):
        for i, action in enumerate(actions):
            if action in models:
                probs[:, i] = models[action].predict_proba(matrix)[:, 1]
    return probs[inverse]


def solution_decode(probabilities, actions, frames, fps, settings):
    """Choose one allowed action per directed pair; use calibrated confidence."""
    thresholds = np.array([settings.get(a, (.5, 0.))[0] for a in actions])
    margins = probabilities - thresholds
    winner = margins.argmax(axis=1)
    winner[margins.max(axis=1) < 0] = -1
    # Filter short events using each action's calibrated minimum duration.
    if len(winner):
        boundaries = np.r_[0, np.flatnonzero((winner[1:] != winner[:-1]) |
                            (np.diff(frames) != 1)) + 1, len(winner)]
        for first, stop in zip(boundaries[:-1], boundaries[1:]):
            label = winner[first]
            if label >= 0 and stop-first < max(1, round(fps * settings.get(actions[label], (.5, 0.))[1])):
                winner[first:stop] = -1
    return winner


def _solution_f1(count):
    tp, actual, predicted = count
    return 2*tp/(actual+predicted) if actual+predicted else np.nan


def solution_report(counts):
    return pd.DataFrame([(lab, action, int(c[0]), int(c[1]), int(c[2]), _solution_f1(c))
                         for (lab, action), c in sorted(counts.items())],
                        columns=["lab_id", "action", "true_positive", "positive_frames",
                                 "predicted_frames", "frame_f1"])


def solution_macro(report):
    """Local proxy: mean action F1 per lab, then mean over labs with support."""
    supported = report[report.positive_frames.gt(0)]
    return float(supported.groupby("lab_id").frame_f1.mean().mean()) if len(supported) else float("nan")


def solution_evaluate(records, root, actions, models_by_kind, settings_by_kind=None,
                      tune=False, quotas=None, sample_seed=43):
    """Full observed-frame metrics, with scores computed on an up-to-12 Hz grid.
    Calibration searches independent binary masks; held-out evaluation uses joint decoding.
    """
    settings_by_kind = settings_by_kind or {}
    all_counts = {kind: defaultdict(lambda: np.zeros(3, dtype="int64")) for kind in models_by_kind}
    grid = defaultdict(lambda: np.zeros((len(SOLUTION_THRESHOLDS), len(SOLUTION_MIN_SECONDS), 3), dtype="int64"))
    samples = defaultdict(list)
    rng = np.random.default_rng(sample_seed)
    for index, row in enumerate(records, 1):
        if not solution_action_set([row]) & actions:
            continue
        fps = float(row.frames_per_second) if pd.notna(row.frames_per_second) and row.frames_per_second > 0 else 30.
        mice = solution_video(root, "train_tracking", row)
        truth = annotation_events(Path(root) / "train_annotation" / row.lab_id / f"{row.video_id}.parquet")
        for (agent, target), pair_actions in allowed_pairs(row, mice, actions).items():
            f = solution_pair_features(mice, agent, target, fps)
            frames = f.index.to_numpy()
            if not len(frames):
                continue
            actual = np.column_stack([interval_labels(frames, truth.get((agent,target,a), [])) for a in pair_actions])
            if quotas is not None:
                solution_sample_pair(samples, f, pair_actions, truth, agent, target, quotas, rng)
            for kind, models in models_by_kind.items():
                probs = solution_probabilities(f, pair_actions, models, kind, fps)
                labels = solution_decode(probs, pair_actions, frames, fps, settings_by_kind.get(kind, {}))
                for i, action in enumerate(pair_actions):
                    prediction = labels == i
                    all_counts[kind][row.lab_id, action] += [(actual[:,i] & prediction).sum(), actual[:,i].sum(), prediction.sum()]
                    if tune and kind == "enhanced" and action in models:
                        for ti, threshold in enumerate(SOLUTION_THRESHOLDS):
                            mask = probs[:,i] >= threshold
                            for mi, minimum in enumerate(SOLUTION_MIN_SECONDS):
                                filtered = mask if not minimum else clean_short_runs(
                                    np.where(mask, 0, -1), frames, max(1, round(fps*minimum))) == 0
                                grid[action][ti,mi] += [(actual[:,i] & filtered).sum(), actual[:,i].sum(), filtered.sum()]
        if index % 10 == 0 or index == len(records):
            print(f"{'Calibration' if tune else 'Evaluation'}: {index}/{len(records)} videos", flush=True)
    settings = {}
    for action, values in grid.items():
        if values[0,0,1] == 0:
            continue
        score = 2 * values[:,:,0] / np.maximum(1, values[:,:,1] + values[:,:,2])
        # Stable tie break: threshold closest to .5, then shortest minimum duration.
        order = sorted(np.ndindex(score.shape), key=lambda p: (-score[p], abs(SOLUTION_THRESHOLDS[p[0]]-.5), p[1]))
        ti, mi = order[0]
        settings[action] = (float(SOLUTION_THRESHOLDS[ti]), float(SOLUTION_MIN_SECONDS[mi]))
    return {kind: solution_report(counts) for kind, counts in all_counts.items()}, settings, samples


def solution_submission(root, test, models, settings, output, kind="enhanced"):
    """Infer on the runtime test set; no fixed video ID or preview-dependent labels."""
    root, output = Path(root), Path(output)
    if test.video_id.duplicated().any():
        raise ValueError("Duplicate test video IDs")
    events = []
    for row in test.itertuples(index=False):
        fps = float(row.frames_per_second) if pd.notna(row.frames_per_second) and row.frames_per_second > 0 else 30.
        mice = solution_video(root, "test_tracking", row)
        for (agent, target), actions in allowed_pairs(row, mice, models).items():
            f = solution_pair_features(mice, agent, target, fps)
            frames = f.index.to_numpy()
            if not len(frames):
                continue
            probs = solution_probabilities(f, actions, models, kind, fps)
            labels = solution_decode(probs, actions, frames, fps, settings)
            for i, action in enumerate(actions):
                for start, stop in consecutive_intervals(frames[labels == i]):
                    events.append((int(row.video_id), agent, target, action, start, stop))
    output.parent.mkdir(parents=True, exist_ok=True)
    events.sort(key=lambda e: (e[0], e[1], e[2], e[4]))
    submission = save_submission(events, output)
    validate_solution_submission(pd.read_csv(output), test, pd.read_csv(root/"sample_submission.csv", nrows=0).columns)
    print(f"Validated {len(submission):,} submission intervals for {len(test)} test videos.")
    return submission
