"""Shared behavior metadata and submission helpers."""

import ast
import re

import pandas as pd


SUBMISSION_COLUMNS = [
    "row_id", "video_id", "agent_id", "target_id", "action", "start_frame", "stop_frame",
]


def mouse_name(value):
    """Normalize numeric and mouse-prefixed identifiers."""
    match = re.fullmatch(r"(?:mouse)?([1-9][0-9]*)(?:\\.0+)?", str(value).strip())
    return f"mouse{match[1]}" if match else None


def parse_behaviors(value):
    """Return the annotated (agent, target, action) triples for one video."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return set()
    if not isinstance(value, (list, tuple)):
        return set()

    behaviors = set()
    for label in value:
        if not isinstance(label, str):
            continue
        parts = [part.strip() for part in label.split(",")]
        if len(parts) != 3:
            continue
        raw_agent, raw_target, action = parts
        agent = mouse_name(raw_agent)
        target = "self" if raw_target == "self" else mouse_name(raw_target)
        if agent and target and action:
            behaviors.add((agent, "self" if target == agent else target, action))
    return behaviors


def save_submission(events, path):
    """Number validated events and write them in Kaggle column order."""
    submission = pd.DataFrame(events, columns=SUBMISSION_COLUMNS[1:])
    submission.insert(0, "row_id", range(len(submission)))
    submission.to_csv(path, index=False)
    return submission


def consecutive_intervals(frames):
    """Merge sorted positive frames into half-open intervals."""
    stop = None
    for frame in frames:
        frame = int(frame)
        if stop is None:
            start = frame
        elif frame != stop:
            yield start, stop
            start = frame
        stop = frame + 1
    if len(frames):
        yield start, stop


def solution_prediction_grid(frames, fps, target_hz=12):
    """Select regularly spaced rows and restart at every gap in tracking."""
    import numpy as np
    frames = np.asarray(frames)
    if not len(frames):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    stride = max(1, int(np.ceil(fps / target_hz)))
    previous_start = np.maximum.accumulate(
        np.where(np.r_[True, np.diff(frames) != 1], np.arange(len(frames)), 0)
    )
    chosen = np.flatnonzero((np.arange(len(frames)) - previous_start) % stride == 0)
    inverse = np.searchsorted(chosen, np.arange(len(frames)), side="right") - 1
    return chosen, inverse


def clean_short_runs(labels, frames, minimum):
    """Drop short non-background runs; never bridge missing tracking frames."""
    import numpy as np
    labels = np.asarray(labels).copy()
    if len(labels) == 0:
        return labels
    boundaries = np.r_[0, np.flatnonzero(
        (labels[1:] != labels[:-1]) | (np.diff(frames) != 1)
    ) + 1, len(labels)]
    lengths = np.diff(boundaries)
    bad = (labels[boundaries[:-1]] >= 0) & (lengths < minimum)
    labels[np.repeat(bad, lengths)] = -1
    return labels


def validate_solution_submission(submission, test, sample_columns):
    """Validate schema, label scope, integer intervals and within-pair exclusivity."""
    import numpy as np
    if list(sample_columns) != SUBMISSION_COLUMNS or list(submission.columns) != SUBMISSION_COLUMNS:
        raise ValueError("Unexpected submission header")
    if submission.isna().any().any() or not np.array_equal(submission.row_id, np.arange(len(submission))):
        raise ValueError("Invalid row IDs or missing values")
    allowed = {int(row.video_id): parse_behaviors(row.behaviors_labeled)
               for row in test.itertuples(index=False)}
    integer_columns = ["row_id", "video_id", "start_frame", "stop_frame"]
    if len(submission) and not all(pd.api.types.is_integer_dtype(submission[c]) for c in integer_columns):
        raise ValueError("Expected integer IDs and frame indices")
    for (video, agent, target), rows in submission.groupby(
            ["video_id", "agent_id", "target_id"], sort=False):
        rows = rows.sort_values("start_frame")
        starts, stops = rows.start_frame.to_numpy(), rows.stop_frame.to_numpy()
        if (starts < 0).any() or (starts >= stops).any() or (starts[1:] < stops[:-1]).any():
            raise ValueError("Invalid or overlapping intervals")
        if any((agent, target, action) not in allowed.get(int(video), set()) for action in rows.action):
            raise ValueError("Prediction outside metadata labeling scope")
