import numpy as np


FRAME_COUNT = 450
SAMPLE_FPS = 30.0
FRAME_SIZE = 96


def wavelength_target_hr(filename):
    filename = str(filename)
    if not filename.endswith(".npy") or "_hr-" not in filename:
        return None
    value = filename.rsplit("_hr-", 1)[1][:-4]
    return int(value) if value.isdigit() else None


def diff_normalize_data(data):
    data = np.asarray(data, dtype=np.float32)
    n, h, w, c = data.shape
    diffnormalized_len = n - 1
    if diffnormalized_len <= 0:
        raise ValueError("At least two frames are required.")
    diffnormalized_data = np.zeros((diffnormalized_len, h, w, c), dtype=np.float32)
    padding = np.zeros((1, h, w, c), dtype=np.float32)
    for index in range(diffnormalized_len - 1):
        numerator = data[index + 1] - data[index]
        denominator = data[index + 1] + data[index] + 1e-7
        diffnormalized_data[index] = numerator / denominator
    standard_deviation = float(np.std(diffnormalized_data))
    if standard_deviation > 0:
        diffnormalized_data /= standard_deviation
    result = np.append(diffnormalized_data, padding, axis=0)
    return np.nan_to_num(result, copy=False)


def assign_subject_folds(subject_ids, seed=99, include=None, test_size=0.2):
    subject_ids = [str(subject_id).strip() for subject_id in subject_ids]
    if not subject_ids or any(not subject_id for subject_id in subject_ids):
        raise ValueError("Every recording must have a subject identifier.")
    if include is None:
        include = [True] * len(subject_ids)
    if len(include) != len(subject_ids):
        raise ValueError("Include flags must match the subject identifier count.")

    included = []
    for value in include:
        if isinstance(value, (bool, np.bool_)):
            included.append(bool(value))
            continue
        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "yes", "y"}:
            included.append(True)
        elif normalized in {"0", "false", "no", "n"}:
            included.append(False)
        else:
            raise ValueError("Include flags must be true or false.")

    groups = {}
    subject_inclusions = {}
    for index, (subject_id, is_included) in enumerate(zip(subject_ids, included)):
        if (
            subject_id in subject_inclusions
            and subject_inclusions[subject_id] != is_included
        ):
            raise ValueError(
                "All recordings for a subject must share the same include flag."
            )
        subject_inclusions[subject_id] = is_included
        if is_included:
            groups.setdefault(subject_id, []).append(index)
    if not 0 < test_size < 1:
        raise ValueError("Test size must be between zero and one.")
    if len(groups) < 5:
        raise ValueError(
            "At least five included subjects are required for a holdout and four folds."
        )

    generator = np.random.default_rng(seed)
    subject_order = list(generator.permutation(sorted(groups)))
    holdout_count = max(1, int(np.ceil(len(subject_order) * test_size)))
    training_subjects = subject_order[holdout_count:]
    if len(training_subjects) < 4:
        raise ValueError(
            "At least four subjects must remain after the subject-wise holdout."
        )

    subject_folds = {subject_id: -1 for subject_id in subject_order[:holdout_count]}
    training_subjects.sort(key=lambda subject_id: -len(groups[subject_id]))
    fold_sizes = np.zeros(4, dtype=np.int64)
    for subject_id in training_subjects:
        smallest_size = fold_sizes.min()
        candidates = np.flatnonzero(fold_sizes == smallest_size)
        fold = int(generator.choice(candidates))
        subject_folds[subject_id] = fold
        fold_sizes[fold] += len(groups[subject_id])

    return [
        subject_folds.get(subject_id, -1)
        for subject_id in subject_ids
    ]


def indices(path, specific_float=None):
    import pandas as pd

    data = pd.read_csv(path)
    if "fold" not in data.columns:
        raise ValueError("Index CSV must contain a 'fold' column.")
    data = data[data["fold"] != -1]
    if specific_float is not None:
        train_set = data[data["fold"] != specific_float]
        validation_set = data[data["fold"] == specific_float]
        return [
            (
                train_set.index.to_list(),
                validation_set.index.to_list(),
            )
        ]
    return [
        (
            data[data["fold"] != fold].index.to_list(),
            data[data["fold"] == fold].index.to_list(),
        )
        for fold in range(4)
    ]


def video_to_numpy(video_path, frame_count=FRAME_COUNT):
    import cv2

    video_path = str(video_path)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError("Could not open the requested video.")

    skip_frames = 0 if "cam" in video_path else 300
    source_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if source_count > 0 and source_count < skip_frames + frame_count:
        capture.release()
        raise ValueError("Video is too short for the requested frame sequence.")

    frames = []
    try:
        for frame_index in range(frame_count):
            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index + skip_frames,
            )
            success, frame = capture.read()
            if not success:
                raise ValueError("Could not decode the required frame sequence.")
            frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
            frames.append(frame.astype(np.float32) / 255.0)
    finally:
        capture.release()

    frames = np.stack(frames, axis=0)
    return np.transpose(frames, (0, 3, 1, 2)).astype(np.float32)
