import argparse
from pathlib import Path

import numpy as np


def generate_clean_signal(heart_rate, random_state):
    import neurokit2 as nk

    if not 1 <= heart_rate <= 100:
        raise ValueError("Synthetic target HR must be between 1 and 100.")
    if random_state < 0:
        raise ValueError("Random state must be non-negative.")

    simulated = np.asarray(
        nk.ppg_simulate(
            duration=15,
            sampling_rate=60,
            heart_rate=heart_rate,
            random_state=random_state,
        )
    )
    if simulated.shape != (900,):
        raise ValueError("NeuroKit simulation must produce 900 samples.")

    downsampled = simulated[::2]
    signals, _ = nk.ppg_process(downsampled, sampling_rate=30)
    cleaned = np.asarray(signals["PPG_Clean"], dtype=np.float32)
    if cleaned.shape != (450,) or not np.isfinite(cleaned).all():
        raise ValueError("Cleaned target must contain 450 finite samples.")
    return cleaned


def generate_clean_targets(
    train_directory,
    validation_directory,
    heart_rate_range,
    train_state_range,
    validation_state=0,
):
    train_directory = Path(train_directory)
    validation_directory = Path(validation_directory)
    train_resolved = train_directory.resolve()
    validation_resolved = validation_directory.resolve()
    if (
        train_resolved == validation_resolved
        or train_resolved in validation_resolved.parents
        or validation_resolved in train_resolved.parents
    ):
        raise ValueError("Training and validation targets need separate directories.")

    hr_start, hr_end = heart_rate_range
    state_start, state_end = train_state_range
    if not 1 <= hr_start <= hr_end <= 100:
        raise ValueError("HR range must be increasing and between 1 and 100.")
    if state_start < 0 or state_end < state_start:
        raise ValueError("Training random-state range must be non-negative.")
    if validation_state < 0:
        raise ValueError("Validation random state must be non-negative.")
    for directory in (train_directory, validation_directory):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Output directory must be empty: {directory}")

    train_directory.mkdir(parents=True, exist_ok=True)
    validation_directory.mkdir(parents=True, exist_ok=True)
    index = 0
    for heart_rate in range(hr_start, hr_end + 1):
        for random_state in range(state_start, state_end + 1):
            target = generate_clean_signal(heart_rate, random_state)
            np.save(
                train_directory
                / f"{index:06d}_state-{random_state}_hr-{heart_rate}.npy",
                target,
                allow_pickle=False,
            )
            index += 1

        validation_target = generate_clean_signal(heart_rate, validation_state)
        np.save(
            validation_directory / f"mock_wavelength_{heart_rate}.npy",
            validation_target,
            allow_pickle=False,
        )
    return index, hr_end - hr_start + 1


def main():
    parser = argparse.ArgumentParser(
        description="Generate randomized training and fixed validation PPG targets."
    )
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument(
        "--hr-range",
        nargs=2,
        type=int,
        required=True,
        metavar=("MIN", "MAX"),
    )
    parser.add_argument(
        "--train-state-range",
        nargs=2,
        type=int,
        required=True,
        metavar=("MIN", "MAX"),
    )
    parser.add_argument("--validation-state", type=int, default=0)
    args = parser.parse_args()
    train_count, validation_count = generate_clean_targets(
        args.train_dir,
        args.validation_dir,
        args.hr_range,
        args.train_state_range,
        validation_state=args.validation_state,
    )
    print(
        f"Created {train_count} randomized training targets and "
        f"{validation_count} fixed validation targets."
    )


if __name__ == "__main__":
    main()
