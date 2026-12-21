import json
from pathlib import Path

import h5py
import numpy as np

from .nyu_depth_v2 import NYUDepthV2Dataset


def inspect_dataset(path):
    with h5py.File(path, "r") as handle:
        datasets = {
            key: tuple(handle[key].shape)
            for key in handle
            if isinstance(handle[key], h5py.Dataset)
        }
    dataset = NYUDepthV2Dataset(path, tasks=())
    return {
        "path": str(Path(path).resolve()),
        "sample_count": dataset.sample_count,
        "image_size": [dataset.height, dataset.width],
        "keys_and_shapes": datasets,
    }


def create_splits(
    sample_count,
    output_path,
    seed=42,
    train_fraction=0.7,
    validation_fraction=0.15,
):
    if sample_count < 3:
        raise ValueError("At least three samples are required for train/validation/test")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")

    shuffled = np.random.default_rng(seed).permutation(sample_count)
    train_end = round(sample_count * train_fraction)
    validation_end = train_end + round(sample_count * validation_fraction)
    if train_end == 0 or validation_end == train_end or validation_end == sample_count:
        raise ValueError("Split fractions produce an empty partition")
    splits = {
        "train": shuffled[:train_end].tolist(),
        "validation": shuffled[train_end:validation_end].tolist(),
        "test": shuffled[validation_end:].tolist(),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return splits
