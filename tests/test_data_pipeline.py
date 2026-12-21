import h5py
import numpy as np
import pytest
import torch

from datasets.nyu_depth_v2 import NYUDepthV2Dataset, depth_to_normals
from datasets.preprocessing import create_splits
from datasets.transforms import JointTransform


def _write_mat(path, labels_key="labels40", raw_class_count=None):
    sample_count, height, width = 12, 4, 8
    with h5py.File(path, "w") as handle:
        images = np.zeros((3, width, height, sample_count), dtype=np.uint8)
        images[0, :, :, :] = 64
        handle.create_dataset("images", data=images)
        handle.create_dataset(
            "depths",
            data=np.full((width, height, sample_count), 2.0, dtype=np.float32),
        )
        labels = np.ones((width, height, sample_count), dtype=np.uint16)
        if labels_key == "labels":
            labels[0, 0, 0] = raw_class_count
            handle.create_dataset("names", data=np.zeros((1, raw_class_count), dtype=np.uint8))
        handle.create_dataset(labels_key, data=labels)


def test_loader_handles_matlab_axis_order_and_joint_resize(tmp_path):
    mat_path = tmp_path / "mini.mat"
    _write_mat(mat_path)
    dataset = NYUDepthV2Dataset(
        mat_path,
        transform=JointTransform((8, 16)),
        tasks=("segmentation", "depth", "normals"),
    )

    sample = dataset[0]

    assert sample["image"].shape == (3, 8, 16)
    assert sample["semantic"].shape == (8, 16)
    assert sample["semantic"].unique().tolist() == [0]
    assert sample["depth"].shape == (1, 8, 16)
    assert torch.allclose(sample["depth"], torch.full((1, 8, 16), 2.0))
    assert sample["normals"].shape == (3, 8, 16)


def test_native_labels_use_configured_class_count(tmp_path):
    mat_path = tmp_path / "raw_labels.mat"
    _write_mat(mat_path, labels_key="labels", raw_class_count=894)
    dataset = NYUDepthV2Dataset(
        mat_path, tasks=("segmentation",), labels_key="labels", num_classes=894
    )

    assert dataset[0]["semantic"][0, 0] == 893
    with pytest.raises(ValueError, match="raw labels contain 894 classes"):
        NYUDepthV2Dataset(
            mat_path, tasks=("segmentation",), labels_key="labels", num_classes=40
        )


def test_invalid_depth_does_not_wrap_normal_validity_across_image_edges():
    depth = np.full((8, 10), 2.0, dtype=np.float32)
    depth[3, 0] = 0.0

    normals = depth_to_normals(depth)

    assert np.linalg.norm(normals[3, -1]) > 0.99
    assert normals[3, -1, 2] < 0
    assert np.all(normals[3, 0] == 0)


def test_split_generation_is_reproducible_and_disjoint(tmp_path):
    first = create_splits(20, tmp_path / "first.json", seed=9)
    second = create_splits(20, tmp_path / "second.json", seed=9)

    assert first == second
    partitions = [set(indices) for indices in first.values()]
    assert not (partitions[0] & partitions[1])
    assert not (partitions[0] & partitions[2])
    assert not (partitions[1] & partitions[2])
    assert set.union(*partitions) == set(range(20))
