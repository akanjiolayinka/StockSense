import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

TASKS = ("segmentation", "depth", "normals")


def _read_matlab_sample(dataset, sample_axis, index):
    selection = [slice(None)] * dataset.ndim
    selection[sample_axis] = index
    return np.asarray(dataset[tuple(selection)])


def _find_sample_axis(shape, sample_count, expected_spatial_shape=None):
    candidates = [axis for axis, size in enumerate(shape) if size == sample_count]
    if not candidates:
        raise ValueError(
            f"Cannot find sample dimension of length {sample_count} in shape {shape}"
        )
    if expected_spatial_shape is not None:
        expected = Counter(expected_spatial_shape)
        matching = [
            axis
            for axis in candidates
            if Counter(size for i, size in enumerate(shape) if i != axis) == expected
        ]
        if matching:
            return matching[-1]
    return candidates[-1]


def _image_layout(shape, depth_shape):
    channel_axes = [axis for axis, size in enumerate(shape) if size == 3]
    if not channel_axes:
        raise ValueError(f"Expected an RGB channel dimension of size 3, got {shape}")
    candidates = []
    for channel_axis in channel_axes:
        sample_axes = [axis for axis in range(len(shape)) if axis != channel_axis]
        for sample_axis in sample_axes:
            sample_count = shape[sample_axis]
            image_spatial_shape = tuple(
                size
                for axis, size in enumerate(shape)
                if axis not in (channel_axis, sample_axis)
            )
            for depth_axis, size in enumerate(depth_shape):
                if size == sample_count and Counter(
                    value
                    for axis, value in enumerate(depth_shape)
                    if axis != depth_axis
                ) == Counter(image_spatial_shape):
                    candidates.append(
                        (
                            sample_count,
                            channel_axis,
                            sample_axis,
                            depth_axis,
                            image_spatial_shape,
                        )
                    )
    if candidates:
        selected = max(candidates, key=lambda candidate: candidate[0])
        spatial_shape = selected[4]
        if len(spatial_shape) == 2:
            selected = (*selected[:4], tuple(sorted(spatial_shape)))
        return selected

    channel_axis = channel_axes[0]
    sample_axis = max(
        (axis for axis in range(len(shape)) if axis != channel_axis),
        key=lambda axis: shape[axis],
    )
    spatial_shape = tuple(
        size for axis, size in enumerate(shape) if axis not in (channel_axis, sample_axis)
    )
    if len(spatial_shape) == 2:
        spatial_shape = tuple(sorted(spatial_shape))
    return (
        shape[sample_axis],
        channel_axis,
        sample_axis,
        _find_sample_axis(depth_shape, shape[sample_axis]),
        spatial_shape,
    )


def _to_hwc(sample, channel_axis, sample_axis):
    channel_axis_after_selection = channel_axis - int(channel_axis > sample_axis)
    if sample.ndim != 3:
        raise ValueError(f"Expected a three-dimensional RGB image, got {sample.shape}")
    spatial_axes = [axis for axis in range(3) if axis != channel_axis_after_selection]
    return np.transpose(sample, (*spatial_axes, channel_axis_after_selection))


def _to_hw(sample, expected_shape):
    if sample.ndim != 2:
        raise ValueError(f"Expected a two-dimensional target map, got {sample.shape}")
    if sample.shape != tuple(expected_shape) and sample.shape[::-1] == tuple(expected_shape):
        sample = sample.T
    if sample.shape != tuple(expected_shape):
        raise ValueError(
            f"Target map shape {sample.shape} does not match image shape {expected_shape}"
        )
    return sample


def depth_to_normals(depth, intrinsics=(518.8579, 519.4696, 325.5824, 253.7362)):
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    fx, fy, cx, cy = intrinsics
    yy, xx = np.mgrid[:height, :width]
    points = np.stack(
        ((xx - cx) * depth / fx, (yy - cy) * depth / fy, depth), axis=-1
    )
    dx = np.gradient(points, axis=1)
    dy = np.gradient(points, axis=0)
    normals = np.cross(dx, dy)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = np.isfinite(depth) & (depth > 0)
    neighbors_valid = np.ones_like(valid)
    neighbors_valid[1:, :] &= valid[:-1, :]
    neighbors_valid[:-1, :] &= valid[1:, :]
    neighbors_valid[:, 1:] &= valid[:, :-1]
    neighbors_valid[:, :-1] &= valid[:, 1:]
    valid &= neighbors_valid
    normals = normals / np.maximum(lengths, 1e-8)
    points_toward_camera = np.sum(normals * points, axis=-1) > 0
    normals[points_toward_camera] *= -1.0
    normals[~valid] = 0.0
    return normals.astype(np.float32)


class NYUDepthV2Dataset(Dataset):
    """Lazy reader for the MATLAB v7.3 NYU Depth V2 labeled file."""

    def __init__(
        self,
        path,
        tasks=TASKS,
        split_file=None,
        split=None,
        transform=None,
        labels_key="auto",
        class_mapping=None,
        num_classes=40,
        ignore_index=255,
    ):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"NYU Depth V2 file not found: {self.path}")
        self.tasks = tuple(tasks)
        unknown = set(self.tasks) - set(TASKS)
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        self.transform = transform
        self.labels_key = labels_key
        self.class_mapping = self._load_mapping(class_mapping)
        self.num_classes = int(num_classes)
        self.ignore_index = ignore_index
        self._file = None

        with h5py.File(self.path, "r") as handle:
            self.image_key = self._select_key(handle, ("images", "rgb"))
            self.depth_key = self._select_key(handle, ("depths", "depth"))
            self.semantic_key = self._select_label_key(handle, labels_key) if "segmentation" in self.tasks else None
            self.raw_class_count = (
                int(np.prod(handle["names"].shape)) if "names" in handle else None
            )
            if (
                self.semantic_key == "labels"
                and self.class_mapping is None
                and self.raw_class_count is not None
                and self.num_classes < self.raw_class_count
            ):
                raise ValueError(
                    f"The raw labels contain {self.raw_class_count} classes, but "
                    f"num_classes={self.num_classes}. Use num_classes={self.raw_class_count} "
                    "for native labels or provide a raw-ID-to-class mapping."
                )
            (
                self.sample_count,
                self.channel_axis,
                self.image_sample_axis,
                self.depth_sample_axis,
                self.image_spatial_shape,
            ) = _image_layout(
                handle[self.image_key].shape, handle[self.depth_key].shape
            )
            self.height, self.width = self.image_spatial_shape
            if self.semantic_key:
                self.semantic_sample_axis = _find_sample_axis(
                    handle[self.semantic_key].shape,
                    self.sample_count,
                    self.image_spatial_shape,
                )
            else:
                self.semantic_sample_axis = None

        self.indices = list(range(self.sample_count))
        if split is not None:
            if split_file is None:
                raise ValueError("split_file is required when split is specified")
            with Path(split_file).expanduser().open("r", encoding="utf-8") as file:
                splits = json.load(file)
            if split not in splits:
                raise ValueError(f"Split {split!r} is missing from {split_file}")
            self.indices = [int(index) for index in splits[split]]
            if any(index < 0 or index >= self.sample_count for index in self.indices):
                raise ValueError(f"Split {split!r} contains out-of-range sample indices")

    @staticmethod
    def _select_key(handle, candidates):
        for candidate in candidates:
            if candidate in handle and isinstance(handle[candidate], h5py.Dataset):
                return candidate
        raise KeyError(f"MAT file does not contain any of the datasets {candidates}")

    def _select_label_key(self, handle, requested):
        if requested != "auto":
            return self._select_key(handle, (requested,))
        return self._select_key(handle, ("labels40", "labels"))

    @staticmethod
    def _load_mapping(mapping):
        if mapping is None:
            return None
        if isinstance(mapping, (str, Path)):
            with Path(mapping).expanduser().open("r", encoding="utf-8") as file:
                mapping = json.load(file)
        return {int(key): int(value) for key, value in mapping.items()}

    def _handle(self):
        if self._file is None or not self._file.id.valid:
            self._file = h5py.File(self.path, "r")
        return self._file

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample_index = self.indices[index]
        handle = self._handle()
        image_raw = _read_matlab_sample(
            handle[self.image_key], self.image_sample_axis, sample_index
        )
        image = _to_hwc(image_raw, self.channel_axis, self.image_sample_axis)
        if image.shape[:2] == self.image_spatial_shape[::-1]:
            image = image.transpose(1, 0, 2)
        if image.dtype != np.uint8:
            image = image.astype(np.float32)
            if image.size and np.nanmax(image) <= 1.0:
                image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)

        sample = {"image": image}
        if "depth" in self.tasks or "normals" in self.tasks:
            depth = _read_matlab_sample(
                handle[self.depth_key], self.depth_sample_axis, sample_index
            )
            depth = _to_hw(depth, (self.height, self.width)).astype(np.float32)
            positive = depth[np.isfinite(depth) & (depth > 0)]
            if positive.size and np.median(positive) > 100:
                depth /= 1000.0
            depth[~np.isfinite(depth) | (depth <= 0) | (depth > 10)] = 0.0
            if "depth" in self.tasks:
                sample["depth"] = depth[None]
            if "normals" in self.tasks:
                sample["normals"] = depth_to_normals(depth).transpose(2, 0, 1)

        if "segmentation" in self.tasks:
            labels = _read_matlab_sample(
                handle[self.semantic_key], self.semantic_sample_axis, sample_index
            )
            labels = _to_hw(labels, (self.height, self.width)).astype(np.int64)
            if self.class_mapping is not None:
                mapped = np.full(labels.shape, self.ignore_index, dtype=np.int64)
                for raw, target in self.class_mapping.items():
                    if not 0 <= target < self.num_classes:
                        raise ValueError(
                            f"Class mapping target {target} is outside "
                            f"[0, {self.num_classes})"
                        )
                    mapped[labels == raw] = target
                labels = mapped
            elif self.semantic_key.lower() == "labels40":
                valid_labels = (labels >= 1) & (labels <= 40)
                labels = np.where(
                    valid_labels, labels - 1, self.ignore_index
                )
            else:
                valid_labels = (labels >= 1) & (labels <= self.num_classes)
                if not valid_labels.all() and labels.max(initial=0) > self.num_classes:
                    raise ValueError(
                        f"Found raw label ID {int(labels.max())}, beyond "
                        f"num_classes={self.num_classes}."
                    )
                labels = np.where(
                    valid_labels, labels - 1, self.ignore_index
                )
            sample["semantic"] = labels

        return self.transform(sample) if self.transform is not None else sample

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        if self._file is not None:
            self._file.close()
