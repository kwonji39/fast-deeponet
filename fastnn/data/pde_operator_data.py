import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def parse_shape_string(value):
    if value is None:
        return None
    text = str(value).strip()
    if len(text) == 0:
        return None
    parts = [item.strip() for item in text.split(",") if len(item.strip()) > 0]
    if len(parts) != 2:
        raise ValueError("shape string must have form 'nx,ny'")
    shape = (int(parts[0]), int(parts[1]))
    if shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("downsample shape must be positive")
    return shape


def _ensure_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _load_scalar(npz_file, key, default_value=None):
    if key not in npz_file:
        return default_value
    value = npz_file[key]
    if np.isscalar(value) or np.shape(value) == ():
        return float(value)
    flat = np.reshape(value, (-1,))
    if flat.size == 1:
        return float(flat[0])
    raise ValueError(f"metadata key {key} is not scalar")


def infer_spatial_shape(npz_file, target_key):
    target = npz_file[target_key]
    if target.ndim == 2:
        return target.shape

    nx = _load_scalar(npz_file, "nx", default_value=None)
    ny = _load_scalar(npz_file, "ny", default_value=None)
    if nx is not None and ny is not None:
        return int(nx), int(ny)

    size = int(np.reshape(target, (-1,)).shape[0])
    side = int(np.sqrt(size))
    if side * side == size:
        return side, side
    raise ValueError(
        f"Unable to infer 2D grid shape for target_key={target_key}. "
        "Please provide files with nx/ny metadata or square targets."
    )


def make_normalized_grid(shape):
    nx, ny = shape
    x = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    y = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    xv, yv = np.meshgrid(x, y, indexing="ij")
    return np.stack([xv.reshape(-1), yv.reshape(-1)], axis=1)


def downsample_field(field, original_shape, downsample_shape):
    if downsample_shape is None:
        return np.asarray(field, dtype=np.float32).reshape(-1)
    reshaped = np.asarray(field, dtype=np.float32).reshape(original_shape)
    row_idx = np.linspace(0, original_shape[0] - 1, downsample_shape[0]).round().astype(np.int64)
    col_idx = np.linspace(0, original_shape[1] - 1, downsample_shape[1]).round().astype(np.int64)
    sampled = reshaped[np.ix_(row_idx, col_idx)]
    return sampled.reshape(-1)


def load_pde_operator_sample(
    path,
    branch_field_keys=None,
    branch_scalar_keys=None,
    target_key="last_value_u",
    coord_keys=None,
    branch_downsample_shape=None,
):
    branch_field_keys = _ensure_list(branch_field_keys if branch_field_keys is not None else ["init_value_u", "init_value_v"])
    branch_scalar_keys = _ensure_list(branch_scalar_keys if branch_scalar_keys is not None else ["diffusivity"])
    coord_keys = _ensure_list(coord_keys)

    npz_file = np.load(path, allow_pickle=True)
    spatial_shape = infer_spatial_shape(npz_file, target_key)
    branch_parts = []

    for key in branch_field_keys:
        if key not in npz_file:
            raise KeyError(f"Missing branch field key {key} in {path}")
        branch_parts.append(
            downsample_field(
                npz_file[key],
                original_shape=spatial_shape,
                downsample_shape=branch_downsample_shape,
            )
        )

    for key in branch_scalar_keys:
        if key in npz_file:
            branch_parts.append(np.asarray([_load_scalar(npz_file, key)], dtype=np.float32))

    if not branch_parts:
        raise ValueError("At least one branch key must be available")

    branch_input = np.concatenate(branch_parts, axis=0).astype(np.float32)

    if target_key not in npz_file:
        raise KeyError(f"Missing target key {target_key} in {path}")
    target = np.asarray(npz_file[target_key], dtype=np.float32).reshape(-1)

    if coord_keys:
        coord_parts = []
        for key in coord_keys:
            if key not in npz_file:
                raise KeyError(f"Missing coordinate key {key} in {path}")
            coord_parts.append(np.asarray(npz_file[key], dtype=np.float32).reshape(-1, 1))
        coords = np.concatenate(coord_parts, axis=1)
    else:
        coords = make_normalized_grid(spatial_shape)

    if coords.shape[0] != target.shape[0]:
        raise ValueError(
            f"Coordinate count {coords.shape[0]} and target count {target.shape[0]} do not match for {path}"
        )

    metadata = {}
    for key in npz_file.files:
        value = npz_file[key]
        if np.issubdtype(value.dtype, np.number) and np.shape(value) == ():
            metadata[key] = float(value)
        elif np.shape(value) == ():
            metadata[key] = value.item()

    return {
        "path": path,
        "branch_input": branch_input,
        "coords": coords.astype(np.float32),
        "target": target.astype(np.float32),
        "shape": spatial_shape,
        "branch_shape": branch_downsample_shape or spatial_shape,
        "metadata": metadata,
    }


def discover_npz_files(path_or_glob):
    if os.path.isdir(path_or_glob):
        files = sorted(glob.glob(os.path.join(path_or_glob, "**", "*.npz"), recursive=True))
    else:
        files = sorted(glob.glob(path_or_glob, recursive=True))
    if not files and os.path.isfile(path_or_glob):
        files = [path_or_glob]
    return files


class PDEOperatorDataset(Dataset):
    def __init__(
        self,
        samples,
        coord_indices_per_sample=None,
    ):
        self.samples = samples
        self.coord_indices_per_sample = coord_indices_per_sample
        self.index = []

        if coord_indices_per_sample is None:
            coord_indices_per_sample = [
                np.arange(sample["coords"].shape[0], dtype=np.int64)
                for sample in self.samples
            ]

        for sample_idx, coord_indices in enumerate(coord_indices_per_sample):
            for coord_idx in coord_indices:
                self.index.append((sample_idx, int(coord_idx)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sample_idx, coord_idx = self.index[idx]
        sample = self.samples[sample_idx]
        return (
            torch.tensor(sample["branch_input"], dtype=torch.float32),
            torch.tensor(sample["coords"][coord_idx], dtype=torch.float32),
            torch.tensor([sample["target"][coord_idx]], dtype=torch.float32),
        )


def split_array_indices(n_items, train_frac=0.6, valid_frac=0.2):
    n_train = max(1, int(n_items * train_frac))
    n_valid = max(1, int(n_items * valid_frac))
    n_train = min(n_train, n_items - 2) if n_items >= 3 else max(1, n_items - 1)
    n_valid = min(n_valid, n_items - n_train - 1) if n_items - n_train >= 2 else max(0, n_items - n_train)
    n_test = max(0, n_items - n_train - n_valid)
    if n_test == 0 and n_items >= 3:
        n_test = 1
        if n_valid > 1:
            n_valid -= 1
        else:
            n_train -= 1
    return (
        np.arange(0, n_train, dtype=np.int64),
        np.arange(n_train, n_train + n_valid, dtype=np.int64),
        np.arange(n_train + n_valid, n_items, dtype=np.int64),
    )


def build_pointwise_splits_from_single_sample(sample, train_frac=0.6, valid_frac=0.2):
    all_indices = np.arange(sample["coords"].shape[0], dtype=np.int64)
    train_idx, valid_idx, test_idx = split_array_indices(len(all_indices), train_frac=train_frac, valid_frac=valid_frac)
    return (
        PDEOperatorDataset([sample], [train_idx]),
        PDEOperatorDataset([sample], [valid_idx]),
        PDEOperatorDataset([sample], [test_idx]),
    )


def split_validation_dataset(dataset):
    n_items = len(dataset.index)
    if n_items < 2:
        raise ValueError("validation dataset must contain at least two pointwise samples")
    split_idx = n_items // 2
    first = dataset.index[:split_idx]
    second = dataset.index[split_idx:]
    if not first or not second:
        raise ValueError("validation dataset split failed")

    def _group_indices(index_items, samples):
        grouped = [[] for _ in samples]
        for sample_idx, coord_idx in index_items:
            grouped[sample_idx].append(coord_idx)
        return [
            np.asarray(group, dtype=np.int64) if group else np.asarray([], dtype=np.int64)
            for group in grouped
        ]

    return (
        PDEOperatorDataset(dataset.samples, _group_indices(first, dataset.samples)),
        PDEOperatorDataset(dataset.samples, _group_indices(second, dataset.samples)),
    )
