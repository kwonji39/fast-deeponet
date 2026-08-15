#!/usr/bin/env python3
"""Development-only diagnosis of NSE DeepONet underfitting.

This script never opens the confirmatory continuation stream.  It provides:

1. A full-grid, one-training-field overfit check for the stock PlainDeepONet.
2. A paired Plain/FAST pilot in which 8,192 training coordinates are
   resampled at every epoch while all other stock backbone settings are held
   fixed.
3. Diagnostic figures that expose both the terminal field and the learned
   evolution increment relative to the initial condition.

All generated artifacts are exploratory and must not replace confirmatory
paper results without freezing a protocol and evaluating a fresh test stream.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_ROOT = REPO_ROOT / "fastnn"
PROJECT_ROOT = REPO_ROOT
DATA_ROOT = Path(os.environ.get("NSE_DATA_ROOT", REPO_ROOT / "data" / "nse"))
OUTPUT_ROOT = Path(
    os.environ.get(
        "NSE_DIAG_OUTPUT",
        str(PROJECT_ROOT / "output" / "nse_backbone_diagnostic"),
    )
)

sys.path.insert(0, str(AUDIT_ROOT))

from data.pde_operator_data import (  # noqa: E402
    PDEOperatorDataset,
    load_pde_operator_sample,
)
from fast_pde_deeponet_effmap import EffMapFASTOperator  # noqa: E402
from models.plain_deeponet import PlainDeepONet  # noqa: E402
from plain_pde_deeponet_estimator import (  # noqa: E402
    ConformalizedPlainDeepONetOperator,
)
from spectral_preprocessing_v2 import (  # noqa: E402
    calculate_predefined_matrix_svd,
)


def seed_everything(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_split(split: str) -> list[dict]:
    files = sorted(glob.glob(str(DATA_ROOT / split / "*.npz")))
    if not files:
        raise FileNotFoundError(DATA_ROOT / split)
    return [
        load_pde_operator_sample(
            path,
            branch_field_keys=["init_value_u", "init_value_v"],
            branch_scalar_keys=["diffusivity"],
            target_key="last_value_u",
            coord_keys=[],
            branch_downsample_shape=(64, 64),
        )
        for path in files
    ]


def nested_training_subset(
    samples: list[dict], requested_count: int, subset_seed: int
) -> list[dict]:
    """Return a prespecified nested subset of the existing training pool.

    The same permutation is used for every requested count, so smaller cells
    are strict subsets of larger cells.  The operation depends only on file
    membership and the declared seed; targets and model outcomes are never
    consulted.
    """
    count = int(requested_count)
    if count <= 0 or count > len(samples):
        raise ValueError(
            f"train_fields must lie in [1, {len(samples)}], received {count}"
        )
    if count == len(samples):
        return list(samples)
    order = np.random.default_rng(int(subset_seed)).permutation(len(samples))
    chosen = np.sort(order[:count])
    return [samples[int(index)] for index in chosen]


def training_sigma(train_samples: list[dict]) -> float:
    return float(np.std(np.concatenate([s["target"] for s in train_samples])))


def normalize_targets(splits: dict[str, list[dict]], sigma: float) -> None:
    for samples in splits.values():
        for sample in samples:
            sample["target"] = (
                np.asarray(sample["target"], dtype=np.float32) / sigma
            ).astype(np.float32)


def raw_initial_u(sample: dict) -> np.ndarray:
    with np.load(sample["path"], allow_pickle=False) as archive:
        return np.asarray(archive["init_value_u"], dtype=np.float64).reshape(-1)


def raw_terminal_u(sample: dict) -> np.ndarray:
    with np.load(sample["path"], allow_pickle=False) as archive:
        return np.asarray(archive["last_value_u"], dtype=np.float64).reshape(-1)


def branch_initial_u_reference(sample: dict) -> np.ndarray:
    """Interpolate only the 64 x 64 u0 sensors present in the branch input."""
    ny, nx = sample["shape"]
    coarse_side = 64
    coarse = np.asarray(
        sample["branch_input"][: coarse_side * coarse_side], dtype=np.float64
    ).reshape(coarse_side, coarse_side)
    row_locations = np.linspace(0, ny - 1, coarse_side).round().astype(np.int64)
    col_locations = np.linspace(0, nx - 1, coarse_side).round().astype(np.int64)
    full_rows = np.arange(ny, dtype=np.float64)
    full_cols = np.arange(nx, dtype=np.float64)
    along_columns = np.stack(
        [np.interp(full_cols, col_locations, coarse[row]) for row in range(coarse_side)],
        axis=0,
    )
    fine = np.stack(
        [np.interp(full_rows, row_locations, along_columns[:, col]) for col in range(nx)],
        axis=1,
    )
    return fine.reshape(-1)


def prepare_learning_targets(splits: dict[str, list[dict]], target_mode: str) -> None:
    if target_mode == "terminal":
        return
    if target_mode != "increment":
        raise ValueError(f"unknown target mode: {target_mode}")
    for samples in splits.values():
        for sample in samples:
            sample["target"] = (
                raw_terminal_u(sample) - branch_initial_u_reference(sample)
            ).astype(np.float32)


def prepare_coordinate_features(
    splits: dict[str, list[dict]],
    fourier_order: int,
    periodic_grid: bool,
    fourier_only: bool,
) -> None:
    """Apply one shared coordinate map to every model and split."""
    for samples in splits.values():
        for sample in samples:
            if periodic_grid:
                ny, nx = sample["shape"]
                x = np.arange(nx, dtype=np.float32) / float(nx)
                y = np.arange(ny, dtype=np.float32) / float(ny)
                xx, yy = np.meshgrid(x, y, indexing="xy")
                coords = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
            else:
                coords = np.asarray(sample["coords"], dtype=np.float32)
            features = [] if fourier_only else [coords]
            for frequency in range(1, int(fourier_order) + 1):
                angle = 2.0 * np.pi * float(frequency) * coords
                features.extend([np.sin(angle), np.cos(angle)])
            if not features:
                raise ValueError("coordinate feature map is empty")
            sample["coords"] = np.concatenate(features, axis=1).astype(np.float32)


def standardize_terminal_branch_scalar(
    splits: dict[str, list[dict]],
) -> dict[str, float]:
    """Standardize the final scalar branch entry using training fields only."""
    train_values = np.asarray(
        [sample["branch_input"][-1] for sample in splits["train"]],
        dtype=np.float64,
    )
    mean = float(np.mean(train_values))
    std = float(np.std(train_values))
    if not np.isfinite(std) or std <= 0.0:
        raise ValueError("training branch scalar has zero or invalid standard deviation")
    for samples in splits.values():
        for sample in samples:
            branch = np.asarray(sample["branch_input"], dtype=np.float32).copy()
            branch[-1] = np.float32((float(branch[-1]) - mean) / std)
            sample["branch_input"] = branch
    return {"mean": mean, "std": std, "count": int(train_values.size)}


def field_projection_with_separate_scalar(
    branch_matrix: np.ndarray,
    requested_total_rank: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Project field sensors spectrally and pass the standardized scalar exactly."""
    matrix = np.asarray(branch_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("expected field sensors followed by one scalar")
    field_matrix = matrix[:, :-1]
    requested_field_rank = max(1, int(requested_total_rank) - 1)
    field_dp, field_rs, field_info = calculate_predefined_matrix_svd(
        field_matrix,
        requested_field_rank,
        return_info=True,
    )
    field_rank = int(field_info["r_eff"])
    p_field = int(field_matrix.shape[1])
    p_total = int(matrix.shape[1])
    total_rank = field_rank + 1

    dp_matrix = np.zeros((p_total, total_rank), dtype=np.float32)
    dp_matrix[:p_field, :field_rank] = field_dp
    dp_matrix[-1, -1] = 1.0

    rs_matrix = np.zeros((total_rank, p_total), dtype=np.float32)
    rs_matrix[:field_rank, :p_field] = field_rs
    rs_matrix[-1, -1] = 1.0

    if dp_matrix.shape != (p_total, total_rank):
        raise AssertionError("unexpected block projection shape")
    if rs_matrix.shape != (total_rank, p_total):
        raise AssertionError("unexpected block reconstruction shape")
    probe = matrix[: min(8, matrix.shape[0])].astype(np.float32)
    factors = probe @ dp_matrix
    reconstruction = factors @ rs_matrix
    field_reconstruction = (probe[:, :p_field] @ field_dp) @ field_rs
    if not np.allclose(factors[:, -1], probe[:, -1], rtol=0.0, atol=1.0e-7):
        raise AssertionError("standardized scalar is not passed through exactly")
    if not np.allclose(
        reconstruction[:, -1], probe[:, -1], rtol=0.0, atol=1.0e-7
    ):
        raise AssertionError("standardized scalar is not reconstructed exactly")
    if not np.allclose(
        reconstruction[:, :p_field],
        field_reconstruction,
        rtol=1.0e-5,
        atol=1.0e-5,
    ):
        raise AssertionError("field block does not match the spectral reconstruction")

    info = {
        "kind": "field spectral projection plus exact standardized scalar",
        "n": int(matrix.shape[0]),
        "p": p_total,
        "p_field": p_field,
        "scalar_count": 1,
        "r_requested": int(requested_total_rank),
        "r_num": int(field_info["r_num"]) + 1,
        "r_eff": total_rank,
        "field": field_info,
    }
    return dp_matrix, rs_matrix, info


def generator_index(path: str) -> int | None:
    match = re.search(r"_(\d{5})\.npz$", str(path))
    return int(match.group(1)) if match else None


def fixed_subsample(dataset: PDEOperatorDataset, count: int, seed: int) -> PDEOperatorDataset:
    if count <= 0 or count >= len(dataset.index):
        return dataset
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(dataset.index), count, replace=False))
    result = PDEOperatorDataset(dataset.samples)
    result.index = [dataset.index[int(i)] for i in chosen]
    return result


def balanced_epoch_dataset(
    samples: list[dict],
    total_points: int,
    schedule_seed: int,
    epoch: int,
) -> PDEOperatorDataset:
    """Sample nearly equal query counts per operator using a fixed schedule."""
    n_fields = len(samples)
    n_coords = samples[0]["coords"].shape[0]
    if total_points > n_fields * n_coords:
        raise ValueError("requested more points than the full training grid")
    base, remainder = divmod(total_points, n_fields)
    rng = np.random.default_rng(int(schedule_seed) + int(epoch))
    extra_order = rng.permutation(n_fields)
    counts = np.full(n_fields, base, dtype=np.int64)
    counts[extra_order[:remainder]] += 1
    indices = [
        np.sort(rng.choice(n_coords, int(count), replace=False)).astype(np.int64)
        for count in counts
    ]
    return PDEOperatorDataset(samples, coord_indices_per_sample=indices)


def data_loader(dataset: PDEOperatorDataset, batch_size: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=min(int(batch_size), len(dataset)),
        shuffle=True,
        generator=generator,
    )


def deterministic_predict_sample(
    model: torch.nn.Module,
    sample: dict,
    sigma: float,
    batch_size: int = 8192,
) -> np.ndarray:
    """Grouped deterministic prediction, exact when dropout is disabled at evaluation."""
    model.eval()
    device = next(model.parameters()).device
    branch = torch.as_tensor(
        sample["branch_input"][None, :], dtype=torch.float32, device=device
    )
    coords = torch.as_tensor(sample["coords"], dtype=torch.float32, device=device)
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        branch_feature = model.branch_representation(branch, is_training=False)
        for start in range(0, coords.shape[0], batch_size):
            coord_batch = coords[start : start + batch_size]
            dummy = torch.zeros(
                (coord_batch.shape[0], 1), dtype=torch.float32, device=device
            )
            trunk_feature = model.trunk_representation(
                dummy, trunk_input=coord_batch, is_training=False
            )
            prediction = (
                torch.sum(branch_feature * trunk_feature, dim=1)
                + model.output_bias.reshape(())
            )
            outputs.append(prediction.detach().cpu().numpy())
    return np.concatenate(outputs).astype(np.float64) * float(sigma)


def gradient_rel_l2(prediction: np.ndarray, target: np.ndarray, shape=(128, 128)) -> float:
    pred_grid = prediction.reshape(shape)
    target_grid = target.reshape(shape)
    pred_grad = np.stack(np.gradient(pred_grid), axis=0)
    target_grad = np.stack(np.gradient(target_grid), axis=0)
    return float(
        np.linalg.norm(pred_grad - target_grad)
        / (np.linalg.norm(target_grad) + 1e-12)
    )


def field_metrics(prediction: np.ndarray, target: np.ndarray, initial: np.ndarray) -> dict:
    residual = prediction - target
    true_delta = target - initial
    pred_delta = prediction - initial
    terminal = float(np.linalg.norm(residual) / (np.linalg.norm(target) + 1e-12))
    delta = float(np.linalg.norm(residual) / (np.linalg.norm(true_delta) + 1e-12))
    if np.std(true_delta) > 0 and np.std(pred_delta) > 0:
        delta_corr = float(np.corrcoef(true_delta, pred_delta)[0, 1])
    else:
        delta_corr = float("nan")
    return {
        "terminal_rel_l2": terminal,
        "evolution_rel_l2": delta,
        "evolution_correlation": delta_corr,
        "gradient_rel_l2": gradient_rel_l2(prediction, target),
        "dynamics_ratio": float(
            np.linalg.norm(true_delta) / (np.linalg.norm(target) + 1e-12)
        ),
        "persistence_rel_l2": float(
            np.linalg.norm(initial - target) / (np.linalg.norm(target) + 1e-12)
        ),
    }


def aggregate_split_metrics(
    model: torch.nn.Module,
    samples: list[dict],
    sigma: float,
    target_mode: str = "terminal",
    selected_index: int | None = None,
) -> tuple[dict, np.ndarray | None]:
    records = []
    selected_prediction = None
    for index, sample in enumerate(samples):
        learned_prediction = deterministic_predict_sample(model, sample, sigma)
        target = raw_terminal_u(sample)
        initial = raw_initial_u(sample)
        initial_reference = branch_initial_u_reference(sample)
        prediction = (
            learned_prediction
            if target_mode == "terminal"
            else initial_reference + learned_prediction
        )
        record = field_metrics(prediction, target, initial)
        record["initial_reference_rel_l2"] = float(
            np.linalg.norm(initial_reference - initial)
            / (np.linalg.norm(initial) + 1e-12)
        )
        record["field_index"] = int(index)
        records.append(record)
        if selected_index is not None and index == selected_index:
            selected_prediction = prediction.astype(np.float32)
    terminal = np.array([r["terminal_rel_l2"] for r in records])
    evolution = np.array([r["evolution_rel_l2"] for r in records])
    correlations = np.array([r["evolution_correlation"] for r in records])
    gradients = np.array([r["gradient_rel_l2"] for r in records])
    summary = {
        "n_fields": len(records),
        "mean_terminal_rel_l2": float(terminal.mean()),
        "std_terminal_rel_l2": float(terminal.std(ddof=1)) if len(records) > 1 else 0.0,
        "median_terminal_rel_l2": float(np.median(terminal)),
        "mean_evolution_rel_l2": float(evolution.mean()),
        "mean_evolution_correlation": float(np.nanmean(correlations)),
        "mean_gradient_rel_l2": float(gradients.mean()),
        "per_field": records,
    }
    return summary, selected_prediction


def select_development_field(samples: list[dict]) -> tuple[int, dict]:
    """Target-only selection: field closest to the median dynamics ratio."""
    ratios = []
    for sample in samples:
        target = raw_terminal_u(sample)
        initial = raw_initial_u(sample)
        ratios.append(
            float(np.linalg.norm(target - initial) / (np.linalg.norm(target) + 1e-12))
        )
    ratios_array = np.asarray(ratios)
    median = float(np.median(ratios_array))
    index = int(np.argmin(np.abs(ratios_array - median)))
    sample = samples[index]
    return index, {
        "selection_rule": "target-only field closest to median ||u(T)-u0||/||u(T)||",
        "field_index": index,
        "path": sample["path"],
        "generator_index": generator_index(sample["path"]),
        "dynamics_ratio": float(ratios_array[index]),
        "median_dynamics_ratio": median,
    }


def grouped_single_field_prediction(
    model: PlainDeepONet,
    branch: torch.Tensor,
    coords: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    outputs = []
    model.eval()
    with torch.no_grad():
        branch_feature = model.branch_representation(branch, is_training=False)
        for start in range(0, coords.shape[0], batch_size):
            coord_batch = coords[start : start + batch_size]
            dummy = torch.zeros(
                (coord_batch.shape[0], 1), dtype=coords.dtype, device=coords.device
            )
            trunk_feature = model.trunk_representation(
                dummy, trunk_input=coord_batch, is_training=False
            )
            outputs.append(
                torch.sum(branch_feature * trunk_feature, dim=1)
                + model.output_bias.reshape(())
            )
    return torch.cat(outputs)


def run_single_field(args: argparse.Namespace) -> None:
    train_samples = load_split("train")
    sigma = training_sigma(train_samples)
    sample = train_samples[0]
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model = PlainDeepONet(
        p=int(sample["branch_input"].shape[0]),
        depth=3,
        branch_width=128,
        trunk_width=64,
        latent_dim=64,
        trunk_input_dim=2,
        dropout_rate=0.0,
    ).to(device)
    branch = torch.as_tensor(
        sample["branch_input"][None, :], dtype=torch.float32, device=device
    )
    coords = torch.as_tensor(sample["coords"], dtype=torch.float32, device=device)
    target = torch.as_tensor(sample["target"] / sigma, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
    rng = np.random.default_rng(args.seed + 17)
    best_rel = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = []
    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(coords.shape[0])
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), args.batch_size):
            chosen = torch.as_tensor(
                order[start : start + args.batch_size], dtype=torch.long, device=device
            )
            coord_batch = coords[chosen]
            target_batch = target[chosen]
            branch_feature = model.branch_representation(branch, is_training=True)
            dummy = torch.zeros(
                (coord_batch.shape[0], 1), dtype=torch.float32, device=device
            )
            trunk_feature = model.trunk_representation(
                dummy, trunk_input=coord_batch, is_training=True
            )
            prediction = (
                torch.sum(branch_feature * trunk_feature, dim=1)
                + model.output_bias.reshape(())
            )
            loss = torch.mean(torch.square(prediction - target_batch))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        full_prediction = grouped_single_field_prediction(
            model, branch, coords, args.eval_batch_size
        )
        rel = float(
            torch.linalg.vector_norm(full_prediction - target)
            / (torch.linalg.vector_norm(target) + 1e-12)
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_mse": epoch_loss / max(n_batches, 1),
                "full_rel_l2": rel,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        if rel < best_rel:
            best_rel = rel
            best_state = copy.deepcopy(model.state_dict())
        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(
                f"[single] epoch={epoch + 1:4d} relL2={rel:.6f} "
                f"best={best_rel:.6f}",
                flush=True,
            )
        if epoch + 1 >= 200 and best_rel <= args.early_stop_rel:
            print(f"[single] early-stop gate reached at epoch {epoch + 1}", flush=True)
            break
    model.load_state_dict(best_state)
    prediction = grouped_single_field_prediction(
        model, branch, coords, args.eval_batch_size
    ).cpu().numpy().astype(np.float64) * sigma
    target_raw = np.asarray(sample["target"], dtype=np.float64)
    initial = raw_initial_u(sample)
    metrics = field_metrics(prediction, target_raw, initial)
    metrics.update(
        {
            "best_full_rel_l2": best_rel,
            "elapsed_seconds": time.time() - started,
            "epochs_completed": len(history),
        }
    )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_ROOT / "single_field_overfit.npz",
        initial_u=initial.astype(np.float32),
        target=target_raw.astype(np.float32),
        prediction=prediction.astype(np.float32),
        history_json=np.asarray(json.dumps(history)),
        grid_shape=np.asarray([128, 128], dtype=np.int32),
    )
    torch.save(
        {"state_dict": model.state_dict(), "sigma": sigma},
        OUTPUT_ROOT / "single_field_overfit.pt",
    )
    write_json(
        OUTPUT_ROOT / "single_field_overfit.json",
        {
            "stage": "single-field full-grid overfit",
            "development_only": True,
            "sample_path": sample["path"],
            "generator_index": generator_index(sample["path"]),
            "seed": args.seed,
            "config": {
                "depth": 3,
                "branch_width": 128,
                "trunk_width": 64,
                "latent_dim": 64,
                "dropout": 0.0,
                "max_epochs": args.epochs,
                "batch_size": args.batch_size,
                "full_grid_queries": int(coords.shape[0]),
            },
            "target_sigma": sigma,
            "metrics": metrics,
            "history": history,
        },
    )
    print(json.dumps(metrics, indent=2), flush=True)


def build_dynamic_estimator(model_name: str, args: argparse.Namespace, trunk_dim: int):
    common = dict(
        depth=3,
        branch_width=128,
        trunk_width=args.trunk_width,
        latent_dim=args.latent_dim,
        dropout_rate=args.dropout,
        num_epoch=args.epochs,
        batch_size=args.batch_size,
        conformal_score="absolute",
        mc_samples=10,
        alpha=0.1,
        trunk_input_dim=trunk_dim,
        loader_seed=args.seed + 101,
        perform_calibration=False,
    )
    if model_name == "plain":
        return ConformalizedPlainDeepONetOperator(**common)
    return EffMapFASTOperator(
        penalty_kind="clipped",
        project_residual=True,
        choice_lambda=[args.fast_lambda],
        r_bar=8,
        sparsity=8,
        fast_variant=args.fast_variant,
        **common,
    )


def train_dynamic(
    model_name: str,
    estimator,
    train_samples: list[dict],
    tune_dataset: PDEOperatorDataset,
    args: argparse.Namespace,
) -> tuple[torch.nn.Module, list[dict], dict | None]:
    seed_everything(args.seed)
    branch_matrix = np.stack([s["branch_input"] for s in train_samples], axis=0)
    if model_name == "fast":
        if args.separate_scalar:
            estimator.dp_matrix, estimator.rs_matrix, estimator.preproc_info = (
                field_projection_with_separate_scalar(branch_matrix, estimator.r_bar)
            )
        else:
            estimator.dp_matrix, estimator.rs_matrix, estimator.preproc_info = (
                calculate_predefined_matrix_svd(
                    branch_matrix, estimator.r_bar, return_info=True
                )
            )
        factor_scale = float(args.factor_scale_multiplier)
        if factor_scale <= 0.0:
            raise ValueError("factor scale multiplier must be positive")
        if factor_scale != 1.0:
            estimator.dp_matrix = (
                np.asarray(estimator.dp_matrix, dtype=np.float32) * factor_scale
            )
            estimator.rs_matrix = (
                np.asarray(estimator.rs_matrix, dtype=np.float32) / factor_scale
            )
        estimator.preproc_info = {
            **estimator.preproc_info,
            "factor_scale_multiplier": factor_scale,
            "reconstruction_invariant_scaling": True,
        }
        requested_rank = estimator.r_bar
        estimator.r_bar = estimator.preproc_info["r_eff"]
        model = estimator._build_model(branch_matrix.shape[1])
        estimator.r_bar = requested_rank
        preproc = estimator.preproc_info
    else:
        model = estimator._build_model(branch_matrix.shape[1])
        preproc = None
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
    valid_loader = estimator._make_loader(tune_dataset, shuffle=False)
    best_valid = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history = []
    anneal_tau = getattr(estimator, "hp_tau", 0.01) * 10.0
    anneal_rate = (
        (getattr(estimator, "hp_tau", 0.01) * 10.0 - getattr(estimator, "hp_tau", 0.01))
        / max(args.epochs, 1)
    )
    for epoch in range(args.epochs):
        epoch_dataset = balanced_epoch_dataset(
            train_samples,
            total_points=args.train_points,
            schedule_seed=args.schedule_seed,
            epoch=epoch,
        )
        loader = data_loader(
            epoch_dataset,
            args.batch_size,
            seed=args.seed + 1009 * (epoch + 1),
        )
        if model_name == "fast":
            anneal_tau = max(estimator.hp_tau, anneal_tau - anneal_rate)
            train_loss = estimator._train_one_epoch(
                loader, model, optimizer, args.fast_lambda, anneal_tau
            )
        else:
            train_loss = estimator._train_one_epoch(loader, model, optimizer)
        scheduler.step()
        valid_mse = estimator._evaluate_mse(valid_loader, model)
        if valid_mse < best_valid:
            best_valid = valid_mse
            best_state = copy.deepcopy(model.state_dict())
        history.append(
            {
                "epoch": epoch + 1,
                "train_objective": float(train_loss),
                "tune_mse": float(valid_mse),
                "best_tune_mse": float(best_valid),
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(
                f"[{model_name}/seed{args.seed}] epoch={epoch + 1:4d} "
                f"train={train_loss:.6f} tune={valid_mse:.6f} "
                f"best={best_valid:.6f}",
                flush=True,
            )
    model.load_state_dict(best_state)
    estimator.model = model
    estimator.best_tune_mse = best_valid
    if model_name == "fast":
        estimator.best_lambda = args.fast_lambda
    return model, history, preproc


def run_dynamic(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    split_names = ["train", "tune"]
    if args.evaluation == "development":
        split_names.extend(["test", "test_ext"])
    elif args.evaluation == "final":
        split_names.append("test_final")
    else:
        split_names.append("test_accuracy_v2")
    splits = {name: load_split(name) for name in split_names}
    train_pool_size = len(splits["train"])
    splits["train"] = nested_training_subset(
        splits["train"], args.train_fields, args.train_subset_seed
    )
    prepare_coordinate_features(
        splits,
        fourier_order=args.fourier_order,
        periodic_grid=args.periodic_grid,
        fourier_only=args.fourier_only,
    )
    scalar_preprocessing = (
        standardize_terminal_branch_scalar(splits) if args.separate_scalar else None
    )
    development = (
        splits["test"] + splits["test_ext"]
        if args.evaluation == "development"
        else (
            splits["test_final"]
            if args.evaluation == "final"
            else splits["test_accuracy_v2"]
        )
    )
    selected_index, selection = select_development_field(development)
    prepare_learning_targets(splits, args.target_mode)
    sigma = training_sigma(splits["train"])
    normalize_targets(splits, sigma)
    protocol_path = OUTPUT_ROOT / "DYNAMIC_PROTOCOL.json"
    protocol = {
        "status": f"{args.evaluation} protocol",
        "confirmatory_access": args.evaluation != "development",
        "data_root": str(DATA_ROOT),
        "train_pool_fields": train_pool_size,
        "train_fields": len(splits["train"]),
        "train_subset_seed": args.train_subset_seed,
        "train_subset_paths": [sample["path"] for sample in splits["train"]],
        "tune_fields": len(splits["tune"]),
        "development_fields": len(development),
        "train_points_per_epoch": args.train_points,
        "schedule_seed": args.schedule_seed,
        "epochs": args.epochs,
        "dropout": args.dropout,
        "trunk_width": args.trunk_width,
        "latent_dim": args.latent_dim,
        "fast_lambda": args.fast_lambda,
        "fast_variant": args.fast_variant,
        "factor_scale_multiplier": args.factor_scale_multiplier,
        "separate_scalar": args.separate_scalar,
        "scalar_preprocessing": scalar_preprocessing,
        "target_mode": args.target_mode,
        "fourier_order": args.fourier_order,
        "fourier_only": args.fourier_only,
        "periodic_grid": args.periodic_grid,
        "increment_reference": (
            "bilinear interpolation of the 64x64 branch u0 sensors"
            if args.target_mode == "increment"
            else None
        ),
        "display_field": selection,
    }
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text(encoding="utf-8"))
        comparable = {key: existing.get(key) for key in protocol if key != "status"}
        requested = {key: protocol.get(key) for key in protocol if key != "status"}
        if comparable != requested:
            raise ValueError(
                "DYNAMIC_PROTOCOL.json exists with different settings; use a new output directory"
            )
    else:
        write_json(protocol_path, protocol)

    tune_full = PDEOperatorDataset(splits["tune"])
    tune_dataset = fixed_subsample(tune_full, args.tune_points, seed=0)
    trunk_dim = int(splits["train"][0]["coords"].shape[1])
    estimator = build_dynamic_estimator(args.model, args, trunk_dim)
    started = time.time()
    model, history, preproc = train_dynamic(
        args.model, estimator, splits["train"], tune_dataset, args
    )
    train_summary, _ = aggregate_split_metrics(
        model, splits["train"], sigma, target_mode=args.target_mode
    )
    tune_summary, _ = aggregate_split_metrics(
        model, splits["tune"], sigma, target_mode=args.target_mode
    )
    dev_summary, selected_prediction = aggregate_split_metrics(
        model,
        development,
        sigma,
        target_mode=args.target_mode,
        selected_index=selected_index,
    )
    if selected_prediction is None:
        raise RuntimeError("selected development prediction was not captured")
    selected_sample = development[selected_index]
    selected_target = raw_terminal_u(selected_sample)
    selected_initial = raw_initial_u(selected_sample)
    selected_metrics = field_metrics(
        selected_prediction.astype(np.float64), selected_target, selected_initial
    )
    all_predictions = []
    all_targets = []
    for sample in development:
        learned_prediction = deterministic_predict_sample(model, sample, sigma)
        prediction = (
            learned_prediction
            if args.target_mode == "terminal"
            else branch_initial_u_reference(sample) + learned_prediction
        )
        all_predictions.append(prediction.astype(np.float32))
        all_targets.append(raw_terminal_u(sample).astype(np.float32))
    stem = f"dynamic_{args.model}_seed{args.seed}"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_ROOT / f"{stem}.npz",
        initial_u=selected_initial.astype(np.float32),
        target=selected_target.astype(np.float32),
        prediction=selected_prediction.astype(np.float32),
        terminal_errors=np.asarray(
            [r["terminal_rel_l2"] for r in dev_summary["per_field"]],
            dtype=np.float32,
        ),
        evolution_errors=np.asarray(
            [r["evolution_rel_l2"] for r in dev_summary["per_field"]],
            dtype=np.float32,
        ),
        grid_shape=np.asarray([128, 128], dtype=np.int32),
        predictions=np.stack(all_predictions),
        targets=np.stack(all_targets),
        paths=np.asarray([sample["path"] for sample in development]),
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "sigma": sigma,
            "preproc": preproc,
        },
        OUTPUT_ROOT / f"{stem}.pt",
    )
    payload = {
        "stage": f"dynamic-coordinate {args.evaluation} evaluation",
        "development_only": args.evaluation == "development",
        "confirmatory_access": args.evaluation != "development",
        "model": args.model,
        "seed": args.seed,
        "config": protocol,
        "target_sigma": sigma,
        "best_tune_mse": float(estimator.best_tune_mse),
        "elapsed_seconds": time.time() - started,
        "preprocessing": preproc,
        "selected_field_metrics": selected_metrics,
        "train": train_summary,
        "tune": tune_summary,
        "development": dev_summary,
        "history": history,
    }
    write_json(OUTPUT_ROOT / f"{stem}.json", payload)
    print(
        json.dumps(
            {
                "model": args.model,
                "seed": args.seed,
                "train": train_summary["mean_terminal_rel_l2"],
                "tune": tune_summary["mean_terminal_rel_l2"],
                "development": dev_summary["mean_terminal_rel_l2"],
                "selected": selected_metrics,
                "elapsed_seconds": payload["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )


def draw_field(
    axis: plt.Axes,
    values: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
):
    image = axis.imshow(
        np.asarray(values).reshape(128, 128).T,
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    axis.set_title(title, pad=3)
    axis.set_xticks([])
    axis.set_yticks([])
    return image


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT_ROOT / f"{stem}.pdf",
        dpi=500,
        bbox_inches="tight",
        metadata={"Title": stem, "Subject": "NSE development diagnostic"},
    )
    fig.savefig(OUTPUT_ROOT / f"{stem}.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_single() -> dict:
    path = OUTPUT_ROOT / "single_field_overfit.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        initial = np.asarray(archive["initial_u"], dtype=np.float64)
        target = np.asarray(archive["target"], dtype=np.float64)
        prediction = np.asarray(archive["prediction"], dtype=np.float64)
        history = json.loads(str(np.asarray(archive["history_json"]).item()))
    delta_true = target - initial
    delta_pred = prediction - initial
    error = np.abs(prediction - target)
    terminal_bound = max(np.max(np.abs(initial)), np.max(np.abs(target)), np.max(np.abs(prediction)))
    delta_bound = max(np.max(np.abs(delta_true)), np.max(np.abs(delta_pred)))
    error_max = np.max(error)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.65), layout="constrained")
    terminal_image = draw_field(axes[0, 0], initial, "RdBu_r", -terminal_bound, terminal_bound, r"Initial $u_0$")
    draw_field(axes[0, 1], target, "RdBu_r", -terminal_bound, terminal_bound, r"Ground truth $u(T)$")
    draw_field(axes[0, 2], prediction, "RdBu_r", -terminal_bound, terminal_bound, r"Plain overfit $\hat u(T)$")
    delta_image = draw_field(axes[1, 0], delta_true, "RdBu_r", -delta_bound, delta_bound, r"True change $u(T)-u_0$")
    draw_field(axes[1, 1], delta_pred, "RdBu_r", -delta_bound, delta_bound, r"Predicted change $\hat u(T)-u_0$")
    error_image = draw_field(axes[1, 2], error, "magma", 0.0, error_max, "Absolute error")
    fig.colorbar(terminal_image, ax=axes[0, :], shrink=0.75, pad=0.02, label="Horizontal velocity")
    fig.colorbar(delta_image, ax=axes[1, :2], shrink=0.75, pad=0.02, label="Velocity change")
    fig.colorbar(error_image, ax=axes[1, 2], shrink=0.75, pad=0.02, label="Absolute error")
    save_figure(fig, "single_field_overfit_comparison")

    fig, axis = plt.subplots(figsize=(5.4, 3.2), layout="constrained")
    epochs = [item["epoch"] for item in history]
    values = [item["full_rel_l2"] for item in history]
    axis.semilogy(epochs, values, color="#c74747", linewidth=1.7)
    axis.axhline(0.03, color="#315a9b", linestyle="--", linewidth=1.0, label="3% gate")
    axis.set_xlabel("Epoch")
    axis.set_ylabel(r"Full-grid relative $L_2$")
    axis.grid(alpha=0.22)
    axis.legend(frameon=False)
    save_figure(fig, "single_field_overfit_learning_curve")
    return field_metrics(prediction, target, initial)


def load_dynamic_ensemble(model: str) -> dict:
    paths = sorted(OUTPUT_ROOT.glob(f"dynamic_{model}_seed*.npz"))
    if not paths:
        raise FileNotFoundError(f"no dynamic {model} artifacts")
    predictions = []
    initial = target = None
    seeds = []
    seed_metrics = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            current_initial = np.asarray(archive["initial_u"], dtype=np.float64)
            current_target = np.asarray(archive["target"], dtype=np.float64)
            predictions.append(np.asarray(archive["prediction"], dtype=np.float64))
        if initial is None:
            initial, target = current_initial, current_target
        elif not (np.allclose(initial, current_initial) and np.allclose(target, current_target)):
            raise ValueError("dynamic artifacts use different display fields")
        seed_match = re.search(r"seed(\d+)$", path.stem)
        seeds.append(int(seed_match.group(1)) if seed_match else -1)
        seed_metrics.append(field_metrics(predictions[-1], target, initial))
    stack = np.stack(predictions, axis=0)
    ensemble = stack.mean(axis=0)
    return {
        "initial": initial,
        "target": target,
        "stack": stack,
        "prediction": ensemble,
        "seeds": seeds,
        "seed_metrics": seed_metrics,
        "ensemble_metrics": field_metrics(ensemble, target, initial),
    }


def plot_dynamic() -> dict:
    plain = load_dynamic_ensemble("plain")
    fast = load_dynamic_ensemble("fast")
    if not (np.allclose(plain["initial"], fast["initial"]) and np.allclose(plain["target"], fast["target"])):
        raise ValueError("Plain and FAST display fields differ")
    initial = plain["initial"]
    target = plain["target"]
    predictions = {"plain": plain["prediction"], "fast": fast["prediction"]}
    true_delta = target - initial
    deltas = {name: prediction - initial for name, prediction in predictions.items()}
    errors = {name: np.abs(prediction - target) for name, prediction in predictions.items()}
    terminal_bound = max(
        np.max(np.abs(target)),
        np.max(np.abs(predictions["plain"])),
        np.max(np.abs(predictions["fast"])),
    )
    delta_bound = max(
        np.max(np.abs(true_delta)),
        np.max(np.abs(deltas["plain"])),
        np.max(np.abs(deltas["fast"])),
    )
    error_max = max(np.max(errors["plain"]), np.max(errors["fast"]))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 3, figsize=(7.15, 7.1), layout="constrained")
    terminal_image = draw_field(axes[0, 0], target, "RdBu_r", -terminal_bound, terminal_bound, "Ground truth")
    draw_field(axes[0, 1], predictions["plain"], "RdBu_r", -terminal_bound, terminal_bound, "Plain DeepONet")
    draw_field(axes[0, 2], predictions["fast"], "RdBu_r", -terminal_bound, terminal_bound, "FAST-DeepONet")
    delta_image = draw_field(axes[1, 0], true_delta, "RdBu_r", -delta_bound, delta_bound, "True evolution")
    draw_field(axes[1, 1], deltas["plain"], "RdBu_r", -delta_bound, delta_bound, "Plain evolution")
    draw_field(axes[1, 2], deltas["fast"], "RdBu_r", -delta_bound, delta_bound, "FAST evolution")
    draw_field(axes[2, 0], initial, "RdBu_r", -terminal_bound, terminal_bound, r"Initial field $u_0$")
    error_image = draw_field(axes[2, 1], errors["plain"], "magma", 0.0, error_max, "Plain absolute error")
    draw_field(axes[2, 2], errors["fast"], "magma", 0.0, error_max, "FAST absolute error")
    fig.colorbar(terminal_image, ax=axes[0, :], shrink=0.72, pad=0.015, label="Terminal horizontal velocity")
    fig.colorbar(delta_image, ax=axes[1, :], shrink=0.72, pad=0.015, label="Evolution increment")
    fig.colorbar(error_image, ax=axes[2, 1:], shrink=0.72, pad=0.015, label="Absolute error")
    save_figure(fig, "dynamic_resampling_plain_fast_comparison")
    return {"plain": plain, "fast": fast}


def plot_all() -> None:
    single_metrics = plot_single()
    dynamic = plot_dynamic()
    protocol = json.loads((OUTPUT_ROOT / "DYNAMIC_PROTOCOL.json").read_text(encoding="utf-8"))
    current_plain = json.loads(
        (AUDIT_ROOT / "results/nse_divfree_v2/dev_nse_plain.json").read_text(encoding="utf-8")
    )
    current_fast = json.loads(
        (AUDIT_ROOT / "results/nse_divfree_v2/dev_nse_fast.json").read_text(encoding="utf-8")
    )
    dynamic_json = {}
    for model in ("plain", "fast"):
        paths = sorted(OUTPUT_ROOT.glob(f"dynamic_{model}_seed*.json"))
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        values = [run["development"]["mean_terminal_rel_l2"] for run in runs]
        dynamic_json[model] = {
            "seeds": [run["seed"] for run in runs],
            "development_rel_l2": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "selected_field_ensemble": dynamic[model]["ensemble_metrics"],
        }
    current = {
        "plain": float(current_plain["mean_test_rel_l2"]),
        "fast": float(current_fast["mean_test_rel_l2"]),
    }
    improvement = {
        model: float((current[model] - dynamic_json[model]["mean"]) / current[model])
        for model in ("plain", "fast")
    }
    fast_over_plain = float(
        (dynamic_json["plain"]["mean"] - dynamic_json["fast"]["mean"])
        / dynamic_json["plain"]["mean"]
    )
    report = {
        "status": "development-only exploratory diagnostic",
        "single_field": single_metrics,
        "protocol": protocol,
        "current_fixed_query_development_mean": current,
        "dynamic_resampling": dynamic_json,
        "relative_improvement_over_current": improvement,
        "dynamic_fast_advantage_over_plain": fast_over_plain,
    }
    write_json(OUTPUT_ROOT / "SUMMARY.json", report)
    single_pass = single_metrics["terminal_rel_l2"] <= 0.03
    plain_gate = improvement["plain"] >= 0.10
    fast_gate = improvement["fast"] > 0.0
    gap_gate = fast_over_plain >= 0.05
    lines = [
        "# NSE backbone underfitting diagnostic",
        "",
        "This report is development-only. The confirmatory continuation stream was not opened.",
        "",
        "## Single-field full-grid overfit",
        "",
        f"- Terminal relative L2: {single_metrics['terminal_rel_l2']:.5f}",
        f"- Evolution-relative L2: {single_metrics['evolution_rel_l2']:.5f}",
        f"- Evolution correlation: {single_metrics['evolution_correlation']:.5f}",
        f"- Gate <= 0.03: {'PASS' if single_pass else 'FAIL'}",
        "",
        "## Dynamic-coordinate pilot",
        "",
        "| Model | Current fixed-query dev | Dynamic dev mean | Relative change |",
        "|---|---:|---:|---:|",
        f"| Plain | {current['plain']:.5f} | {dynamic_json['plain']['mean']:.5f} | {improvement['plain']:+.1%} |",
        f"| FAST | {current['fast']:.5f} | {dynamic_json['fast']['mean']:.5f} | {improvement['fast']:+.1%} |",
        "",
        f"Dynamic FAST advantage over Plain: {fast_over_plain:.1%}.",
        "",
        "## Prespecified pilot gates",
        "",
        f"- Plain improves by at least 10%: {'PASS' if plain_gate else 'FAIL'}",
        f"- FAST improves over its current protocol: {'PASS' if fast_gate else 'FAIL'}",
        f"- FAST retains at least a 5% mean advantage: {'PASS' if gap_gate else 'FAIL'}",
        "",
        "A paper-level protocol change requires freezing the selected development protocol and evaluating a fresh continuation stream once.",
    ]
    (OUTPUT_ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["single", "dynamic", "plot"], required=True)
    parser.add_argument("--model", choices=["plain", "fast"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--eval_batch_size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--train_points", type=int, default=8192)
    parser.add_argument(
        "--train_fields",
        type=int,
        default=60,
        help="nested target-blind subset size from the existing 60-field pool",
    )
    parser.add_argument(
        "--train_subset_seed",
        type=int,
        default=20260716,
        help="fixed permutation seed used to construct nested training subsets",
    )
    parser.add_argument("--tune_points", type=int, default=4096)
    parser.add_argument("--schedule_seed", type=int, default=20260715)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--trunk_width", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--fast_lambda", type=float, default=0.01)
    parser.add_argument("--factor_scale_multiplier", type=float, default=1.0)
    parser.add_argument(
        "--fast_variant", choices=["full", "factor_only"], default="full"
    )
    parser.add_argument(
        "--separate_scalar",
        action="store_true",
        help="standardize viscosity and keep it outside the field spectral scaling",
    )
    parser.add_argument("--target_mode", choices=["terminal", "increment"], default="terminal")
    parser.add_argument("--fourier_order", type=int, default=0)
    parser.add_argument("--fourier_only", action="store_true")
    parser.add_argument("--periodic_grid", action="store_true")
    parser.add_argument(
        "--evaluation",
        choices=["development", "final", "accuracy_v2"],
        default="development",
    )
    parser.add_argument("--early_stop_rel", type=float, default=0.01)
    args = parser.parse_args()
    if args.stage == "dynamic" and args.model is None:
        parser.error("--model is required for --stage dynamic")
    return args


def main() -> None:
    args = parse_args()
    if args.stage == "single":
        run_single_field(args)
    elif args.stage == "dynamic":
        run_dynamic(args)
    else:
        plot_all()


if __name__ == "__main__":
    main()
