#!/usr/bin/env python3
"""Development/final evaluation runner for the Darcy and wave benchmarks.

The development mode uses only train, tune, test, and test_ext.  The final
mode is intended only after a configuration is frozen and evaluates test_final.
Predictions for every evaluation field are retained for paper figures.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT = REPO_ROOT
REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_ROOT = REPO_ROOT / "fastnn"
sys.path.insert(0, str(AUDIT_ROOT))

from data.pde_operator_data import PDEOperatorDataset, load_pde_operator_sample  # noqa: E402
from fast_pde_deeponet_effmap import EffMapFASTOperator  # noqa: E402
from plain_pde_deeponet_estimator import ConformalizedPlainDeepONetOperator  # noqa: E402
from spectral_preprocessing_v2 import calculate_predefined_matrix_svd  # noqa: E402


CASES = {
    "darcy": {
        "root": PROJECT / "optB_darcy_inc_60_10_20_10",
        "r_bar": 16,
        "sparsity": 16,
        "field_label": "Pressure head",
    },
    "wave": {
        "root": PROJECT / "optB_wave_sc_60_10_20_10",
        "r_bar": 16,
        "sparsity": 16,
        "field_label": "Time-integrated squared amplitude",
    },
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def seed_everything(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def load_split(root: Path, split: str, target_key: str = "last_value") -> list[dict]:
    files = sorted(glob.glob(str(root / split / "*.npz")))
    if not files:
        raise FileNotFoundError(root / split)
    samples = [
        load_pde_operator_sample(
            path,
            branch_field_keys=["init_value"],
            branch_scalar_keys=[],
            target_key=target_key,
            coord_keys=[],
            branch_downsample_shape=None,
        )
        for path in files
    ]
    for sample in samples:
        sample["raw_target"] = np.asarray(sample["target"], dtype=np.float32).copy()
    return samples


def prepare_coordinates(
    splits: dict[str, list[dict]], case: str, mode: str, fourier_order: int
) -> None:
    """Use output-query coordinates consistent with each numerical solver."""
    for samples in splits.values():
        for sample in samples:
            nx, ny = sample["shape"]
            if case == "darcy":
                # Stored first/last rows and columns are Dirichlet boundaries.
                x = np.linspace(0.0, 1.0, nx, dtype=np.float32)
                y = np.linspace(0.0, 1.0, ny, dtype=np.float32)
            else:
                # The periodic wave generator defines all arrays at cell centers.
                x = (np.arange(nx, dtype=np.float32) + 0.5) / float(nx)
                y = (np.arange(ny, dtype=np.float32) + 0.5) / float(ny)
            xx, yy = np.meshgrid(x, y, indexing="ij")
            coordinates = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
            features: list[np.ndarray] = []
            if mode in ("raw", "raw_fourier"):
                features.append(coordinates)
            if mode in ("fourier", "raw_fourier"):
                for frequency in range(1, int(fourier_order) + 1):
                    angle = 2.0 * np.pi * float(frequency) * coordinates
                    features.extend([np.sin(angle), np.cos(angle)])
            if not features:
                raise ValueError("empty coordinate representation")
            sample["coords"] = np.concatenate(features, axis=1).astype(np.float32)


def prepare_branch_inputs(
    splits: dict[str, list[dict]], case: str, transform: str
) -> None:
    if transform == "none":
        return
    if transform != "wave_minus_one" or case != "wave":
        raise ValueError(f"invalid branch transform {transform!r} for {case}")
    for samples in splits.values():
        for sample in samples:
            sample["branch_input"] = (
                np.asarray(sample["branch_input"], dtype=np.float32) - 1.0
            ).astype(np.float32)


def fixed_subsample(dataset: PDEOperatorDataset, count: int, seed: int) -> PDEOperatorDataset:
    if count <= 0 or count >= len(dataset.index):
        return dataset
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(dataset.index), count, replace=False))
    result = PDEOperatorDataset(dataset.samples)
    result.index = [dataset.index[int(index)] for index in chosen]
    return result


def balanced_epoch_dataset(
    samples: list[dict], total_points: int, schedule_seed: int, epoch: int
) -> PDEOperatorDataset:
    n_fields = len(samples)
    n_coords = int(samples[0]["coords"].shape[0])
    if total_points > n_fields * n_coords:
        raise ValueError("training query budget exceeds the full grid")
    base, remainder = divmod(total_points, n_fields)
    rng = np.random.default_rng(int(schedule_seed) + int(epoch))
    order = rng.permutation(n_fields)
    counts = np.full(n_fields, base, dtype=np.int64)
    counts[order[:remainder]] += 1
    indices = [
        np.sort(rng.choice(n_coords, int(count), replace=False)).astype(np.int64)
        for count in counts
    ]
    return PDEOperatorDataset(samples, coord_indices_per_sample=indices)


def make_loader(dataset: PDEOperatorDataset, batch_size: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=min(int(batch_size), len(dataset)),
        shuffle=True,
        generator=generator,
    )


def build_estimator(args: argparse.Namespace, trunk_dimension: int):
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
        trunk_input_dim=trunk_dimension,
        loader_seed=args.seed + 101,
        perform_calibration=False,
    )
    if args.model == "plain":
        return ConformalizedPlainDeepONetOperator(**common)
    configuration = CASES[args.case]
    factor_rank = (
        int(args.factor_rank)
        if int(args.factor_rank) > 0
        else int(configuration["r_bar"])
    )
    residual_width = (
        int(args.residual_width)
        if int(args.residual_width) > 0
        else int(configuration["sparsity"])
    )
    return EffMapFASTOperator(
        penalty_kind="clipped",
        choice_lambda=[args.fast_lambda],
        fast_variant="factor_only" if args.model == "factor" else "full",
        project_residual=True,
        r_bar=factor_rank,
        sparsity=residual_width,
        **common,
    )


def build_model(args: argparse.Namespace, estimator, train_samples: list[dict]):
    branch_matrix = np.stack(
        [sample["branch_input"] for sample in train_samples], axis=0
    )
    preprocessing = None
    if args.model != "plain":
        estimator.dp_matrix, estimator.rs_matrix, estimator.preproc_info = (
            calculate_predefined_matrix_svd(
                branch_matrix, estimator.r_bar, return_info=True
            )
        )
        scale_multiplier = float(args.factor_scale_multiplier)
        if scale_multiplier <= 0.0:
            raise ValueError("factor scale multiplier must be positive")
        estimator.dp_matrix = (
            np.asarray(estimator.dp_matrix, dtype=np.float32) * scale_multiplier
        )
        estimator.rs_matrix = (
            np.asarray(estimator.rs_matrix, dtype=np.float32) / scale_multiplier
        )
        estimator.preproc_info = {
            **estimator.preproc_info,
            "factor_scale_multiplier": scale_multiplier,
            "reconstruction_invariant_scaling": True,
        }
        requested_rank = estimator.r_bar
        estimator.r_bar = int(estimator.preproc_info["r_eff"])
        model = estimator._build_model(branch_matrix.shape[1])
        estimator.r_bar = requested_rank
        preprocessing = estimator.preproc_info
    else:
        model = estimator._build_model(branch_matrix.shape[1])
    return model, preprocessing


def train(
    args: argparse.Namespace,
    estimator,
    model: torch.nn.Module,
    train_samples: list[dict],
    tune_dataset: PDEOperatorDataset,
) -> list[dict]:
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
    tune_loader = estimator._make_loader(tune_dataset, shuffle=False)
    best_tune = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict] = []
    tau = float(getattr(estimator, "hp_tau", 0.01)) * 10.0
    tau_rate = 9.0 * float(getattr(estimator, "hp_tau", 0.01)) / max(args.epochs, 1)
    for epoch in range(args.epochs):
        epoch_dataset = balanced_epoch_dataset(
            train_samples, args.train_points, args.schedule_seed, epoch
        )
        loader = make_loader(
            epoch_dataset, args.batch_size, args.seed + 1009 * (epoch + 1)
        )
        if args.model == "plain":
            objective = estimator._train_one_epoch(loader, model, optimizer)
        else:
            tau = max(float(estimator.hp_tau), tau - tau_rate)
            objective = estimator._train_one_epoch(
                loader, model, optimizer, args.fast_lambda, tau
            )
        scheduler.step()
        tune_mse = float(estimator._evaluate_mse(tune_loader, model))
        if tune_mse < best_tune:
            best_tune = tune_mse
            best_state = copy.deepcopy(model.state_dict())
        history.append(
            {
                "epoch": epoch + 1,
                "train_objective": float(objective),
                "tune_mse": tune_mse,
                "best_tune_mse": best_tune,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if epoch == 0 or (epoch + 1) % 25 == 0:
            print(
                f"[{args.case}/{args.model}/seed{args.seed}] epoch={epoch + 1:4d} "
                f"train={objective:.6f} tune={tune_mse:.6f} best={best_tune:.6f}",
                flush=True,
            )
    model.load_state_dict(best_state)
    estimator.model = model
    estimator.best_tune_mse = best_tune
    return history


def predict_sample(
    model: torch.nn.Module, sample: dict, target_sigma: float, batch_size: int
) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    branch = torch.as_tensor(
        sample["branch_input"][None, :], dtype=torch.float32, device=device
    )
    coordinates = torch.as_tensor(
        sample["coords"], dtype=torch.float32, device=device
    )
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        branch_feature = model.branch_representation(branch, is_training=False)
        for start in range(0, coordinates.shape[0], batch_size):
            coordinate_batch = coordinates[start : start + batch_size]
            dummy = torch.zeros(
                (coordinate_batch.shape[0], 1), dtype=torch.float32, device=device
            )
            trunk_feature = model.trunk_representation(
                dummy, trunk_input=coordinate_batch, is_training=False
            )
            prediction = (
                torch.sum(branch_feature * trunk_feature, dim=1)
                + model.output_bias.reshape(())
            )
            outputs.append(prediction.detach().cpu().numpy())
    return np.concatenate(outputs).astype(np.float64) * float(target_sigma)


def evaluate_fields(
    model: torch.nn.Module,
    samples: list[dict],
    target_sigma: float,
    target_mean: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    predictions = []
    targets = []
    errors = []
    for sample in samples:
        learned_prediction = predict_sample(model, sample, target_sigma, batch_size)
        prediction = np.asarray(target_mean, dtype=np.float64) + learned_prediction
        target = np.asarray(sample["raw_target"], dtype=np.float64)
        error = float(
            np.linalg.norm(prediction - target)
            / (np.linalg.norm(target) + 1.0e-12)
        )
        predictions.append(prediction.astype(np.float32))
        targets.append(target.astype(np.float32))
        errors.append(error)
    return (
        np.stack(predictions),
        np.stack(targets),
        np.asarray(errors, dtype=np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--model", choices=["plain", "fast", "factor"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--evaluation",
        choices=["development", "final", "accuracy_v2"],
        default="development",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--eval_batch_size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--train_points", type=int, default=8192)
    parser.add_argument("--tune_points", type=int, default=4096)
    parser.add_argument(
        "--train_fields",
        type=int,
        default=0,
        help=(
            "optional deterministic operator-level subset of the 60 training "
            "fields; 0 keeps the full training split"
        ),
    )
    parser.add_argument("--train_subset_seed", type=int, default=20260716)
    parser.add_argument("--schedule_seed", type=int, default=20260715)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--trunk_width", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--fast_lambda", type=float, default=0.01)
    parser.add_argument("--factor_scale_multiplier", type=float, default=1.0)
    parser.add_argument(
        "--factor_rank",
        type=int,
        default=0,
        help="override the case-default spectral rank; 0 keeps the default",
    )
    parser.add_argument(
        "--residual_width",
        type=int,
        default=0,
        help="override the case-default residual projection width; 0 keeps the default",
    )
    parser.add_argument(
        "--target_key",
        choices=[
            "last_value",
            "terminal_u",
            "late_energy_t025",
            "late_energy_t050",
            "late_energy_t070",
        ],
        default="last_value",
        help="NPZ field used as the operator target",
    )
    parser.add_argument("--coord_mode", choices=["raw", "fourier", "raw_fourier"], required=True)
    parser.add_argument("--fourier_order", type=int, default=4)
    parser.add_argument(
        "--target_centering", choices=["none", "train_mean"], default="train_mean"
    )
    parser.add_argument(
        "--branch_transform", choices=["none", "wave_minus_one"], default="none"
    )
    parser.add_argument("--output_root", type=Path, required=True)
    args = parser.parse_args()

    if args.model == "factor" and args.fast_lambda != 0.0:
        raise ValueError("factor-only must use --fast_lambda 0")
    if args.target_key != "last_value" and args.case != "wave":
        raise ValueError(f"{args.target_key} is defined only for the wave benchmark")
    if args.factor_rank < 0 or args.residual_width < 0:
        raise ValueError("rank and residual width overrides must be nonnegative")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)

    root = CASES[args.case]["root"]
    required_splits = ["train", "tune"]
    if args.evaluation == "development":
        required_splits.extend(["test", "test_ext"])
    elif args.evaluation == "final":
        required_splits.append("test_final")
    else:
        required_splits.append("test_accuracy_v2")
    splits = {
        name: load_split(root, name, target_key=args.target_key)
        for name in required_splits
    }
    original_train_count = len(splits["train"])
    selected_train_indices = np.arange(original_train_count, dtype=np.int64)
    if args.train_fields:
        if not (2 <= args.train_fields <= original_train_count):
            raise ValueError(
                f"--train_fields must be between 2 and {original_train_count}"
            )
        subset_rng = np.random.default_rng(args.train_subset_seed)
        selected_train_indices = np.sort(
            subset_rng.permutation(original_train_count)[: args.train_fields]
        )
        splits["train"] = [
            splits["train"][int(index)] for index in selected_train_indices
        ]
    prepare_coordinates(splits, args.case, args.coord_mode, args.fourier_order)
    prepare_branch_inputs(splits, args.case, args.branch_transform)
    evaluation_samples = (
        splits["test"] + splits["test_ext"]
        if args.evaluation == "development"
        else (
            splits["test_final"]
            if args.evaluation == "final"
            else splits["test_accuracy_v2"]
        )
    )

    target_mean = (
        np.mean(
            np.stack([sample["raw_target"] for sample in splits["train"]]), axis=0
        ).astype(np.float32)
        if args.target_centering == "train_mean"
        else np.zeros_like(splits["train"][0]["raw_target"], dtype=np.float32)
    )
    target_sigma = float(
        np.std(
            np.concatenate(
                [sample["raw_target"] - target_mean for sample in splits["train"]]
            )
        )
    )
    for samples in splits.values():
        for sample in samples:
            sample["target"] = (
                (
                    np.asarray(sample["raw_target"], dtype=np.float32)
                    - target_mean
                )
                / target_sigma
            ).astype(np.float32)

    mean_baseline_errors = np.asarray(
        [
            np.linalg.norm(np.asarray(sample["raw_target"]) - target_mean)
            / (np.linalg.norm(np.asarray(sample["raw_target"])) + 1.0e-12)
            for sample in evaluation_samples
        ],
        dtype=np.float64,
    )

    tune_full = PDEOperatorDataset(splits["tune"])
    tune_dataset = fixed_subsample(tune_full, args.tune_points, seed=0)
    trunk_dimension = int(splits["train"][0]["coords"].shape[1])
    estimator = build_estimator(args, trunk_dimension)
    model, preprocessing = build_model(args, estimator, splits["train"])
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
    started = time.time()
    history = train(args, estimator, model, splits["train"], tune_dataset)
    predictions, targets, errors = evaluate_fields(
        model, evaluation_samples, target_sigma, target_mean, args.eval_batch_size
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    lambda_tag = "none" if args.model == "plain" else f"{args.fast_lambda:g}"
    scale_tag = (
        "none" if args.model == "plain" else f"{args.factor_scale_multiplier:g}"
    )
    train_tag = "" if not args.train_fields else f"_n{len(splits['train'])}"
    target_tag = "" if args.target_key == "last_value" else f"_{args.target_key}"
    representation_tag = ""
    if args.model != "plain" and (
        args.target_key != "last_value"
        or args.factor_rank > 0
        or args.residual_width > 0
    ):
        representation_tag = f"_r{int(estimator.r_bar)}"
        if args.model == "fast":
            representation_tag += f"_s{int(estimator.sparsity)}"
    stem = (
        f"{args.case}_{args.model}{target_tag}{representation_tag}"
        f"_lambda{lambda_tag}_scale{scale_tag}"
        f"{train_tag}_seed{args.seed}"
    )
    np.savez_compressed(
        args.output_root / f"{stem}.npz",
        predictions=predictions,
        targets=targets,
        errors=errors,
        paths=np.asarray([sample["path"] for sample in evaluation_samples]),
        grid_shape=np.asarray(evaluation_samples[0]["shape"], dtype=np.int32),
        target_mean=target_mean.astype(np.float32),
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "target_sigma": target_sigma,
            "target_mean": target_mean.astype(np.float32),
            "preprocessing": preprocessing,
        },
        args.output_root / f"{stem}.pt",
    )
    best_record = min(history, key=lambda record: record["tune_mse"])
    payload = {
        "status": f"{args.evaluation}-only structured-PDE run",
        "confirmatory_access": args.evaluation != "development",
        "case": args.case,
        "model": args.model,
        "seed": args.seed,
        "configuration": {
            "data_root": str(root),
            "evaluation": args.evaluation,
            "train_fields": len(splits["train"]),
            "original_train_fields": original_train_count,
            "train_subset_seed": (
                None if not args.train_fields else args.train_subset_seed
            ),
            "selected_original_train_indices": selected_train_indices.tolist(),
            "tune_fields": len(splits["tune"]),
            "evaluation_fields": len(evaluation_samples),
            "epochs": args.epochs,
            "train_points_per_epoch": args.train_points,
            "tune_points": args.tune_points,
            "schedule_seed": args.schedule_seed,
            "dropout": args.dropout,
            "trunk_width": args.trunk_width,
            "latent_dim": args.latent_dim,
            "coord_mode": args.coord_mode,
            "fourier_order": args.fourier_order,
            "coordinate_grid": (
                "endpoint-inclusive Dirichlet grid, indexing=ij"
                if args.case == "darcy"
                else "periodic cell centers (i+1/2)/N, indexing=ij"
            ),
            "target_centering": args.target_centering,
            "target_key": args.target_key,
            "branch_transform": args.branch_transform,
            "factor_rank": (
                None if args.model == "plain" else int(estimator.r_bar)
            ),
            "residual_width": (
                int(estimator.sparsity) if args.model == "fast" else None
            ),
            "fast_lambda": None if args.model == "plain" else args.fast_lambda,
            "factor_scale_multiplier": (
                None if args.model == "plain" else args.factor_scale_multiplier
            ),
        },
        "target_sigma": target_sigma,
        "target_mean_norm": float(np.linalg.norm(target_mean)),
        "trainable_parameters": parameter_count,
        "best_tune_mse": float(best_record["tune_mse"]),
        "best_epoch": int(best_record["epoch"]),
        "evaluation_mean_relative_l2": float(np.mean(errors)),
        "evaluation_std_relative_l2": float(np.std(errors, ddof=1)),
        "evaluation_median_relative_l2": float(np.median(errors)),
        "mean_field_baseline_relative_l2": float(np.mean(mean_baseline_errors)),
        "elapsed_seconds": float(time.time() - started),
        "preprocessing": preprocessing,
        "history": history,
    }
    write_json(args.output_root / f"{stem}.json", payload)
    print(
        json.dumps(
            {
                "case": args.case,
                "model": args.model,
                "lambda": None if args.model == "plain" else args.fast_lambda,
                "best_tune_mse": payload["best_tune_mse"],
                "best_epoch": payload["best_epoch"],
                "evaluation_mean_relative_l2": payload[
                    "evaluation_mean_relative_l2"
                ],
                "mean_field_baseline_relative_l2": payload[
                    "mean_field_baseline_relative_l2"
                ],
                "elapsed_seconds": payload["elapsed_seconds"],
                "artifact": str(args.output_root / f"{stem}.json"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
