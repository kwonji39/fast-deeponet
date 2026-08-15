#!/usr/bin/env python3
"""Generate the two frozen NSE development regimes and audit their validity.

The solver is imported from the unchanged ``nse_divfree_v2`` source.  This
script only supplies the coefficient ranges frozen in ``PROTOCOL_FROZEN``.
All train/tune/development seeds are disjoint, and files are never reassigned
between roles.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "PROTOCOL_FROZEN.json"
SOURCE_PATH = Path(__file__).resolve().parent / "nse.py"
SPLIT_COUNTS = {"train": 120, "tune": 10, "test": 50, "test_ext": 50}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_solver():
    spec = importlib.util.spec_from_file_location("nse_regime_solver", SOURCE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.GENERATOR_VERSION != "nse_divfree_v2":
        raise RuntimeError("unexpected NSE generator version")
    return module


def divergence_rms(solver, u: np.ndarray, v: np.ndarray) -> float:
    value = solver.div(u, v, solver.kx, solver.ky)
    return float(np.sqrt(np.mean(value * value)))


def sample_parameters(regime: dict, sample_seed: int) -> dict[str, float]:
    rng = np.random.default_rng(int(sample_seed))
    return {
        "diffusivity": float(rng.uniform(*regime["viscosity_uniform"])),
        "phase_x": float(rng.uniform(*regime["phase_x_uniform"])),
        "phase_y": float(rng.uniform(*regime["phase_y_uniform"])),
        "amp1": float(rng.uniform(*regime["amp1_uniform"])),
        "amp2": float(rng.uniform(*regime["amp2_uniform"])),
        "amp3": float(rng.uniform(*regime["amp3_uniform"])),
    }


def initial_condition(solver, values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    xx, yy = solver.xx, solver.yy
    u = -values["amp1"] * np.sin(2.0 * np.pi * yy + values["phase_y"])
    v = values["amp2"] * np.sin(4.0 * np.pi * xx + values["phase_x"])
    u = u + values["amp3"] * np.sin(2.0 * np.pi * xx) * np.sin(2.0 * np.pi * yy)
    v = v + values["amp3"] * np.cos(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    return u.astype(np.float64), v.astype(np.float64)


def content_digest(arrays: list[np.ndarray], diffusivity: float) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype=np.float32).tobytes())
    digest.update(np.asarray([diffusivity], dtype=np.float64).tobytes())
    return digest.hexdigest()


def solve_one(solver, regime: dict, split: str, index: int, sample_seed: int, path: Path) -> dict:
    parameters = sample_parameters(regime, sample_seed)
    fixed_u, fixed_v = initial_condition(solver, parameters)

    original_make_initial_condition = solver.make_initial_condition
    solver.make_initial_condition = lambda xx, yy, rng: (fixed_u.copy(), fixed_v.copy())
    started = time.perf_counter()
    try:
        values = solver.run_simulation_case(
            parameters["diffusivity"],
            np.random.default_rng(sample_seed + 1),
            solver.xx,
            solver.yy,
            solver.kx,
            solver.ky,
            solver.k_sq,
            solver.k_sq_inv,
            solver.dealias,
        )
    finally:
        solver.make_initial_condition = original_make_initial_condition
    solver_seconds = time.perf_counter() - started
    init_u, init_v, last_u, last_v, pressure = values

    initial_divergence = divergence_rms(solver, init_u, init_v)
    terminal_divergence = divergence_rms(solver, last_u, last_v)
    finite = bool(all(np.all(np.isfinite(value)) for value in values))
    if not finite:
        raise FloatingPointError(f"nonfinite solver output: {regime['id']} {split} {index}")
    if max(initial_divergence, terminal_divergence) > 1.0e-9:
        raise FloatingPointError(
            f"divergence failure: {regime['id']} {split} {index}: "
            f"{initial_divergence:.3e}, {terminal_divergence:.3e}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        init_value_u=init_u.reshape(-1).astype(np.float32),
        init_value_v=init_v.reshape(-1).astype(np.float32),
        last_value_u=last_u.reshape(-1).astype(np.float32),
        last_value_v=last_v.reshape(-1).astype(np.float32),
        pressure_field=pressure.reshape(-1).astype(np.float32),
        nx=np.int64(solver.N),
        ny=np.int64(solver.N),
        L=float(solver.L),
        dt=float(solver.dt),
        tEnd=float(solver.tEnd),
        diffusivity=float(parameters["diffusivity"]),
        amp1=float(parameters["amp1"]),
        amp2=float(parameters["amp2"]),
        amp3=float(parameters["amp3"]),
        phase_x=float(parameters["phase_x"]),
        phase_y=float(parameters["phase_y"]),
        sample_seed=np.int64(sample_seed),
        split_role=split,
        regime_id=regime["id"],
        label=np.int64(2),
        pde_name="navier_stokes_incompressible_2d",
        generator_version="nse_divfree_v2_generator_regime_v1",
    )
    return {
        "split": split,
        "index": int(index),
        "sample_seed": int(sample_seed),
        "path": str(path),
        "sha256": sha256(path),
        "content_sha256": content_digest(
            [init_u, init_v, last_u, last_v], parameters["diffusivity"]
        ),
        "parameters": parameters,
        "solver_seconds": float(solver_seconds),
        "initial_divergence_rms": initial_divergence,
        "terminal_divergence_rms": terminal_divergence,
        "initial_kinetic_energy": float(0.5 * np.mean(init_u * init_u + init_v * init_v)),
        "terminal_kinetic_energy": float(0.5 * np.mean(last_u * last_u + last_v * last_v)),
        "relative_horizontal_evolution": float(
            np.linalg.norm(last_u - init_u) / (np.linalg.norm(last_u) + 1.0e-12)
        ),
        "maximum_absolute_state": float(
            max(np.max(np.abs(init_u)), np.max(np.abs(init_v)), np.max(np.abs(last_u)), np.max(np.abs(last_v)))
        ),
    }


def record_existing(solver, regime: dict, split: str, index: int, sample_seed: int, path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["sample_seed"]) != sample_seed:
            raise RuntimeError(f"existing seed mismatch: {path}")
        if str(archive["split_role"]) != split or str(archive["regime_id"]) != regime["id"]:
            raise RuntimeError(f"existing role mismatch: {path}")
        init_u = np.asarray(archive["init_value_u"], dtype=np.float64).reshape(solver.N, solver.N)
        init_v = np.asarray(archive["init_value_v"], dtype=np.float64).reshape(solver.N, solver.N)
        last_u = np.asarray(archive["last_value_u"], dtype=np.float64).reshape(solver.N, solver.N)
        last_v = np.asarray(archive["last_value_v"], dtype=np.float64).reshape(solver.N, solver.N)
        parameters = {
            key: float(archive[key])
            for key in ("diffusivity", "amp1", "amp2", "amp3", "phase_x", "phase_y")
        }
    return {
        "split": split,
        "index": int(index),
        "sample_seed": int(sample_seed),
        "path": str(path),
        "sha256": sha256(path),
        "content_sha256": content_digest([init_u, init_v, last_u, last_v], parameters["diffusivity"]),
        "parameters": parameters,
        "solver_seconds": 0.0,
        "initial_divergence_rms": divergence_rms(solver, init_u, init_v),
        "terminal_divergence_rms": divergence_rms(solver, last_u, last_v),
        "initial_kinetic_energy": float(0.5 * np.mean(init_u * init_u + init_v * init_v)),
        "terminal_kinetic_energy": float(0.5 * np.mean(last_u * last_u + last_v * last_v)),
        "relative_horizontal_evolution": float(np.linalg.norm(last_u - init_u) / (np.linalg.norm(last_u) + 1.0e-12)),
        "maximum_absolute_state": float(max(np.max(np.abs(init_u)), np.max(np.abs(init_v)), np.max(np.abs(last_u)), np.max(np.abs(last_v)))),
    }


def stack_key(records: list[dict], key: str) -> np.ndarray:
    arrays = []
    for record in records:
        with np.load(record["path"], allow_pickle=False) as archive:
            arrays.append(np.asarray(archive[key], dtype=np.float32))
    return np.stack(arrays)


def variation_audit(records: list[dict]) -> dict:
    train = [record for record in records if record["split"] == "train"]
    development = [record for record in records if record["split"] in ("test", "test_ext")]
    train_terminal = stack_key(train, "last_value_u").astype(np.float64)
    dev_terminal = stack_key(development, "last_value_u").astype(np.float64)
    dev_initial = stack_key(development, "init_value_u").astype(np.float64)
    train_mean = train_terminal.mean(axis=0)
    evolution = np.linalg.norm(dev_terminal - dev_initial, axis=1) / (
        np.linalg.norm(dev_terminal, axis=1) + 1.0e-12
    )
    deviation = np.linalg.norm(dev_terminal - train_mean, axis=1) / (
        np.linalg.norm(dev_terminal, axis=1) + 1.0e-12
    )
    return {
        "train_terminal_global_standard_deviation": float(np.std(train_terminal)),
        "train_terminal_mean_pointwise_standard_deviation": float(np.mean(np.std(train_terminal, axis=0))),
        "development_relative_evolution": {
            "mean": float(np.mean(evolution)),
            "median": float(np.median(evolution)),
            "q10": float(np.quantile(evolution, 0.1)),
            "q90": float(np.quantile(evolution, 0.9)),
        },
        "development_relative_deviation_from_full_train_mean": {
            "mean": float(np.mean(deviation)),
            "median": float(np.median(deviation)),
            "q10": float(np.quantile(deviation, 0.1)),
            "q90": float(np.quantile(deviation, 0.9)),
        },
    }


def generate_regime(solver, protocol: dict, regime: dict, resume: bool) -> dict:
    data_root = ROOT / "data" / regime["id"]
    if (data_root / "DATA_MANIFEST.json").exists():
        return json.loads((data_root / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    base_seed = int(protocol["data_protocol"]["base_seed"])
    regime_offset = int(protocol["data_protocol"]["regime_seed_offsets"][regime["id"]])
    split_offsets = protocol["data_protocol"]["split_seed_offsets"]
    started = time.perf_counter()
    records = []
    total = sum(SPLIT_COUNTS.values())
    completed = 0
    for split, count in SPLIT_COUNTS.items():
        for index in range(count):
            sample_seed = base_seed + regime_offset + int(split_offsets[split]) + index
            path = data_root / split / f"nse_{regime['id']}_{split}_{index:03d}.npz"
            if path.exists():
                if not resume:
                    raise FileExistsError(f"refusing to overwrite {path}; use --resume")
                record = record_existing(solver, regime, split, index, sample_seed, path)
            else:
                record = solve_one(solver, regime, split, index, sample_seed, path)
            records.append(record)
            completed += 1
            if completed % 20 == 0 or completed == total:
                print(
                    f"[{regime['id']}] {completed}/{total}; "
                    f"max div={max(record['initial_divergence_rms'], record['terminal_divergence_rms']):.2e}",
                    flush=True,
                )

    content_hashes = [record["content_sha256"] for record in records]
    maximum_divergence = max(
        max(record["initial_divergence_rms"], record["terminal_divergence_rms"])
        for record in records
    )
    audit = variation_audit(records)
    gate = protocol["data_validity_and_variation_gates"]
    gate_results = {
        "all_arrays_finite": True,
        "divergence": maximum_divergence <= float(gate["maximum_initial_or_terminal_divergence_rms"]),
        "train_terminal_variation": audit["train_terminal_global_standard_deviation"]
        >= float(gate["minimum_train_terminal_global_standard_deviation"]),
        "development_evolution": audit["development_relative_evolution"]["median"]
        >= float(gate["minimum_development_median_relative_evolution"]),
        "development_deviation": audit["development_relative_deviation_from_full_train_mean"]["median"]
        >= float(gate["minimum_development_median_relative_deviation_from_train_mean_field"]),
        "unique_content_hashes": len(set(content_hashes)) == len(content_hashes),
    }
    payload = {
        "status": "complete" if all(gate_results.values()) else "invalid",
        "development_only": True,
        "protocol": str(PROTOCOL_PATH),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "regime": regime,
        "data_root": str(data_root),
        "split_counts": SPLIT_COUNTS,
        "seed_namespace": {
            "base_seed": base_seed,
            "regime_offset": regime_offset,
            "split_offsets": split_offsets,
        },
        "generator_source": str(SOURCE_PATH),
        "generator_source_sha256": sha256(SOURCE_PATH),
        "solver_unchanged": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generation_wall_seconds": float(time.perf_counter() - started),
        "summed_solver_seconds_new_files": float(sum(record["solver_seconds"] for record in records)),
        "maximum_initial_or_terminal_divergence_rms": float(maximum_divergence),
        "maximum_absolute_state": float(max(record["maximum_absolute_state"] for record in records)),
        "variation_audit": audit,
        "validity_gate_results": gate_results,
        "records": records,
    }
    data_root.mkdir(parents=True, exist_ok=True)
    (data_root / "DATA_MANIFEST.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if payload["status"] != "complete":
        raise RuntimeError(f"data gate failed for {regime['id']}: {gate_results}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if not protocol["status"].startswith("frozen before"):
        raise RuntimeError("case protocol is not frozen")
    if sha256(SOURCE_PATH) != protocol["scientific_scope"]["generator_source_sha256"]:
        raise RuntimeError("NSE solver source changed after protocol freeze")
    solver = load_solver()
    manifests = [generate_regime(solver, protocol, regime, args.resume) for regime in protocol["regimes"]]
    summary = {
        "status": "complete",
        "protocol": str(PROTOCOL_PATH),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "regimes": [
            {
                "id": item["regime"]["id"],
                "manifest": str(Path(item["data_root"]) / "DATA_MANIFEST.json"),
                "generation_wall_seconds": item["generation_wall_seconds"],
                "maximum_initial_or_terminal_divergence_rms": item["maximum_initial_or_terminal_divergence_rms"],
                "variation_audit": item["variation_audit"],
                "validity_gate_results": item["validity_gate_results"],
            }
            for item in manifests
        ],
    }
    (ROOT / "GENERATION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
