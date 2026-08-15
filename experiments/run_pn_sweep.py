#!/usr/bin/env python3
"""Sensor-resolution and sample-size sweep for a designed benchmark.

Mirrors the Navier--Stokes diagnostic of Appendix H.  The sensor grid read by
the branch and the number of training operators move; everything else is held at
the reported configuration.  Interior cells use one model seed and are
descriptive; the four corners use five paired seeds.

Resumable: a cell whose artifact already exists is reused rather than refitted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


PROJECT = REPO_ROOT
ROOT = REPO_ROOT / "runs"
PYTHON = Path(os.environ.get("PYTHON", sys.executable))
WORKER = ROOT / "scripts" / "sweep_worker.py"

GRIDS = [8, 16, 32, 64]
SAMPLES = [20, 60, 240]
CORNER_GRIDS = {8, 64}
CORNER_SAMPLES = {20, 240}
SEEDS = [90_000_000 + i for i in range(5)]
QUERIES = {20: 2731, 60: 8192, 240: 32768}

COMMON = ["--epochs", "300", "--batch_size", "2048", "--eval_batch_size", "8192",
          "--tune_points", "4096", "--schedule_seed", "20260715",
          "--dropout", "0.0", "--trunk_width", "128", "--latent_dim", "128",
          "--fourier_order", "4"]

# Plain trainable count at the full sensor grid, from the reported checkpoints.
# The first branch layer is 128 x p, so a coarser grid subtracts 128 per dropped
# sensor.  Any mismatch means the sensor grid did not take effect.
PLAIN_AT_FULL = {"darcy": 625_921, "wave": 625_665}

CASES = {
    "darcy": {
        "data_root": ROOT / "data" / "darcy",
        "extra": ["--evaluation", "accuracy_v2", "--target_centering", "train_mean",
                  "--coord_mode", "raw_fourier", "--branch_transform", "none"],
        "fast": ["--fast_lambda", "1", "--factor_scale_multiplier", "1"],
    },
    "wave": {
        "data_root": ROOT / "data" / "wave",
        "extra": ["--evaluation", "final", "--target_key", "terminal_u",
                  "--target_centering", "train_mean", "--coord_mode", "fourier",
                  "--branch_transform", "wave_minus_one"],
        "fast": ["--fast_lambda", "1", "--factor_rank", "6",
                 "--residual_width", "16", "--factor_scale_multiplier", "8"],
    },
}


def is_corner(q: int, n: int) -> bool:
    return q in CORNER_GRIDS and n in CORNER_SAMPLES


def jobs_for(case: str) -> list[dict]:
    out = []
    for q in GRIDS:
        for n in SAMPLES:
            seeds = SEEDS if is_corner(q, n) else SEEDS[:1]
            for model in ("plain", "fast"):
                for seed in seeds:
                    out.append({"case": case, "q": q, "n": n,
                                "model": model, "seed": seed})
    return out


def run_one(job: dict, threads: int) -> dict:
    cfg = CASES[job["case"]]
    out = ROOT / "results" / job["case"] / f"q{job['q']}_n{job['n']}" / job["model"]
    out.mkdir(parents=True, exist_ok=True)

    existing = sorted(out.glob(f"*seed{job['seed']}.json"))
    if existing:
        payload = json.loads(existing[0].read_text(encoding="utf-8"))
        return {**job, "status": "reused",
                "trainable": int(payload["trainable_parameters"]),
                "test": float(payload["evaluation_mean_relative_l2"]),
                "tune": float(payload["best_tune_mse"])}

    args = [str(PYTHON), str(WORKER), "--case", job["case"],
            "--data_root", str(cfg["data_root"]), "--branch_grid", str(job["q"]),
            "--passthrough", "--model", job["model"], "--seed", str(job["seed"]),
            "--train_fields", str(job["n"]),
            "--train_points", str(QUERIES[job["n"]]),
            *COMMON, *cfg["extra"], "--threads", str(threads),
            "--output_root", str(out)]
    if job["model"] == "fast":
        args += cfg["fast"]

    log = ROOT / "logs" / job["case"] / f"q{job['q']}_n{job['n']}_{job['model']}_{job['seed']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as handle:
        done = subprocess.run(args, cwd=PROJECT, env=dict(os.environ),
                              stdout=handle, stderr=subprocess.STDOUT,
                              text=True, check=False)
    produced = sorted(out.glob(f"*seed{job['seed']}.json"))
    if done.returncode != 0 or not produced:
        raise RuntimeError(f"{job} failed; see {log}")
    payload = json.loads(produced[0].read_text(encoding="utf-8"))

    expected = job["q"] * job["q"]
    configuration = payload["configuration"]
    if job["model"] == "plain":
        base = PLAIN_AT_FULL[job["case"]] - 128 * (4096 - expected)
        if int(payload["trainable_parameters"]) != base:
            raise RuntimeError(
                f"{job}: trainable {payload['trainable_parameters']} does not match "
                f"the {job['q']}x{job['q']} sensor grid")
    else:
        # every FAST setting must be the reported one; a dropped flag silently
        # falls back to the case default and would fit a different model
        requested = dict(zip(cfg["fast"][0::2], cfg["fast"][1::2]))
        for flag, value in requested.items():
            key = flag.lstrip("-")
            realized = configuration[key]
            if abs(float(realized) - float(value)) > 1e-9:
                raise RuntimeError(
                    f"{job}: {key} is {realized}, requested {value}")

    return {**job, "status": "complete",
            "wall_seconds": time.perf_counter() - started,
            "trainable": int(payload["trainable_parameters"]),
            "test": float(payload["evaluation_mean_relative_l2"]),
            "tune": float(payload["best_tune_mse"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads_per_job", type=int, default=3)
    args = parser.parse_args()

    protocol = json.loads((ROOT / "PROTOCOL_FROZEN.json").read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen before any sweep fit was launched":
        raise RuntimeError("sweep protocol is not frozen")

    jobs = jobs_for(args.case)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_one, j, args.threads_per_job): i
                   for i, j in enumerate(jobs)}
        for f in as_completed(futures):
            r = f.result()
            results.append(r)
            print(f"[{len(results):3d}/{len(jobs)}] q={r['q']:2d} n={r['n']:3d} "
                  f"{r['model']:5s} seed={r['seed']} p={r['q']**2:5d} "
                  f"test={r['test']:.5f}", flush=True)

    order = {(j["q"], j["n"], j["model"], j["seed"]): i for i, j in enumerate(jobs)}
    results.sort(key=lambda r: order[(r["q"], r["n"], r["model"], r["seed"])])
    destination = ROOT / "evidence" / f"PN_SWEEP_{args.case.upper()}.json"
    destination.write_text(json.dumps(
        {"status": "complete", "case": args.case,
         "grids": GRIDS, "samples": SAMPLES, "queries": QUERIES,
         "results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {destination}")


if __name__ == "__main__":
    main()
