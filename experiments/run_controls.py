#!/usr/bin/env python3
"""Two controls asked for in review, on all three reported benchmarks.

``random``  a factor-only branch whose basis is random orthonormal rather than
            spectral, scored against the spectral-only reference of Appendix B.
``matched`` a plain branch whose width is chosen so that its trainable count is
            close to the FAST count, scored against the reported plain branch.

The matched width is found by a one-epoch probe that only reads the parameter
count, so the width is selected without seeing any accuracy.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import torch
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
WORKER = ROOT / "scripts" / "baseline_worker.py"
SEEDS = {"nse": [64_000_000 + i for i in range(5)],
         "darcy": [50_000_000 + i for i in range(5)],
         "wave": [74_010_000 + i for i in range(5)]}

COMMON = ["--epochs", "300", "--batch_size", "2048", "--eval_batch_size", "8192",
          "--train_points", "8192", "--tune_points", "4096",
          "--schedule_seed", "20260715", "--dropout", "0.0",
          "--trunk_width", "128", "--latent_dim", "128", "--fourier_order", "4"]

# the reported configuration of each benchmark, minus the model choice
CASES = {
    "nse": {
        "base": ["--stage", "dynamic", "--train_fields", "60",
                 "--train_subset_seed", "20260716", "--separate_scalar",
                 "--target_mode", "increment", "--fourier_only", "--periodic_grid",
                 "--evaluation", "final"],
        "factor": ["--model", "fast", "--fast_variant", "factor_only",
                   "--fast_lambda", "0", "--factor_scale_multiplier", "1.0"],
        "plain": ["--model", "plain"],
        "fast_trainable": 168_713,
    },
    "darcy": {
        "base": ["--case", "darcy", "--evaluation", "accuracy_v2",
                 "--target_centering", "train_mean", "--coord_mode", "raw_fourier",
                 "--branch_transform", "none"],
        "factor": ["--model", "factor", "--fast_lambda", "0",
                   "--factor_scale_multiplier", "1"],
        "plain": ["--model", "plain"],
        "fast_trainable": 171_265,
    },
    "wave": {
        "base": ["--case", "wave", "--evaluation", "final", "--train_fields", "40",
                 "--train_subset_seed", "20260730", "--target_key", "terminal_u",
                 "--coord_mode", "fourier", "--target_centering", "train_mean",
                 "--branch_transform", "wave_minus_one"],
        "factor": ["--model", "factor", "--fast_lambda", "0", "--factor_rank", "6",
                   "--factor_scale_multiplier", "8"],
        "plain": ["--model", "plain"],
        "fast_trainable": 169_729,
    },
}
WIDTH_GRID = [16, 20, 24, 28, 32, 40, 48, 56, 64]


def invoke(case: str, control: str, seed: int, width: int, out: Path,
           epochs: int, threads: int) -> Path:
    cfg = CASES[case]
    arm = "plain" if control == "matched" else "factor"
    passthrough = [*cfg["base"], *cfg[arm], "--seed", str(seed),
                   *COMMON, "--threads", str(threads)]
    if epochs != 300:
        passthrough[passthrough.index("--epochs") + 1] = str(epochs)
    args = [str(PYTHON), str(WORKER), "--case", case, "--control", control,
            "--seed", str(seed), "--output_root", str(out)]
    if control == "matched":
        args += ["--width", str(width)]
    args += ["--passthrough", *passthrough]

    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"
    with log.open("w", encoding="utf-8") as handle:
        done = subprocess.run(args, cwd=PROJECT, env=dict(os.environ), stdout=handle,
                              stderr=subprocess.STDOUT, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{case}/{control}/seed{seed}/w{width} failed; see {log}")
    return read_result(case, out, log)


FROZEN_BUFFERS = {"diversified_projection.weight", "reconstruct.weight"}


def read_result(case: str, out: Path, log: Path) -> dict:
    """The two runners write different schemas, so each is read on its own terms.

    The Navier--Stokes runner names its hundred-field evaluation block
    ``development`` and stores no parameter count, so the count is taken from the
    retained checkpoint exactly as the cost table does.  Both readings were
    checked to reproduce Table 2 and Table G.1 on the sealed fits.
    """
    if case == "nse":
        results = [f for f in sorted(out.glob("*.json")) if f.name != "DYNAMIC_PROTOCOL.json"]
        if not results:
            raise RuntimeError(f"{case}: no result json in {out}; see {log}")
        payload = json.loads(results[0].read_text(encoding="utf-8"))
        state = torch.load(results[0].with_suffix(".pt"), map_location="cpu",
                           weights_only=False)["state_dict"]
        trainable = sum(int(np.prod(v.shape)) for k, v in state.items()
                        if k not in FROZEN_BUFFERS)
        return {"trainable": int(trainable),
                "test": float(payload["development"]["mean_terminal_rel_l2"])}

    results = sorted(out.glob("*.json"))
    if not results:
        raise RuntimeError(f"{case}: no result json in {out}; see {log}")
    payload = json.loads(results[0].read_text(encoding="utf-8"))
    return {"trainable": int(payload["trainable_parameters"]),
            "test": float(payload["evaluation_mean_relative_l2"])}


def choose_width(case: str, threads: int) -> dict:
    """One-epoch probes that read only the parameter count."""
    target = CASES[case]["fast_trainable"]
    probes = []
    for width in WIDTH_GRID:
        out = ROOT / "baselines" / "width_probe" / case / f"w{width}"
        result = invoke(case, "matched", SEEDS[case][0], width, out,
                        epochs=1, threads=threads)
        probes.append({"width": width, "trainable": result["trainable"]})
        print(f"  [{case}] width {width:3d} -> {probes[-1]['trainable']:8,d}", flush=True)
    best = min(probes, key=lambda r: abs(r["trainable"] - target))
    print(f"  [{case}] target {target:,d}; chose width {best['width']} "
          f"({best['trainable']:,d})", flush=True)
    return {"target": target, "probes": probes, "width": best["width"],
            "trainable": best["trainable"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads_per_job", type=int, default=3)
    args = parser.parse_args()

    report = {"status": "complete", "widths": {}, "fits": []}

    print("selecting parameter-matched widths (one epoch, count only)")
    for case in CASES:
        report["widths"][case] = choose_width(case, args.threads_per_job)

    jobs = [(case, control, seed)
            for case in CASES
            for control in ("random", "matched")
            for seed in SEEDS[case]]

    def run(job):
        case, control, seed = job
        width = report["widths"][case]["width"] if control == "matched" else 0
        out = ROOT / "baselines" / control / case / f"seed{seed}"
        started = time.perf_counter()
        result = invoke(case, control, seed, width, out,
                        epochs=300, threads=args.threads_per_job)
        return {"case": case, "control": control, "seed": seed, "width": width,
                **result, "wall_seconds": time.perf_counter() - started}

    print(f"\nrunning {len(jobs)} fits")
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run, j): j for j in jobs}
        for f in as_completed(futures):
            r = f.result()
            report["fits"].append(r)
            print(f"[{len(report['fits']):2d}/{len(jobs)}] {r['case']:6s} "
                  f"{r['control']:8s} seed={r['seed']} test={r['test']:.5f}", flush=True)

    order = {j: i for i, j in enumerate(jobs)}
    report["fits"].sort(key=lambda r: order[(r["case"], r["control"], r["seed"])])
    destination = ROOT / "evidence" / "REVIEWER_BASELINES.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {destination}")


if __name__ == "__main__":
    main()
