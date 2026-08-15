#!/usr/bin/env python3
"""Fresh training bank for the Darcy and wave sensor and sample sweep.

The designed benchmarks are one deterministic generator stream per case, seeded
33 for Darcy and 44 for wave.  Indices 0 to 609 are already allocated to the
training, tuning, calibration, and evaluation splits of the reported study, so
this script continues the same stream from index 610.  The candidate disk sites
are drawn once at the start of the stream, so the new fields carry the same
sites and the same input distribution as the reported benchmark while sharing no
field with any existing split.

Continuity is verified against files already on disk before anything is written.
The accuracy evaluation split is linked rather than regenerated, so the sweep is
scored on the same test fields as the main comparison.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np


PROJECT = REPO_ROOT
GENERATOR = PROJECT / "FAST-NN" / "gen_optionB.py"
ROOT = REPO_ROOT / "runs" / "data"

ALLOCATED = 610          # indices 0..609 belong to the reported study
N_TRAIN = 240
N_TUNE = 10
STOP = ALLOCATED + N_TRAIN + N_TUNE

CASES = {
    "darcy": {
        "generator": "gen_darcy_inc", "seed": 33, "record": "darcy_inclusion",
        "source": PROJECT / "optB_darcy_inc_60_10_20_10",
    },
    "wave": {
        "generator": "gen_wave_sc", "seed": 44, "record": "wave_scatterer",
        "source": PROJECT / "optB_wave_sc_60_10_20_10",
    },
}


def load_generator():
    spec = importlib.util.spec_from_file_location("gen_optionB", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(record: dict, path: Path, index: int) -> None:
    with np.load(path, allow_pickle=True) as stored:
        if "stream_index" in stored.files and int(stored["stream_index"]) != index:
            raise RuntimeError(f"{path} carries a different stream index")
        for key, value in record.items():
            if key not in stored.files:
                raise RuntimeError(f"{path} is missing {key}")
            if not np.array_equal(np.asarray(stored[key]), np.asarray(value)):
                raise RuntimeError(f"stream mismatch at index {index}, key {key}")


def main() -> None:
    module = load_generator()
    digest = hashlib.sha256(GENERATOR.read_bytes()).hexdigest()
    module.NSAMP = STOP

    report = {"status": "complete", "generator_sha256": digest,
              "allocated_before": ALLOCATED, "stop": STOP,
              "n_train": N_TRAIN, "n_tune": N_TUNE, "cases": {}}

    for case, cfg in CASES.items():
        records, name = getattr(module, cfg["generator"])(
            np.random.default_rng(cfg["seed"]))
        if name != cfg["record"] or len(records) != STOP:
            raise RuntimeError(f"{case}: unexpected generator output")

        # continuity: the regenerated stream must reproduce files already on disk
        src = cfg["source"]
        probes = []
        for index in (0, 1, 59):
            probes.append((index, src / "train" / f"{name}_train_{index:03d}.npz"))
        for index in (60, 69):
            probes.append((index, src / "tune" / f"{name}_tune_{index - 60:03d}.npz"))
        for index in (610 - 100, 609):
            j = index - 510
            probes.append((index, src / "test_accuracy_v2"
                           / f"{name}_test_accuracy_v2_{j:03d}.npz"))
        for index, path in probes:
            check(records[index], path, index)
        print(f"[{case}] stream continuity verified at "
              f"{[i for i, _ in probes]}", flush=True)

        destination = ROOT / case
        for split, lo, hi in (("train", ALLOCATED, ALLOCATED + N_TRAIN),
                              ("tune", ALLOCATED + N_TRAIN, STOP)):
            folder = destination / split
            folder.mkdir(parents=True, exist_ok=True)
            for j, index in enumerate(range(lo, hi)):
                np.savez(folder / f"{name}_{split}_{j:03d}.npz",
                         nx=np.int64(module.N), ny=np.int64(module.N),
                         pde_name=name, split=split, stream_index=np.int64(index),
                         generator_seed=np.int64(cfg["seed"]),
                         generator_source_sha256=digest, **records[index])
            print(f"[{case}] wrote {hi - lo} {split} fields "
                  f"(stream {lo}..{hi - 1})", flush=True)

        link = destination / "test_accuracy_v2"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src / "test_accuracy_v2", target_is_directory=True)

        report["cases"][case] = {
            "root": str(destination),
            "record_name": name,
            "generator_seed": cfg["seed"],
            "train_stream": [ALLOCATED, ALLOCATED + N_TRAIN - 1],
            "tune_stream": [ALLOCATED + N_TRAIN, STOP - 1],
            "test_split": "linked from the reported accuracy stream",
            "verified_indices": [i for i, _ in probes],
        }

    out = PROJECT / "output/reviewer_additions_v1/evidence/SWEEP_BANK.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
