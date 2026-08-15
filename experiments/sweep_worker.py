#!/usr/bin/env python3
"""One sensor-resolution and sample-size fit for a designed benchmark.

The reported runner is used unchanged.  This wrapper only redirects the dataset
root to the fresh training bank and forces the branch loader to read the input
field at a coarser sensor grid.  The output grid, the solver, the target, and
every optimization setting stay exactly as in the reported study, so the only
quantities that move across the sweep are the branch dimension and the number of
training operators.

Sensor subsampling is point sampling on the stored field, which is what a coarser
sensor layout means physically.  It is not an average, so a feature smaller than
the sensor spacing can fall between sensors and disappear from the branch.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


PROJECT = REPO_ROOT
RUNNER = PROJECT / "output/scripts/run_structured_pde_deeponet_diagnostic.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("structured_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--branch_grid", type=int, required=True,
                        help="sensor grid side; the branch reads q x q points")
    parser.add_argument("--passthrough", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    runner = load_runner()
    runner.CASES[args.case]["root"] = args.data_root

    # The runner passes branch_downsample_shape=None explicitly, so a partial
    # would be overridden at the call site.  Force the value instead, and check
    # the realized branch dimension so a silent full-resolution run is impossible.
    q = int(args.branch_grid)
    loader = runner.load_pde_operator_sample
    splitter = runner.load_split

    def forced_loader(path, **kwargs):
        kwargs["branch_downsample_shape"] = (q, q)
        return loader(path, **kwargs)

    def checked_split(root, split, target_key="last_value"):
        samples = splitter(root, split, target_key=target_key)
        realized = int(samples[0]["branch_input"].size)
        if realized != q * q:
            raise RuntimeError(
                f"branch dimension {realized} does not match the requested "
                f"{q}x{q}={q * q} sensor grid in split {split}")
        return samples

    runner.load_pde_operator_sample = forced_loader
    runner.load_split = checked_split

    sys.argv = ["run_structured_pde_deeponet_diagnostic.py",
                "--case", args.case, *args.passthrough]
    runner.main()


if __name__ == "__main__":
    main()
