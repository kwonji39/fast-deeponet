#!/usr/bin/env python3
"""One fit of a reviewer-requested control, using the reported runners unchanged.

Two controls are supported.

``random``  replaces the spectral basis by a random orthonormal basis of the
            same effective rank.  Everything else, including the rank rule, the
            factor scale, and the block handling of auxiliary parameters, is
            untouched.  This isolates what the data-adaptive basis is worth, as
            opposed to any linear compression of the same width.

``matched`` shrinks the plain branch and trunk widths so that its trainable
            parameter count is close to the FAST count on the same benchmark.
            This separates the effect of the representation from the effect of
            simply fitting fewer parameters.

The runner module is imported and its data root overridden exactly as the
reported wrappers do, so the fit differs from a reported fit only in the control.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np


PROJECT = REPO_ROOT
NEW_PROJECT = REPO_ROOT

RUNNERS = {
    "nse": PROJECT / "output/scripts/run_nse_underfit_diagnostic.py",
    "darcy": PROJECT / "output/scripts/run_structured_pde_deeponet_diagnostic.py",
    "wave": PROJECT / "output/scripts/run_structured_pde_deeponet_diagnostic.py",
}
DATA = {
    "nse": PROJECT / "output/nse_generator_regime_v1/confirmatory/data",
    "darcy": PROJECT / "optB_darcy_inc_60_10_20_10",
    "wave": NEW_PROJECT / "wave_terminal_confirmatory_v1/data",
}


def load(case: str, output_root: Path):
    """Import the runner and point it at the data and output, as the wrappers do.

    The Navier--Stokes runner carries its data and output roots as module
    variables and is entered through run_dynamic; the structured runner takes a
    case root and is entered through main.
    """
    spec = importlib.util.spec_from_file_location(f"runner_{case}", RUNNERS[case])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if case == "nse":
        module.DATA_ROOT = DATA[case]
        module.OUTPUT_ROOT = output_root
    else:
        module.CASES[case]["root"] = DATA[case]
    return module


def random_basis_patch(module, seed: int) -> None:
    """Same effective rank, same dp/rs convention, random orthonormal directions."""
    original = module.calculate_predefined_matrix_svd

    def patched(unlabelled_x, r_bar, *args, **kwargs):
        want_info = kwargs.get("return_info", False) or (args and args[-1] is True)
        result = original(unlabelled_x, r_bar, *args, **dict(kwargs, return_info=True))
        _, _, info = result
        p, r_eff = int(info["p"]), int(info["r_eff"])
        generator = np.random.default_rng(seed * 1_000_003 + p * 31 + r_eff)
        q, _ = np.linalg.qr(generator.standard_normal((p, r_eff)))
        dp = (q / np.sqrt(p)).astype(np.float32)
        rs = (np.sqrt(p) * q.T).astype(np.float32)
        info = {**info, "basis": "random orthonormal", "basis_seed": int(seed)}
        return (dp, rs, info) if want_info else (dp, rs)

    module.calculate_predefined_matrix_svd = patched


def width_patch(module, width: int) -> None:
    """Shrink the plain branch, trunk, and latent widths together.

    The two runners name the factory differently, so both names are patched.
    """
    names = [n for n in ("build_estimator", "build_dynamic_estimator")
             if hasattr(module, n)]
    if not names:
        raise AttributeError("no estimator factory found on the runner module")

    def wrap(original):
        def patched(*call_args, **call_kwargs):
            estimator = original(*call_args, **call_kwargs)
            estimator.branch_width = int(width)
            estimator.trunk_width = int(width)
            estimator.latent_dim = int(width)
            return estimator
        return patched

    for name in names:
        setattr(module, name, wrap(getattr(module, name)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--control", required=True, choices=["random", "matched"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--passthrough", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    module = load(args.case, args.output_root.resolve())
    if args.control == "random":
        random_basis_patch(module, args.seed)
    else:
        if args.width <= 0:
            raise ValueError("--width is required for the matched control")
        width_patch(module, args.width)

    passthrough = list(args.passthrough)
    if args.case != "nse":
        passthrough += ["--output_root", str(args.output_root)]
    sys.argv = [str(RUNNERS[args.case]), *passthrough]
    if args.case == "nse":
        module.run_dynamic(module.parse_args())
    else:
        module.main()


if __name__ == "__main__":
    main()
