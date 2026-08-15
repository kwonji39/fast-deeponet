#!/usr/bin/env python3
"""Training and tuning curves for the reported Plain and FAST fits.

No model is refitted.  Every curve is the per-epoch history already stored in
the result JSON of the fits behind Table 2, so the figure describes exactly the
models that produced the reported errors.

The panel per benchmark shows the tuning MSE against the epoch for the five
paired model seeds of each representation.  The three panels share one axis, so
the levels are comparable across benchmarks.  The retained epoch of every fit is
reported in the accompanying summary rather than drawn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = REPO_ROOT
NEW_PROJECT = REPO_ROOT
ROOT = REPO_ROOT / "runs"

CASES = [
    ("Navier--Stokes", "Navier–Stokes", 8193, {
        "FAST-DeepONet": PROJECT / "output/nse_generator_regime_v1/confirmatory/results/fast",
        "Plain DeepONet": PROJECT / "output/nse_generator_regime_v1/confirmatory/results/plain",
    }),
    ("Darcy", "Darcy", 4096, {
        "FAST-DeepONet": PROJECT / "output/five_seed_campaign_v2/results/darcy/fast",
        "Plain DeepONet": PROJECT / "output/five_seed_campaign_v2/results/darcy/plain",
    }),
    ("Terminal wave", "Terminal wave", 4096, {
        "FAST-DeepONet": NEW_PROJECT / "wave_terminal_confirmatory_v1/results/fast",
        "Plain DeepONet": NEW_PROJECT / "wave_terminal_confirmatory_v1/results/plain",
    }),
]

COLORS = {"FAST-DeepONet": "#1B4F72", "Plain DeepONet": "#B03A2E"}


def round_ticks(lo: float, hi: float) -> list[float]:
    """Three or four round levels inside a range, including a whole power of ten.

    The 1-2-5 ladder supplies the ticks.  When a narrow range leaves fewer than
    three of them, the geometric middle of the range is added, rounded to the
    nearest value of a denser ladder.
    """
    import math

    def ladder(values):
        return sorted(m * 10.0 ** e
                      for e in range(math.floor(math.log10(lo)),
                                     math.ceil(math.log10(hi)) + 1)
                      for m in values
                      if lo <= m * 10.0 ** e <= hi)

    ticks = ladder([1.0, 2.0, 5.0])
    if len(ticks) >= 3:
        return ticks
    dense = ladder([1.0, 1.5, 2.0, 3.0, 5.0, 7.0])
    middle = math.sqrt(lo * hi)
    if dense:
        nearest = min(dense, key=lambda v: abs(math.log10(v / middle)))
        ticks = sorted(set(ticks) | {nearest})
    return ticks


def add_floor_tick(ticks: list[float], minimum: float) -> list[float]:
    """Mark the level of the lowest curve when no tick sits near it.

    Without this the bottom of a panel can fall well below its lowest label, so
    the reader cannot tell what level the lowest curve holds.
    """
    import math

    if ticks and minimum >= ticks[0] * 0.82:
        return ticks
    ladder = [m * 10.0 ** e for e in range(-5, 3)
              for m in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0)]
    nearest = min(ladder, key=lambda v: abs(math.log10(v / minimum)))
    return sorted(set(ticks) | {nearest})


def bracket(lo: float, hi: float) -> tuple[float, float]:
    """Round levels just outside a data range, from the 1-1.5-2-3-5-7 ladder.

    Using these as the axis limits puts the only two tick marks at the very top
    and bottom of the panel, so no intermediate power has to be labelled.
    """
    ladder = [m * 10.0 ** e for e in range(-5, 3)
              for m in (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)]
    return max(v for v in ladder if v < lo), min(v for v in ladder if v > hi)


def sci(value: float) -> str:
    """Scientific label, with the mantissa dropped when it is one."""
    import math

    exponent = math.floor(math.log10(value))
    mantissa = round(value / 10.0 ** exponent, 10)
    if abs(mantissa - 1.0) < 1.0e-9:
        return rf"$10^{{{exponent}}}$"
    return rf"${mantissa:g}\times10^{{{exponent}}}$"



def histories(directory: Path) -> list[dict]:
    out = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        history = payload.get("history")
        if not history:
            continue
        epochs = np.asarray([e["epoch"] for e in history], dtype=float)
        tune = np.asarray([e["tune_mse"] for e in history], dtype=float)
        train = np.asarray([e["train_objective"] for e in history], dtype=float)
        best = int(np.argmin(tune))
        out.append({
            "seed": int(payload["seed"]), "epochs": epochs, "tune": tune, "train": train,
            "best_epoch": float(epochs[best]), "best_tune": float(tune[best]),
            "final_tune": float(tune[-1]),
            "rise_percent": float((tune[-1] - tune[best]) / tune[best] * 100.0),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_epoch", action="store_true",
                        help="log scale on the epoch axis, which spreads the "
                             "first hundred epochs where the two branches separate")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.7,
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
    })

    figure, axes = plt.subplots(1, 3, figsize=(7.25, 2.15))
    figure.subplots_adjust(left=0.075, right=0.995, bottom=0.205, top=0.885, wspace=0.42)

    report = {"status": "complete",
              "definition": {
                  "curve": "per-epoch tuning MSE stored by the runner for the reported fits",
                  "retained": "epoch of lowest tuning MSE, the runner checkpoint rule",
                  "rise_percent": "tuning MSE at the final epoch relative to its minimum",
              },
              "cases": {}}

    for axis, (key, title, p, dirs) in zip(axes, CASES):
        block = {"p": p, "models": {}}
        for model, directory in dirs.items():
            runs = histories(directory)
            if not runs:
                raise FileNotFoundError(directory)
            for i, run in enumerate(runs):
                axis.plot(run["epochs"], run["tune"], color=COLORS[model], lw=0.75,
                          alpha=0.75, label=model if i == 0 else None)
            block["models"][model] = {
                "fits": len(runs),
                "best_epochs": sorted(int(r["best_epoch"]) for r in runs),
                "mean_rise_percent": float(np.mean([r["rise_percent"] for r in runs])),
            }
        values = np.concatenate([r["tune"] for m in dirs for r in histories(dirs[m])])
        lo, hi = float(values.min()) * 0.94, float(values.max()) * 1.08
        axis.set_yscale("log")
        axis.set_ylim(lo, hi)
        ticks = round_ticks(lo, hi)
        ticks = add_floor_tick(ticks, float(values.min()))
        axis.set_yticks(ticks)
        axis.set_yticklabels([sci(t) for t in ticks])
        axis.minorticks_off()
        if args.log_epoch:
            axis.set_xscale("log")
            axis.set_xlim(1, 300)
            axis.set_xticks([1, 3, 10, 30, 100, 300])
            axis.set_xticklabels(["1", "3", "10", "30", "100", "300"])
            axis.minorticks_off()
        else:
            axis.set_xlim(0, 300)
        axis.set_xlabel("Epoch")
        axis.set_title(f"{title}  ($p={p}$)", pad=3.5)
        axis.tick_params(length=2.4)
        axis.grid(True, which="major", lw=0.35, alpha=0.35)
        axis.legend(frameon=False, fontsize=7.0, loc="upper right",
                    handlelength=1.5, borderaxespad=0.4)
        report["cases"][key] = block

    axes[0].set_ylabel("Tuning MSE")

    stem = "training_curves_logx" if args.log_epoch else "training_curves"
    destination = ROOT / "figures" / f"{stem}.pdf"
    figure.savefig(destination, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)

    (ROOT / "evidence" / "TRAINING_CURVE_SUMMARY.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{'Benchmark':16s} {'model':6s} {'fits':>4} {'retained epochs':<28} {'rise':>7}")
    for key, block in report["cases"].items():
        for model, entry in block["models"].items():
            print(f"{key:16s} {model:6s} {entry['fits']:4d} "
                  f"{str(entry['best_epochs']):<28} {entry['mean_rise_percent']:6.1f}%")
    print(f"\nwrote {destination}")


if __name__ == "__main__":
    main()
