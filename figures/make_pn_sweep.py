#!/usr/bin/env python3
"""Sensor-resolution and sample-size diagnostic for all three benchmarks.

One column per benchmark on a common sensor-grid axis, so the three are read the
same way.  Top row: mean test error, one line per training set size, plain solid
and FAST dashed.  Bottom row: the FAST reduction relative to a plain branch in
the same cell, filled towards zero so that a curve rising to the right is the
statement the sweep is making.

Corner cells carry five paired model seeds; interior cells carry one seed and are
descriptive.

The script also writes the LaTeX table of reductions in the manuscript style.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


PROJECT = REPO_ROOT
ROOT = REPO_ROOT / "runs"

GRIDS = [8, 16, 32, 64]          # every fitted cell, reported in the table
PLOT_GRIDS = [16, 32, 64]        # grids at which every active disk contains a sensor
SAMPLES = [20, 60, 240]
NCOLOR = {20: "#C0392B", 60: "#B7950B", 240: "#1B4F72"}
NWIDTH = {20: 1.0, 60: 1.0, 240: 1.7}

# One tick per visible level, written as a plain decimal so that no axis label
# falls back to a different maths font.
CASES = [("nse", "Navier–Stokes"), ("darcy", "Darcy"), ("wave", "Terminal wave")]

def drop_edge_ticks(ticks: list[float], lo: float, hi: float,
                    margin: float = 0.08) -> list[float]:
    """Discard ticks that sit within `margin` of either end of a log axis."""
    import math

    span = math.log10(hi / lo)
    return [t for t in ticks
            if margin <= math.log10(t / lo) / span <= 1.0 - margin]


def cap_ticks(ticks: list[float], limit: int = 4) -> list[float]:
    """Thin a tick list to at most `limit` entries, keeping both ends."""
    if len(ticks) <= limit:
        return ticks
    step = (len(ticks) - 1) / (limit - 1)
    return [ticks[round(i * step)] for i in range(limit)]


def add_floor_tick(ticks: list[float], minimum: float) -> list[float]:
    """Mark the level of the lowest curve when no tick sits near it.

    Without this the bottom of a panel can fall well below its lowest label, so
    the reader cannot tell what level the lowest curve holds.
    """
    import math

    if ticks and minimum >= ticks[0] * 0.88:
        return ticks
    ladder = [m * 10.0 ** e for e in range(-5, 3)
              for m in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0)]
    nearest = min(ladder, key=lambda v: abs(math.log10(v / minimum)))
    return sorted(set(ticks) | {nearest})


def label(value: float) -> str:
    return f"{value:g}"


def ladder_ticks(lo: float, hi: float) -> list[float]:
    """Ladder values 1, 2, 5 per decade that fall inside a range.

    Restricting the ticks to this ladder keeps the gap between labels the same
    on every panel, rather than densifying when a benchmark spans less.
    """
    import math

    return sorted(m * 10.0 ** e
                  for e in range(math.floor(math.log10(lo)),
                                 math.ceil(math.log10(hi)) + 1)
                  for m in (1.0, 2.0, 5.0)
                  if lo <= m * 10.0 ** e <= hi)


def nse_cells() -> dict:
    """Twelve single-seed cells, with the four corners replaced by five-seed sets."""
    pilot = json.loads((PROJECT / "output/pn_phase_nse_v1/PILOT_SUMMARY.json")
                       .read_text(encoding="utf-8"))["rows"]
    cell = {(int(r["q"]), int(r["n"]), r["model"]): [float(r["test_mean"])]
            for r in pilot}
    corners = json.loads((PROJECT / "output/fixed_budget_revision_v1/evidence"
                          / "NSE_PN_CORNER_STABILITY_SUMMARY.json")
                         .read_text(encoding="utf-8"))["rows"]
    for row in corners:
        q, n = int(row["q"]), int(row["n"])
        cell[(q, n, "plain")] = [float(v) for v in row["plain_seed_means"]]
        cell[(q, n, "fast")] = [float(v) for v in row["fast_seed_means"]]
    return cell


def designed_cells(case: str) -> dict:
    payload = json.loads((ROOT / "evidence" / f"PN_SWEEP_{case.upper()}.json")
                         .read_text(encoding="utf-8"))
    cell = defaultdict(list)
    for r in payload["results"]:
        cell[(int(r["q"]), int(r["n"]), r["model"])].append(float(r["test"]))
    return cell


def latex_table(data: dict) -> str:
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{FAST reduction in mean relative $L_2$ error against a plain branch "
        r"at the same sensor grid and training set size. Positive values favour FAST. "
        r"Reading down a column gives the dependence on the branch dimension at a fixed "
        r"sample size. On the two designed benchmarks the localized scatterers are wider "
        r"than the sensor spacing only from the $32\times32$ grid onwards, so the two "
        r"coarsest rows sample a different input distribution.}",
        r"\label{tab:app_pn_sweep}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\small",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Navier--Stokes} & \multicolumn{3}{c}{Darcy}"
        r" & \multicolumn{3}{c}{Terminal wave}\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Sensor grid & $n=20$ & $60$ & $240$ & $n=20$ & $60$ & $240$"
        r" & $n=20$ & $60$ & $240$\\",
        r"\midrule",
    ]
    for q in GRIDS:
        entries = []
        for case, _ in CASES:
            for n in SAMPLES:
                a = np.asarray(data[case][(q, n, "plain")])
                b = np.asarray(data[case][(q, n, "fast")])
                entries.append(f"${100.0 * (a.mean() - b.mean()) / a.mean():+.1f}$")
        lines.append(f"${q}\\times{q}$ & " + " & ".join(entries) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all_grids", action="store_true",
                        help="also draw the 8x8 grid, at which the designed "
                             "benchmarks no longer resolve their scatterers")
    args = parser.parse_args()
    grids = GRIDS if args.all_grids else PLOT_GRIDS

    data = {"nse": nse_cells(), "darcy": designed_cells("darcy"),
            "wave": designed_cells("wave")}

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
    figure, axes = plt.subplots(2, 3, figsize=(7.25, 3.45),
                                gridspec_kw={"height_ratios": [1.0, 1.0]})
    figure.subplots_adjust(left=0.072, right=0.985, bottom=0.205, top=0.930,
                           wspace=0.22, hspace=0.10)

    report = {"status": "complete", "cells": {}}
    x = np.arange(len(grids), dtype=float)

    for column, (case, title) in enumerate(CASES):
        cell = data[case]
        top, bottom = axes[0, column], axes[1, column]
        block = {}

        for axis in (top, bottom):
            axis.set_xlim(-0.10, len(grids) - 0.90)
            axis.set_xticks(x)
            axis.set_xticklabels([f"{q}$\\times${q}" for q in grids])
            axis.tick_params(length=2.4)
            axis.grid(True, lw=0.32, alpha=0.35, zorder=1)
        # the grids are labelled once, under the column
        top.set_xticklabels([])
        bottom.set_xlabel("Sensor grid")

        for n in SAMPLES:
            pl, fa, pe, fe, gains = [], [], [], [], []
            for q in grids:
                a = np.asarray(cell[(q, n, "plain")])
                b = np.asarray(cell[(q, n, "fast")])
                pl.append(a.mean()); fa.append(b.mean())
                pe.append(a.std(ddof=1) if a.size > 1 else 0.0)
                fe.append(b.std(ddof=1) if b.size > 1 else 0.0)
                gains.append(100.0 * (a.mean() - b.mean()) / a.mean())
                block[f"q{q}_n{n}"] = {"seeds": int(a.size), "plain": float(a.mean()),
                                       "fast": float(b.mean()),
                                       "gain_percent": float(gains[-1])}
            c, w = NCOLOR[n], NWIDTH[n]
            top.errorbar(x, fa, yerr=fe, color=c, lw=w, ls="-", marker="o", ms=3.0,
                         capsize=1.8, elinewidth=0.7, zorder=3, label=f"$n={n}$")
            top.errorbar(x, pl, yerr=pe, color=c, lw=w, ls="--", marker="s", ms=2.8,
                         mfc="white", capsize=1.8, elinewidth=0.7, zorder=3)
            bottom.plot(x, gains, color=c, lw=w + 0.2, marker="o", ms=3.4, zorder=4)

        levels = [v for e in block.values() for v in (e["plain"], e["fast"])]
        low, high = min(levels), max(levels)
        # a ladder value just outside the data still deserves a label, so the
        # axis is padded around the union of the data and the chosen ticks
        ticks = ladder_ticks(low / 1.15, high * 1.15)
        low, high = min(low, ticks[0]), max(high, ticks[-1])
        pad = 0.10 * math.log10(high / low)
        lo, hi = low * 10.0 ** (-pad), high * 10.0 ** pad
        ticks = cap_ticks(drop_edge_ticks(ticks, lo, hi, margin=0.05))
        top.set_yscale("log")
        top.set_ylim(lo, hi)
        top.set_yticks(ticks)
        top.set_yticklabels([label(t) for t in ticks])
        top.minorticks_off()
        top.set_title(title, pad=4.0)

        bottom.margins(y=0.10)
        bottom.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
        report["cells"][case] = block
        if column == 0:
            top.set_ylabel("Mean relative $L_2$")
            bottom.set_ylabel("FAST reduction (%)")
            keys = [Line2D([], [], color=NCOLOR[n], lw=1.6, label=f"$n={n}$")
                    for n in SAMPLES]
            keys += [
                Line2D([], [], color="0.25", ls="-", lw=1.3, marker="o", ms=3.0,
                       label="FAST-DeepONet"),
                Line2D([], [], color="0.25", ls="--", lw=1.3, marker="s", ms=2.8,
                       mfc="white", label="Plain DeepONet"),
            ]
            figure.legend(handles=keys, frameon=False, ncol=5, loc="lower center",
                          bbox_to_anchor=(0.5, 0.002), columnspacing=1.3,
                          handlelength=2.2, handletextpad=0.5)

    stem = "pn_sweep_all_64" if args.all_grids else "pn_sweep_all"
    destination = ROOT / "figures" / f"{stem}.pdf"
    figure.savefig(destination, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)

    if not args.all_grids:
        (ROOT / "evidence" / "PN_SWEEP_FIGURE.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (ROOT / "figures" / "pn_sweep_table.tex").write_text(latex_table(data), encoding="utf-8")

    print(f"{'grid':>8} |" + "".join(f"{t:>27}" for _, t in CASES))
    print(f"{'':8} |" + "".join(f"{'n=20':>8}{'n=60':>9}{'n=240':>10}" for _ in CASES))
    print("-" * 89)
    for q in GRIDS:
        line = f"{q:3d}x{q:<4d}|"
        for case, _ in CASES:
            for n, wdt in zip(SAMPLES, (8, 9, 10)):
                a = np.asarray(data[case][(q, n, "plain")])
                b = np.asarray(data[case][(q, n, "fast")])
                line += f"{100.0 * (a.mean() - b.mean()) / a.mean():+{wdt}.1f}"
        print(line + ("" if q in grids else "   (table only)"))
    print(f"\nwrote {destination}")


if __name__ == "__main__":
    main()
