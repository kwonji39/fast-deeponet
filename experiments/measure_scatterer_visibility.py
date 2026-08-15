#!/usr/bin/env python3
"""How much of the localized input structure each sensor grid can see.

The sweep coarsens the branch by point sampling, so a scatterer narrower than
the sensor spacing can fall between sensors and never enter the branch input.
This script measures that directly on the training bank of each designed
benchmark: for every active disk it asks whether any sensor lands inside it, and
what fraction of the disk support survives sampling.

The result decides which grids the sweep figure may show.  A grid at which some
disks are invisible is not a lower-dimensional view of the same input
distribution, it is a different one.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import numpy as np
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "runs"
GRIDS = [8, 16, 32, 64]
CASES = {
    "darcy": {"pattern": ROOT / "data/darcy/train/*.npz", "radius": 0.045},
    "wave": {"pattern": ROOT / "data/wave/train/*.npz", "radius": 0.05},
}
NATIVE = 64


def main() -> None:
    report = {"status": "complete",
              "definition": {
                  "disks_seen": "share of active disks containing at least one sensor",
                  "support_kept": "share of disk-support coordinates read by a sensor",
                  "sampling": "point sampling on a q x q lattice, as in the branch loader",
              },
              "cases": {}}

    for case, cfg in CASES.items():
        files = sorted(glob.glob(str(cfg["pattern"])))
        masks = [np.load(f, allow_pickle=True)["sparse_mask"].reshape(NATIVE, NATIVE) > 0
                 for f in files]
        rows = []
        for q in GRIDS:
            index = np.linspace(0, NATIVE - 1, q).round().astype(int)
            sampled = np.zeros((NATIVE, NATIVE), dtype=bool)
            sampled[np.ix_(index, index)] = True
            seen = disks = kept = support = 0
            for mask in masks:
                labelled, count = ndimage.label(mask)
                for d in range(1, count + 1):
                    disks += 1
                    seen += bool((labelled == d).any() and ((labelled == d) & sampled).any())
                support += int(mask.sum())
                kept += int((mask & sampled).sum())
            rows.append({
                "grid": q, "p": q * q, "sensor_spacing": 1.0 / q,
                "disk_diameter_over_spacing": 2.0 * cfg["radius"] * q,
                "disks_seen_percent": 100.0 * seen / disks,
                "support_kept_percent": 100.0 * kept / support,
            })
        report["cases"][case] = {"fields": len(masks), "radius": cfg["radius"],
                                 "rows": rows}

    out = ROOT / "evidence" / "SCATTERER_VISIBILITY.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"{'case':6s} {'grid':>7} {'diam/spacing':>13} {'disks seen':>11} {'support kept':>13}")
    for case, block in report["cases"].items():
        for row in block["rows"]:
            print(f"{case:6s} {row['grid']:3d}x{row['grid']:<3d} "
                  f"{row['disk_diameter_over_spacing']:13.2f} "
                  f"{row['disks_seen_percent']:10.1f}% {row['support_kept_percent']:12.1f}%")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
