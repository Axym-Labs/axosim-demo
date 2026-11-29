"""Does the population settle to a fixed point or keep oscillating under a held still?

Descriptive companion to the film's held-still dynamics gate. For every held still of a
finished film run (``natural-manifold run``), the recorded voltage of the 2,884 film cells is
split into 0.5 s bins from the end of the one-second transition to the end of the window.
Per bin it reports the population fluctuation (temporal standard deviation of each cell's
voltage within the bin, root mean square over cells, mV) and the population speed (root mean
square over cells of the voltage change per 5 ms sample, mV). A sustained oscillation keeps
both roughly constant across the hold; an approach to a fixed point makes both decay.

    .venv-medium/bin/python scripts/held_still_settling.py --config configs/natural_film_v4_small.json \
        --result data/natural_manifold/result-v4-small --output data/natural_manifold/result-v4-small/held-still-settling.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def settling(config, result, *, bin_seconds=0.5, start_seconds=1.0, scale_mv=10.0):
    contract = json.loads(Path(config).read_text())
    dt = float(contract["source_dt_seconds"])
    kinds = set(contract["dynamics"].get("scene_kinds", ["held-frame"]))
    rows = []
    for index, scene in enumerate(contract["scenes"]):
        if scene["kind"] not in kinds:
            continue
        with np.load(Path(result) / f"manifold-dynamic-{index + 1:02d}.npz") as data:
            values = data["dynamic"].reshape(len(data["dynamic"]), -1).astype(np.float64) * scale_mv
        per_bin = round(bin_seconds / dt)
        first = round(start_seconds / dt)
        bins = []
        for begin in range(first, len(values) - per_bin + 1, per_bin):
            window = values[begin : begin + per_bin]
            cell_std = window.std(axis=0)
            bins.append({
                "start_seconds": begin * dt,
                "fluctuation_mv": float(np.sqrt(np.mean(window.var(axis=0)))),
                "cell_std_median_mv": float(np.median(cell_std)),
                "cell_std_p95_mv": float(np.percentile(cell_std, 95)),
                "cells_above_1mv": int((cell_std > 1.0).sum()),
                "speed_mv_per_sample": float(np.sqrt(np.mean(np.diff(window, axis=0) ** 2))),
            })
        rows.append({
            "name": scene["name"],
            "bins": bins,
            "last_to_first_fluctuation": bins[-1]["fluctuation_mv"] / max(bins[0]["fluctuation_mv"], 1e-12),
            "last_to_first_speed": bins[-1]["speed_mv_per_sample"] / max(bins[0]["speed_mv_per_sample"], 1e-12),
        })
    return {"object": "held-still population fluctuation and speed per 0.5 s bin (mV)", "stills": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = settling(args.config, args.result)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for row in report["stills"]:
        print(row["name"], "fluctuation", [round(b["fluctuation_mv"], 3) for b in row["bins"]],
              "speed", [round(b["speed_mv_per_sample"], 4) for b in row["bins"]],
              "median cell std", [round(b["cell_std_median_mv"], 4) for b in row["bins"]],
              "cells >1 mV", [b["cells_above_1mv"] for b in row["bins"]])


if __name__ == "__main__":
    main()
