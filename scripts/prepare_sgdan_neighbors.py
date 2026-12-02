#!/usr/bin/env python3
"""Schedule-only FDF/FAF neighborhoods for a documented SGDAN adaptation."""
import argparse
from pathlib import Path
import sys
import numpy as np


def airport_neighbors(airports, departures, width=8):
    """Bounded earlier-scheduled neighbors in the same airport/hour, including self."""
    n = len(airports)
    bins = np.floor(departures / 60).astype(np.int64)
    order = np.lexsort((np.arange(n), departures, bins, airports))
    changes = np.ones(n, dtype=bool)
    changes[1:] = ((airports[order[1:]] != airports[order[:-1]]) |
                   (bins[order[1:]] != bins[order[:-1]]))
    starts = np.maximum.accumulate(np.where(changes, np.arange(n), 0))
    result = np.full((n, width), -1, dtype=np.int32)
    positions = np.arange(n)
    for lag in range(width):
        valid = positions - lag >= starts
        result[order[valid], lag] = order[positions[valid] - lag]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_60m"))
    args = parser.parse_args()
    for split, year in (("train", 2022), ("val", 2023), ("test", 2024)):
        output = args.data_dir / f"sgdan_neighbors_{year}.npz"
        if output.exists():
            continue
        with np.load(args.data_dir / f"{split}_{year}.npz") as data:
            departures = data["flight_utc_min"]
            departure = airport_neighbors(data["flight_origin_id"], departures)
            arrival = airport_neighbors(data["flight_dest_id"], departures)
        temporary = output.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, neighbors=np.stack([departure, arrival], axis=1),
                            sched_dep_utc=departures)
        temporary.replace(output)
        print(f"[sgdan] Saved {output}: {len(departures):,} nodes", flush=True)


if __name__ == "__main__":
    main()
