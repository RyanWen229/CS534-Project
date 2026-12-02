#!/usr/bin/env python3
"""Build schedule-only carrier/flight-number/day chain indices in raw NPZ order.

Matches Aeolus' public grouping definition. These are flight-number sequences,
not verified same-aircraft rotations. No weather or realized outcomes are inputs.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from flight_delay.data.aeolus_schema import load_aeolus_csv
from flight_delay.data.preprocessing import EntityVocab, _map_strings


def predecessor_indices(carriers, numbers, dates, departures, length=6):
    """Chronological, left-aligned histories including each current flight last."""
    n = len(carriers)
    order = np.lexsort((np.arange(n), departures, dates, numbers, carriers))
    changed = np.ones(n, dtype=bool)
    changed[1:] = ((carriers[order[1:]] != carriers[order[:-1]]) |
                   (numbers[order[1:]] != numbers[order[:-1]]) |
                   (dates[order[1:]] != dates[order[:-1]]))
    starts = np.maximum.accumulate(np.where(changed, np.arange(n), 0))
    lengths = np.minimum(np.arange(n) - starts + 1, length)
    indices = np.full((n, length), -1, dtype=np.int32)
    for column in range(length):
        pos = np.arange(n) - lengths + 1 + column
        valid = column < lengths
        indices[order[valid], column] = order[pos[valid]]
    valid_lengths = np.empty(n, dtype=np.int64)
    valid_lengths[order] = lengths
    return indices, valid_lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_60m"))
    args = parser.parse_args()
    vocab = EntityVocab.load(args.data_dir / "vocab.json")
    for split, year in (("train", 2022), ("val", 2023), ("test", 2024)):
        destination = args.data_dir / f"chain_{year}.npz"
        if destination.exists():
            print(f"[chain] Existing {destination}; skipping", flush=True)
            continue
        print(f"[chain] Auditing raw {year} and aligning schedule identifiers", flush=True)
        records = load_aeolus_csv(args.raw_dir / f"flight_with_weather_{year}.csv", weather_mode="none")
        if records.flight_number is None:
            raise ValueError("Raw data lacks OP_CARRIER_FL_NUM")
        carriers = _map_strings(records.carrier, vocab.carrier_to_id)
        origin = _map_strings(records.origin, vocab.airport_to_id)
        dest = _map_strings(records.dest, vocab.airport_to_id)
        eligible = (carriers >= 0) & (origin >= 0) & (dest >= 0) & np.isfinite(records.arr_delay)
        with np.load(args.data_dir / f"{split}_{year}.npz") as cached:
            for actual, key in ((records.sched_dep_utc[eligible], "flight_utc_min"),
                                (carriers[eligible], "flight_carrier_id"),
                                (origin[eligible], "flight_origin_id"), (dest[eligible], "flight_dest_id"),
                                (records.arr_delay[eligible], "flight_target")):
                if not np.array_equal(actual, cached[key]):
                    raise ValueError(f"{year} raw/cache row alignment mismatch for {key}")
        indices, lengths = predecessor_indices(carriers[eligible], records.flight_number[eligible],
                                              records.date_ymd[eligible], records.sched_dep_utc[eligible])
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, indices=indices, lengths=lengths,
                            sched_dep_utc=records.sched_dep_utc[eligible],
                            grouping=np.array("carrier/flight_number/date; schedule-only; no aircraft ID"))
        temporary.replace(destination)
        print(f"[chain] Saved {year}: {len(lengths):,} flights, {(lengths>1).sum():,} with predecessors", flush=True)
        del records, indices, lengths
        gc.collect()


if __name__ == "__main__":
    main()
