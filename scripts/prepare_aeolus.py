#!/usr/bin/env python3
"""Preprocess Aeolus 2022/2023/2024 CSVs (or generate synthetic data) into compact snapshot caches.

Outputs under `--output-dir`:
  - vocab.json           Frozen training-only carrier, airport, and cell vocabularies
  - dual_graphs.npz      Frozen Graph 1 (G_apt), Graph 2 (G_flow), and hierarchy incidence maps
  - train_2022.npz       Strictly causal snapshot tensor + flight arrays for 2022
  - val_2023.npz         Strictly causal snapshot tensor + flight arrays for 2023
  - test_2024.npz        Strictly causal snapshot tensor + flight arrays for 2024
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np

from flight_delay.config import load_config
from flight_delay.data.aeolus_schema import (
    generate_synthetic_aeolus,
    load_aeolus_csv,
    resolve_weather_mode,
)
from flight_delay.data.graph_builder import build_dual_graphs
from flight_delay.data.preprocessing import build_split_tensors, fit_entity_vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Aeolus snapshot tensors and frozen dual graphs.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--raw-dir", type=str, default=None, help="Directory containing flight_with_weather_{2022,2023,2024}.csv")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic Aeolus data for smoke testing")
    parser.add_argument("--max-days", type=int, default=None, help="Optional cap on days per year for fast prototyping")
    parser.add_argument("--bin-minutes", type=int, default=None, help="Override snapshot bin width in minutes (e.g. 60 or 30)")
    parser.add_argument("--lookback-bins", type=int, default=None, help="Override lookback bins (e.g. 6 for 60m, 12 for 30m)")
    parser.add_argument("--use-weather", action="store_true", help="Include all 6 Meteostat weather features (alias for --weather-mode all)")
    parser.add_argument("--weather-mode", type=str, default=None, choices=["none", "origin_only", "all"], help="Weather feature mode")
    parser.add_argument("--openflights-path", type=str, default=None, help="Path to openflights_airports.dat for exact IANA UTC")
    parser.add_argument("--no-audit-clocks", action="store_true", help="Disable clock consistency rejection audit")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.bin_minutes is not None:
        cfg.data.bin_minutes = args.bin_minutes
    if args.lookback_bins is not None:
        cfg.data.lookback_bins = args.lookback_bins
    if args.weather_mode is not None:
        cfg.data.weather_mode = args.weather_mode
        cfg.data.use_weather = args.weather_mode != "none"
    elif args.use_weather:
        cfg.data.weather_mode = "all"
        cfg.data.use_weather = True
    if args.openflights_path is not None:
        cfg.data.openflights_path = args.openflights_path
    if args.no_audit_clocks:
        cfg.data.audit_clocks = False

    w_mode = resolve_weather_mode(cfg.data.use_weather, cfg.data.weather_mode)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.synthetic:
        print("[prepare] Generating synthetic Aeolus splits (2022/2023/2024)...")
        days = args.max_days or 10
        cfg.data.min_cell_flights = 5

        def load_split(year, seed_offset):
            return generate_synthetic_aeolus(
                year, num_days=days, seed=cfg.training.seed + seed_offset,
                use_weather=(w_mode != "none"),
            )
    else:
        if args.raw_dir is None:
            raise ValueError("Provide --raw-dir pointing to Aeolus CSVs or pass --synthetic.")
        raw_dir = Path(args.raw_dir)
        tr_path = raw_dir / f"flight_with_weather_{cfg.data.train_year}.csv"
        va_path = raw_dir / f"flight_with_weather_{cfg.data.val_year}.csv"
        te_path = raw_dir / f"flight_with_weather_{cfg.data.test_year}.csv"
        for p in (tr_path, va_path, te_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing Aeolus CSV: {p}")

        print(
            f"[prepare] Loading {tr_path.name}, {va_path.name}, {te_path.name} "
            f"(bin={cfg.data.bin_minutes}m, K={cfg.data.lookback_bins}, weather={w_mode}, audit={cfg.data.audit_clocks}) ..."
        )
        def load_split(year, _seed_offset):
            return load_aeolus_csv(
                raw_dir / f"flight_with_weather_{year}.csv", weather_mode=w_mode,
                max_days=args.max_days, openflights_path=cfg.data.openflights_path,
                audit_clocks=cfg.data.audit_clocks,
            )

    rec = load_split(cfg.data.train_year, 0)

    # 1. Fit frozen vocabularies strictly on training year (2022)
    vocab = fit_entity_vocab(rec, min_cell_flights=cfg.data.min_cell_flights)
    vocab.save(out_dir / "vocab.json")
    print(
        f"[prepare] Vocab fitted on {cfg.data.train_year}: "
        f"{vocab.num_carriers} carriers, {vocab.num_airports} airports, {vocab.num_cells} active cells"
    )

    # 2. Build frozen Dual Graphs (G_apt + G_flow) + Hierarchy maps strictly on training year (2022)
    graphs = build_dual_graphs(rec, vocab, cfg.graph)
    graphs.save(out_dir / "dual_graphs.npz")
    print(
        f"[prepare] Built frozen graphs: "
        f"G_apt edges={graphs.apt_edge_index.shape[1]:,}, "
        f"G_flow edges={graphs.flow_edge_index.shape[1]:,}"
    )

    # 3. Build strictly causal snapshot tensors for each split
    split_summaries = {}
    for seed_offset, (split, year) in enumerate((
        ("train", cfg.data.train_year), ("val", cfg.data.val_year), ("test", cfg.data.test_year),
    )):
        name = f"{split}_{year}"
        if split != "train":
            rec = load_split(year, seed_offset)
        print(f"[prepare] Building {name} ({rec.num_flights:,} audited flights) ...", flush=True)
        tensors = build_split_tensors(rec, vocab, cfg.data, is_train=split == "train")
        save_path = out_dir / f"{name}.npz"
        np.savez_compressed(save_path, **tensors)
        split_summaries[name] = {
            "audit": rec.audit_stats,
            "bins_shape": list(tensors["cell_bins"].shape),
            "eligible_flights": int(len(tensors["flight_target"])),
            "unseen_orig_cell": int((tensors["flight_orig_cell_id"] < 0).sum()),
            "unseen_dest_cell": int((tensors["flight_dest_cell_id"] < 0).sum()),
            "target_mean": float(np.mean(tensors["flight_target"])),
            "target_median": float(np.median(tensors["flight_target"])),
        }
        print(
            f"[prepare] Saved {save_path.name}: "
            f"bins={tensors['cell_bins'].shape}, eligible_flights={len(tensors['flight_target']):,}"
        )
        del rec, tensors

    meta_report = {
        "bin_minutes": cfg.data.bin_minutes,
        "lookback_bins": cfg.data.lookback_bins,
        "weather_mode": w_mode,
        "audit_clocks": cfg.data.audit_clocks,
        "vocab": {
            "carriers": vocab.num_carriers,
            "airports": vocab.num_airports,
            "cells": vocab.num_cells,
        },
        "graphs": {
            "apt_edges": int(graphs.apt_edge_index.shape[1]),
            "flow_edges": int(graphs.flow_edge_index.shape[1]),
        },
        "splits": split_summaries,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(meta_report, f, indent=2)

    print(f"[prepare] Done in {time.perf_counter() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
