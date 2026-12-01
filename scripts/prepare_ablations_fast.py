#!/usr/bin/env python3
"""Fast, low-RAM single-pass preprocessor for 30-min and weather causality ablations.

Streams ONE year at a time (2022, 2023, 2024) using exact OpenFlights IANA-UTC + clock audit,
reuses the frozen 2022 vocab & dual graphs from data/processed_60m, and writes uncompressed .npz
caches for fast GPU loading:
  - data/processed_30m/                (bin=30m, K=12, weather=none)
  - data/processed_60m_orig_weather/   (bin=60m, K=6,  weather=origin_only)
  - data/processed_60m_all_weather/    (bin=60m, K=6,  weather=all)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from flight_delay.config import load_config
from flight_delay.data.aeolus_schema import RawFlightRecords, load_aeolus_csv
from flight_delay.data.graph_builder import DualGraphBundle, build_dual_graphs
from flight_delay.data.preprocessing import EntityVocab, build_split_tensors, fit_entity_vocab


def _with_weather(rec: RawFlightRecords, mode: str) -> RawFlightRecords:
    if mode == "none":
        return replace(rec, weather=None)
    if mode == "origin_only":
        return replace(rec, weather=rec.weather[:, :3].copy() if rec.weather is not None else None)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--ref-60m-dir", type=str, default="data/processed_60m")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["30m", "orig_weather", "all_weather"],
        choices=["30m", "orig_weather", "all_weather"],
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(args.raw_dir)
    ref_dir = Path(args.ref_60m_dir)

    variant_specs = {
        "30m": (Path("data/processed_30m"), 30, 12, "none"),
        "orig_weather": (Path("data/processed_60m_orig_weather"), 60, 6, "origin_only"),
        "all_weather": (Path("data/processed_60m_all_weather"), 60, 6, "all"),
    }
    todo = [v for v in args.variants if not (variant_specs[v][0] / "prepare_report.json").exists()]
    if not todo:
        print("[prep-fast] All requested variants already prepared.", flush=True)
        return

    vocab = EntityVocab.load(ref_dir / "vocab.json")
    graphs = DualGraphBundle.load(ref_dir / "dual_graphs.npz")
    for v in todo:
        out_dir = variant_specs[v][0]
        out_dir.mkdir(parents=True, exist_ok=True)
        vocab.save(out_dir / "vocab.json")
        graphs.save(out_dir / "dual_graphs.npz")

    t0 = time.perf_counter()
    summaries = {v: {} for v in todo}
    for split_name, yr, is_tr in [
        (f"train_{cfg.data.train_year}", cfg.data.train_year, True),
        (f"val_{cfg.data.val_year}", cfg.data.val_year, False),
        (f"test_{cfg.data.test_year}", cfg.data.test_year, False),
    ]:
        ts = time.perf_counter()
        print(f"[prep-fast] Loading {yr} CSV (exact IANA UTC + clock audit + weather) ...", flush=True)
        rec = load_aeolus_csv(
            raw_dir / f"flight_with_weather_{yr}.csv",
            weather_mode="all",
            openflights_path=cfg.data.openflights_path,
            audit_clocks=True,
        )
        print(f"[prep-fast] Loaded {yr}: {rec.num_flights:,} audited rows in {time.perf_counter()-ts:.1f}s", flush=True)

        for v in todo:
            out_dir, bm, kb, wm = variant_specs[v]
            tv = time.perf_counter()
            dcfg = replace(
                cfg.data,
                bin_minutes=bm,
                lookback_bins=kb,
                weather_mode=wm,
                use_weather=(wm != "none"),
            )
            tensors = build_split_tensors(_with_weather(rec, wm), vocab, dcfg, is_train=is_tr)
            np.savez(out_dir / f"{split_name}.npz", **tensors)
            summaries[v][split_name] = {
                "bins_shape": list(tensors["cell_bins"].shape),
                "eligible_flights": int(len(tensors["flight_target"])),
                "num_flight_features": int(tensors["flight_num_feats"].shape[1]),
            }
            print(
                f"[prep-fast] Saved {out_dir.name}/{split_name}.npz in {time.perf_counter()-tv:.1f}s | "
                f"bins={tensors['cell_bins'].shape}, flights={len(tensors['flight_target']):,}",
                flush=True,
            )
            del tensors
            gc.collect()

        del rec
        gc.collect()

    for v in todo:
        out_dir, bm, kb, wm = variant_specs[v]
        report = {
            "bin_minutes": bm,
            "lookback_bins": kb,
            "weather_mode": wm,
            "audit_clocks": True,
            "vocab": {"carriers": vocab.num_carriers, "airports": vocab.num_airports, "cells": vocab.num_cells},
            "graphs": {"apt_edges": int(graphs.apt_edge_index.shape[1]), "flow_edges": int(graphs.flow_edge_index.shape[1])},
            "splits": summaries[v],
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[prep-fast] All variants finished in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
