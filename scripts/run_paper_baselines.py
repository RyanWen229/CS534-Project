#!/usr/bin/env python3
"""Train source-backed airport baseline adaptations on the matched cross-year split."""
from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from flight_delay.config import load_config
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.models.paper_baselines import PaperAirportLSTM, PaperSTPN, STPN_URL, load_stpn
from flight_delay.training.trainer import evaluate_model, resolve_device, set_seed, train_neural_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["stpn", "lstm", "dst_gat"], default=["stpn", "lstm", "dst_gat"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_60m"))
    parser.add_argument("--save-dir", type=Path, default=Path("runs/paper_baselines"))
    parser.add_argument("--stpn-source", type=Path, default=Path("data/external_sources/stpn_model.py"))
    parser.add_argument("--fetch-stpn", action="store_true", help="Download checksum-pinned author source and exit")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--snapshots-per-batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--loss", default="huber", choices=["huber", "mse", "l1"])
    args = parser.parse_args()
    if args.fetch_stpn:
        args.stpn_source.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(STPN_URL, timeout=60) as response:
            source = response.read()
        temporary = args.stpn_source.with_suffix(".download")
        temporary.write_bytes(source)
        load_stpn(temporary)
        temporary.replace(args.stpn_source)
        print(f"Verified STPN source: {args.stpn_source}")
        return
    if args.epochs < 1 or args.snapshots_per_batch < 1:
        parser.error("epochs and snapshots-per-batch must be positive")
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    cfg.training.epochs, cfg.training.patience = args.epochs, args.patience
    cfg.training.snapshots_per_batch = args.snapshots_per_batch
    cfg.training.seed, cfg.training.loss = args.seed, args.loss
    cfg.training.max_flights_per_batch = 8192
    device = resolve_device(args.device)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    graph = DualGraphBundle.load(args.data_dir / "dual_graphs.npz")
    print(f"[paper] Loading train and validation caches; device={device}", flush=True)
    train = SnapshotFlightDataset.from_npz(args.data_dir / "train_2022.npz", target_clip=cfg.data.train_target_clip)
    val = SnapshotFlightDataset.from_npz(args.data_dir / "val_2023.npz")
    for name in args.models:
        run_name = f"{name}_flight_adapter"
        directory = args.save_dir / run_name
        directory.mkdir(parents=True, exist_ok=True)
        provenance = {
            "model": name, "paper_reproduction": False,
            "adaptation": "frozen training graph, mean cell histories, common flight readout; weather disabled",
            "source": STPN_URL if name == "stpn" else "https://github.com/junzis/atdelay",
            "training": asdict(cfg.training), "model_config": asdict(cfg.model),
            "data_dir": str(args.data_dir.resolve()),
        }
        config_path = directory / "provenance.json"
        if config_path.exists() and json.loads(config_path.read_text()) != provenance:
            raise ValueError(f"Configuration differs from existing run: {directory}; use a new save-dir")
        config_path.write_text(json.dumps(provenance, indent=2) + "\n")
        set_seed(args.seed)
        if name == "stpn":
            model = PaperSTPN(graph, train.num_cell_features, train.num_flight_features, cfg.model, args.stpn_source)
        else:
            model = PaperAirportLSTM(graph, train.num_cell_features, train.num_flight_features, cfg.model, use_gat=name == "dst_gat")
        summary_path = directory / f"{run_name}_summary.json"
        if summary_path.exists():
            state = torch.load(directory / f"{run_name}_best.pt", map_location=device, weights_only=False)
            model.load_state_dict(state["model_state"])
            model.to(device)
        else:
            print(f"[paper] Starting {run_name}; params={sum(p.numel() for p in model.parameters()):,}", flush=True)
            started = time.monotonic()
            train_neural_model(model, train, val, cfg.training, directory, run_name, device=device)
            print(f"[paper] Training completed in {time.monotonic()-started:.0f}s", flush=True)
        val_metrics, val_pred, _, _ = evaluate_model(model, val, device, snapshots_per_batch=args.snapshots_per_batch)
        np.save(directory / "val_preds.npy", val_pred)
        test = SnapshotFlightDataset.from_npz(args.data_dir / "test_2024.npz")
        test_metrics, pred, true, weeks = evaluate_model(model, test, device, snapshots_per_batch=args.snapshots_per_batch)
        np.save(directory / "test_preds.npy", pred)
        np.savez(directory / f"{run_name}_test_preds.npz", y_pred=pred, y_true=true, week_id=weeks)
        result = dict(run_name=run_name, external_baseline=True, paper_reproduction=False,
                      num_params=sum(p.numel() for p in model.parameters()), val_metrics=val_metrics, test_metrics=test_metrics)
        (directory / f"{run_name}_test_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        del model, test, pred, true, weeks, val_pred
        gc.collect()


if __name__ == "__main__":
    main()
