#!/usr/bin/env python3
"""Train HierDualFlightNet (any ablation mode) or matched baselines on prepared Aeolus caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from flight_delay.config import load_config
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.models.baselines import (
    AirportSTPNBaseline,
    TabularMLPBaseline,
    train_catboost_baseline,
)
from flight_delay.models.hierarchical_gnn import HierDualFlightNet
from flight_delay.training.metrics import compute_regression_metrics
from flight_delay.training.trainer import evaluate_model, train_neural_model, set_seed


ALL_MODELS = [
    "full",
    "airport_only",
    "airline_only",
    "flat_cell",
    "no_graph",
    "stpn_airport",
    "mlp",
    "catboost",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train flight-delay model or ablation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--save-dir", type=str, default="runs/default")
    parser.add_argument("--model", type=str, default="full", choices=ALL_MODELS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--snapshots-per-batch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.lr is not None:
        cfg.training.lr = args.lr
    if args.hidden_dim is not None:
        cfg.model.hidden_dim = args.hidden_dim
    if args.snapshots_per_batch is not None:
        cfg.training.snapshots_per_batch = args.snapshots_per_batch
    if args.seed is not None:
        cfg.training.seed = args.seed
    if args.no_amp:
        cfg.training.use_amp = False

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    graphs = DualGraphBundle.load(data_dir / "dual_graphs.npz")
    train_ds = SnapshotFlightDataset.from_npz(
        data_dir / f"train_{cfg.data.train_year}.npz",
        lookback_bins=cfg.data.lookback_bins,
        target_clip=cfg.data.train_target_clip,
    )
    val_ds = SnapshotFlightDataset.from_npz(
        data_dir / f"val_{cfg.data.val_year}.npz",
        lookback_bins=cfg.data.lookback_bins,
        target_clip=None,
    )
    test_ds = SnapshotFlightDataset.from_npz(
        data_dir / f"test_{cfg.data.test_year}.npz",
        lookback_bins=cfg.data.lookback_bins,
        target_clip=None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[train] model={args.model} | device={device} | "
        f"train={train_ds.num_flights:,} | val={val_ds.num_flights:,} | test={test_ds.num_flights:,}"
    )

    if args.model == "catboost":
        val_pred, test_pred = train_catboost_baseline(
            train_ds, val_ds, test_ds, use_gpu=(device.type == "cuda"), seed=cfg.training.seed
        )
        val_metrics = compute_regression_metrics(val_ds.flight_target_raw, val_pred)
        test_metrics = compute_regression_metrics(test_ds.flight_target_raw, test_pred)
        np.savez_compressed(
            save_dir / "catboost_test_preds.npz",
            y_pred=test_pred,
            y_true=test_ds.flight_target_raw,
            week_id=test_ds.flight_week_id,
        )
        result = {"run_name": "catboost", "val_metrics": val_metrics, "test_metrics": test_metrics}
        with open(save_dir / "catboost_test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[catboost] val_MAE={val_metrics['mae']:.2f}m | test_MAE={test_metrics['mae']:.2f}m | test_RMSE={test_metrics['rmse']:.2f}m")
        return

    set_seed(cfg.training.seed)
    if args.model in HierDualFlightNet.VALID_MODES:
        cfg.model.mode = args.model
        model = HierDualFlightNet(
            graph=graphs,
            num_cell_features=train_ds.num_cell_features,
            num_flight_features=train_ds.num_flight_features,
            cfg=cfg.model,
        )
    elif args.model == "stpn_airport":
        model = AirportSTPNBaseline(
            graph=graphs,
            num_cell_features=train_ds.num_cell_features,
            num_flight_features=train_ds.num_flight_features,
            cfg=cfg.model,
        )
    elif args.model == "mlp":
        model = TabularMLPBaseline(
            num_carriers=graphs.num_carriers,
            num_airports=graphs.num_airports,
            num_flight_features=train_ds.num_flight_features,
            num_hist_features=train_ds.num_hist_features,
            cfg=cfg.model,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    summary = train_neural_model(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        cfg=cfg.training,
        save_dir=save_dir,
        run_name=args.model,
        device=device,
    )

    test_metrics, y_pred, y_true, weeks = evaluate_model(
        model, test_ds, device,
        snapshots_per_batch=cfg.training.snapshots_per_batch,
        max_flights_per_batch=cfg.training.max_flights_per_batch,
        use_amp=cfg.training.use_amp,
    )
    np.savez_compressed(
        save_dir / f"{args.model}_test_preds.npz",
        y_pred=y_pred,
        y_true=y_true,
        week_id=weeks,
    )
    out = {
        "run_name": args.model,
        "num_params": summary["num_params"],
        "best_epoch": summary["best_epoch"],
        "val_metrics": summary["best_val_metrics"],
        "test_metrics": test_metrics,
    }
    with open(save_dir / f"{args.model}_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        f"[{args.model}] TEST (2024): MAE={test_metrics['mae']:.2f} min | "
        f"RMSE={test_metrics['rmse']:.2f} min | P90={test_metrics['p90_abs_err']:.2f} min | "
        f"F1(>15m)={test_metrics['f1_delay_gt15']:.3f}"
    )


if __name__ == "__main__":
    main()
