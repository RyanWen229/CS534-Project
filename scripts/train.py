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
    "rewired_graph",
    "stpn_airport",
    "mlp",
    "catboost",
    "constant_median",
    "constant_mean",
]


def _save_test_preds(save_path: Path, test_ds: SnapshotFlightDataset, y_pred: np.ndarray, gates=None) -> None:
    payload = {
        "y_pred": y_pred.astype(np.float32),
        "y_true": test_ds.flight_target_raw.astype(np.float32),
        "week_id": test_ds.flight_week_id,
        "date_ymd": test_ds.flight_date_ymd,
        "month": test_ds.flight_month,
        "carrier_id": test_ds.flight_carrier_id,
        "origin_id": test_ds.flight_origin_id,
        "dest_id": test_ds.flight_dest_id,
        "orig_cell_id": test_ds.flight_orig_cell_id,
        "dest_cell_id": test_ds.flight_dest_cell_id,
    }
    if gates is not None:
        for k, v in gates.items():
            payload[k] = v.astype(np.float32)
    np.savez_compressed(save_path, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train flight-delay model or ablation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--save-dir", type=str, default="runs/default")
    parser.add_argument("--model", type=str, default="full", choices=ALL_MODELS)
    parser.add_argument("--run-name", type=str, default=None, help="Custom output file prefix (defaults to --model)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--lookback-bins", type=int, default=None)
    parser.add_argument("--snapshots-per-batch", type=int, default=None)
    parser.add_argument("--max-flights-per-batch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--loss", type=str, default=None, choices=["huber", "l1", "mse"])
    parser.add_argument("--catboost-loss", type=str, default=None, help="CatBoost loss (MAE, RMSE, Huber)")
    parser.add_argument("--no-activity-mask", action="store_true", help="Disable active-cell masking in HierarchicalBottomUpPool")
    parser.add_argument("--save-gates", action="store_true", help="Save per-flight airport/airline gates on 2024 test set")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.patience is not None:
        cfg.training.patience = args.patience
    if args.lr is not None:
        cfg.training.lr = args.lr
    if args.hidden_dim is not None:
        cfg.model.hidden_dim = args.hidden_dim
    if args.lookback_bins is not None:
        cfg.data.lookback_bins = args.lookback_bins
    if args.snapshots_per_batch is not None:
        cfg.training.snapshots_per_batch = args.snapshots_per_batch
    if args.max_flights_per_batch is not None:
        cfg.training.max_flights_per_batch = args.max_flights_per_batch
    if args.seed is not None:
        cfg.training.seed = args.seed
    if args.loss is not None:
        cfg.training.loss = args.loss
    if args.catboost_loss is not None:
        cfg.training.catboost_loss = args.catboost_loss
    if args.no_activity_mask:
        cfg.model.use_activity_mask = False
    if args.no_amp:
        cfg.training.use_amp = False

    run_name = args.run_name or args.model
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect lookback_bins from prepare_report.json if not explicitly overridden
    prep_report = data_dir / "prepare_report.json"
    if args.lookback_bins is None and prep_report.exists():
        with open(prep_report, "r", encoding="utf-8") as f:
            pr = json.load(f)
        if "lookback_bins" in pr:
            cfg.data.lookback_bins = int(pr["lookback_bins"])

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
        f"[train] run={run_name} | model={args.model} | device={device} | seed={cfg.training.seed} | "
        f"loss={cfg.training.loss} | mask={cfg.model.use_activity_mask} | "
        f"train={train_ds.num_flights:,} | val={val_ds.num_flights:,} | test={test_ds.num_flights:,}"
    )

    if args.model in ("constant_median", "constant_mean"):
        const_val = float(
            np.median(train_ds.flight_target_raw)
            if args.model == "constant_median"
            else np.mean(train_ds.flight_target_raw)
        )
        val_pred = np.full(val_ds.num_flights, const_val, dtype=np.float32)
        test_pred = np.full(test_ds.num_flights, const_val, dtype=np.float32)
        val_metrics = compute_regression_metrics(val_ds.flight_target_raw, val_pred)
        test_metrics = compute_regression_metrics(test_ds.flight_target_raw, test_pred)
        _save_test_preds(save_dir / f"{run_name}_test_preds.npz", test_ds, test_pred)
        result = {
            "run_name": run_name,
            "model": args.model,
            "constant_value": const_val,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        with open(save_dir / f"{run_name}_test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[{run_name}] const={const_val:.3f}m | val_MAE={val_metrics['mae']:.2f}m | test_MAE={test_metrics['mae']:.2f}m | test_RMSE={test_metrics['rmse']:.2f}m")
        return

    if args.model == "catboost":
        val_pred, test_pred = train_catboost_baseline(
            train_ds, val_ds, test_ds,
            use_gpu=(device.type == "cuda"),
            seed=cfg.training.seed,
            loss_function=cfg.training.catboost_loss,
        )
        val_metrics = compute_regression_metrics(val_ds.flight_target_raw, val_pred)
        test_metrics = compute_regression_metrics(test_ds.flight_target_raw, test_pred)
        _save_test_preds(save_dir / f"{run_name}_test_preds.npz", test_ds, test_pred)
        result = {
            "run_name": run_name,
            "model": "catboost",
            "seed": cfg.training.seed,
            "loss": cfg.training.catboost_loss,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        with open(save_dir / f"{run_name}_test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[{run_name}] val_MAE={val_metrics['mae']:.2f}m | test_MAE={test_metrics['mae']:.2f}m | test_RMSE={test_metrics['rmse']:.2f}m | F1(>15m)={test_metrics['f1_delay_gt15']:.3f}")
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
        run_name=run_name,
        device=device,
    )

    want_gates = args.save_gates and isinstance(model, HierDualFlightNet)
    eval_res = evaluate_model(
        model, test_ds, device,
        snapshots_per_batch=cfg.training.snapshots_per_batch,
        max_flights_per_batch=cfg.training.max_flights_per_batch,
        use_amp=cfg.training.use_amp,
        return_gates=want_gates,
    )
    if want_gates:
        test_metrics, y_pred, y_true, weeks, gates = eval_res
    else:
        test_metrics, y_pred, y_true, weeks = eval_res
        gates = None

    _save_test_preds(save_dir / f"{run_name}_test_preds.npz", test_ds, y_pred, gates=gates)
    out = {
        "run_name": run_name,
        "model": args.model,
        "seed": cfg.training.seed,
        "loss": cfg.training.loss,
        "use_activity_mask": cfg.model.use_activity_mask,
        "num_params": summary["num_params"],
        "best_epoch": summary["best_epoch"],
        "val_metrics": summary["best_val_metrics"],
        "test_metrics": test_metrics,
    }
    with open(save_dir / f"{run_name}_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        f"[{run_name}] TEST (2024): MAE={test_metrics['mae']:.2f} min | "
        f"RMSE={test_metrics['rmse']:.2f} min | P90={test_metrics['p90_abs_err']:.2f} min | "
        f"F1(>15m)={test_metrics['f1_delay_gt15']:.3f}"
    )


if __name__ == "__main__":
    main()
