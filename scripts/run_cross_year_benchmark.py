#!/usr/bin/env python3
"""Resumable GPU benchmark runner for full 2022 -> 2023 -> 2024 cross-year experiments.

Loads train/val/test snapshot datasets ONCE into RAM, trains requested models/ablations
on GPU with AMP, saves checkpoints + predictions + optional gate activations, and skips
completed runs unless --force is passed.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from flight_delay.config import load_config
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.data.preprocessing import EntityVocab
from flight_delay.models.baselines import (
    AirportSTPNBaseline,
    TabularMLPBaseline,
    train_catboost_baseline,
)
from flight_delay.models.hierarchical_gnn import HierDualFlightNet
from flight_delay.training.metrics import compute_regression_metrics, paired_weekly_bootstrap_ci
from flight_delay.training.trainer import evaluate_model, set_seed, train_neural_model


@dataclass
class RunSpec:
    run_name: str
    model: str
    seed: int = 42
    loss: str = "huber"
    use_activity_mask: bool = True
    save_gates: bool = False
    catboost_loss: str = "MAE"
    snapshots_per_batch: int = 24
    max_flights_per_batch: int = 32768
    epochs: int = 15
    patience: int = 4


def default_main_suite(epochs: int = 15, patience: int = 4) -> List[RunSpec]:
    return [
        RunSpec("constant_median", "constant_median"),
        RunSpec("constant_mean", "constant_mean"),
        RunSpec("full", "full", seed=42, loss="huber", use_activity_mask=True, save_gates=True, epochs=epochs, patience=patience),
        RunSpec("flat_cell", "flat_cell", seed=42, loss="huber", snapshots_per_batch=12, epochs=epochs, patience=patience),
        RunSpec("rewired_graph", "rewired_graph", seed=42, loss="huber", use_activity_mask=True, epochs=epochs, patience=patience),
        RunSpec("airport_only", "airport_only", seed=42, loss="huber", use_activity_mask=True, save_gates=True, epochs=epochs, patience=patience),
        RunSpec("airline_only", "airline_only", seed=42, loss="huber", use_activity_mask=True, save_gates=True, epochs=epochs, patience=patience),
        RunSpec("no_graph", "no_graph", seed=42, loss="huber", epochs=epochs, patience=patience),
        RunSpec("stpn_airport", "stpn_airport", seed=42, loss="huber", epochs=epochs, patience=patience),
        RunSpec("mlp", "mlp", seed=42, loss="huber", epochs=epochs, patience=patience),
        RunSpec("catboost_mae", "catboost", seed=42, catboost_loss="MAE"),
        RunSpec("catboost_rmse", "catboost", seed=42, catboost_loss="RMSE"),
    ]


def design_ablation_suite(epochs: int = 15, patience: int = 4) -> List[RunSpec]:
    return [
        RunSpec("full_no_mask", "full", seed=42, loss="huber", use_activity_mask=False, epochs=epochs, patience=patience),
        RunSpec("full_l1", "full", seed=42, loss="l1", use_activity_mask=True, save_gates=True, epochs=epochs, patience=patience),
        RunSpec("full_mse", "full", seed=42, loss="mse", use_activity_mask=True, epochs=epochs, patience=patience),
    ]


def multiseed_suite(epochs: int = 15, patience: int = 4) -> List[RunSpec]:
    specs = []
    for seed in (1024, 2025):
        specs.extend([
            RunSpec(f"full_seed{seed}", "full", seed=seed, loss="huber", use_activity_mask=True, epochs=epochs, patience=patience),
            RunSpec(f"flat_cell_seed{seed}", "flat_cell", seed=seed, loss="huber", snapshots_per_batch=12, epochs=epochs, patience=patience),
            RunSpec(f"rewired_graph_seed{seed}", "rewired_graph", seed=seed, loss="huber", use_activity_mask=True, epochs=epochs, patience=patience),
            RunSpec(f"no_graph_seed{seed}", "no_graph", seed=seed, loss="huber", epochs=epochs, patience=patience),
            RunSpec(f"airport_only_seed{seed}", "airport_only", seed=seed, loss="huber", use_activity_mask=True, epochs=epochs, patience=patience),
            RunSpec(f"airline_only_seed{seed}", "airline_only", seed=seed, loss="huber", use_activity_mask=True, epochs=epochs, patience=patience),
        ])
    return specs


def save_test_meta(save_dir: Path, test_ds: SnapshotFlightDataset) -> None:
    meta_path = save_dir / "test_2024_meta.npz"
    if meta_path.exists():
        return
    np.savez(
        meta_path,
        y_true=test_ds.flight_target_raw.astype(np.float32),
        week_id=test_ds.flight_week_id,
        date_ymd=test_ds.flight_date_ymd,
        month=test_ds.flight_month,
        utc_min=test_ds.flight_utc_min,
        carrier_id=test_ds.flight_carrier_id,
        origin_id=test_ds.flight_origin_id,
        dest_id=test_ds.flight_dest_id,
        orig_cell_id=test_ds.flight_orig_cell_id,
        dest_cell_id=test_ds.flight_dest_cell_id,
    )


def save_preds_fast(save_dir: Path, run_name: str, test_ds: SnapshotFlightDataset, y_pred: np.ndarray, gates=None) -> None:
    payload = {
        "y_pred": y_pred.astype(np.float32),
        "y_true": test_ds.flight_target_raw.astype(np.float32),
        "week_id": test_ds.flight_week_id,
    }
    if gates is not None:
        for k, v in gates.items():
            payload[k] = v.astype(np.float32)
    np.savez(save_dir / f"{run_name}_test_preds.npz", **payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default="data/processed_60m")
    parser.add_argument("--save-dir", type=str, default="runs/cross_year_60m")
    parser.add_argument("--snapshots-per-batch", type=int, help="Override GPU batch size")
    parser.add_argument(
        "--suite",
        type=str,
        default="main",
        choices=["main", "design", "multiseed", "main+design", "compact", "components"],
    )
    parser.add_argument("--only", nargs="+", default=None, help="Run only specific run_names from selected suite")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    prep_path = data_dir / "prepare_report.json"
    if prep_path.exists():
        pr = json.loads(prep_path.read_text(encoding="utf-8"))
        if "lookback_bins" in pr:
            cfg.data.lookback_bins = int(pr["lookback_bins"])
    if args.snapshots_per_batch is not None and args.snapshots_per_batch < 1:
        parser.error("--snapshots-per-batch must be positive")

    if args.suite == "main":
        specs = default_main_suite(args.epochs, args.patience)
    elif args.suite == "design":
        specs = design_ablation_suite(args.epochs, args.patience)
    elif args.suite == "multiseed":
        specs = multiseed_suite(args.epochs, args.patience)
    elif args.suite == "main+design":
        specs = default_main_suite(args.epochs, args.patience) + design_ablation_suite(args.epochs, args.patience)
    elif args.suite == "components":
        specs = [
            RunSpec(mode, mode, epochs=args.epochs, patience=args.patience)
            for mode in HierDualFlightNet.COMPONENT_MODES
        ]
    else:
        # Compact suite for 30m / weather ablations
        specs = [
            RunSpec("full", "full", seed=42, loss="huber", use_activity_mask=True, save_gates=True, epochs=args.epochs, patience=args.patience),
            RunSpec("flat_cell", "flat_cell", seed=42, loss="huber", snapshots_per_batch=10, epochs=args.epochs, patience=args.patience),
            RunSpec("no_graph", "no_graph", seed=42, loss="huber", epochs=args.epochs, patience=args.patience),
            RunSpec("mlp", "mlp", seed=42, loss="huber", epochs=args.epochs, patience=args.patience),
            RunSpec("catboost_mae", "catboost", seed=42, catboost_loss="MAE"),
        ]

    if args.only:
        wanted = set(args.only)
        unknown = wanted.difference(spec.run_name for spec in specs)
        if unknown:
            parser.error(f"Run names outside the selected suite: {', '.join(sorted(unknown))}")
        specs = [s for s in specs if s.run_name in wanted]

    if args.snapshots_per_batch is not None:
        for spec in specs:
            spec.snapshots_per_batch = args.snapshots_per_batch
            if spec.model == "flat_cell":
                spec.snapshots_per_batch = min(spec.snapshots_per_batch, 4)

    pending = [s for s in specs if args.force or not (save_dir / f"{s.run_name}_test_metrics.json").exists()]
    if not pending:
        print(f"[benchmark] All {len(specs)} runs already complete in {save_dir}. Use --force to rerun.", flush=True)
        return

    t_load = time.perf_counter()
    print(f"[benchmark] Loading datasets from {data_dir} (lookback={cfg.data.lookback_bins}) ...", flush=True)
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
    save_test_meta(save_dir, test_ds)
    vocab = EntityVocab.load(data_dir / "vocab.json")
    dates = test_ds.flight_date_ymd
    case_masks = {
        "crowdstrike_delta": (
            (dates >= 20240719) & (dates <= 20240723)
            & (test_ds.flight_carrier_id == vocab.carrier_to_id.get("DL", -2))
        ),
        "dfw_storm": (
            (dates == 20241224)
            & (test_ds.flight_origin_id == vocab.airport_to_id.get("DFW", -2))
        ),
    }
    print(
        f"[benchmark] Loaded in {time.perf_counter()-t_load:.1f}s | "
        f"train={train_ds.num_flights:,} | val={val_ds.num_flights:,} | test={test_ds.num_flights:,}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[benchmark] Running {len(pending)}/{len(specs)} specs on device={device}", flush=True)

    for spec in pending:
        t0 = time.perf_counter()
        print(f"\n==================== [{spec.run_name}] model={spec.model} seed={spec.seed} ====================", flush=True)

        if spec.model in ("constant_median", "constant_mean"):
            cval = float(
                np.median(train_ds.flight_target_raw)
                if spec.model == "constant_median"
                else np.mean(train_ds.flight_target_raw)
            )
            va_p = np.full(val_ds.num_flights, cval, dtype=np.float32)
            te_p = np.full(test_ds.num_flights, cval, dtype=np.float32)
            vm = compute_regression_metrics(val_ds.flight_target_raw, va_p)
            tm = compute_regression_metrics(test_ds.flight_target_raw, te_p)
            save_preds_fast(save_dir, spec.run_name, test_ds, te_p)
            out = {
                "run_name": spec.run_name,
                "model": spec.model,
                "constant_value": cval,
                "val_metrics": vm,
                "test_metrics": tm,
                "seconds": round(time.perf_counter() - t0, 2),
            }
            (save_dir / f"{spec.run_name}_test_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"[{spec.run_name}] val_MAE={vm['mae']:.3f} | test_MAE={tm['mae']:.3f} | test_RMSE={tm['rmse']:.3f}", flush=True)
            continue

        if spec.model == "catboost":
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            va_p, te_p = train_catboost_baseline(
                train_ds, val_ds, test_ds,
                iterations=1000,
                depth=8,
                learning_rate=0.08,
                use_gpu=(device.type == "cuda"),
                seed=spec.seed,
                loss_function=spec.catboost_loss,
            )
            vm = compute_regression_metrics(val_ds.flight_target_raw, va_p)
            tm = compute_regression_metrics(test_ds.flight_target_raw, te_p)
            save_preds_fast(save_dir, spec.run_name, test_ds, te_p)
            out = {
                "run_name": spec.run_name,
                "model": "catboost",
                "seed": spec.seed,
                "loss": spec.catboost_loss,
                "val_metrics": vm,
                "test_metrics": tm,
                "seconds": round(time.perf_counter() - t0, 2),
            }
            (save_dir / f"{spec.run_name}_test_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(
                f"[{spec.run_name}] val_MAE={vm['mae']:.3f} | test_MAE={tm['mae']:.3f} | "
                f"test_RMSE={tm['rmse']:.3f} | F1(>15m)={tm['f1_delay_gt15']:.3f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            gc.collect()
            continue

        # Neural models
        run_cfg = load_config(args.config)
        run_cfg.data.lookback_bins = cfg.data.lookback_bins
        run_cfg.model.use_activity_mask = spec.use_activity_mask
        run_cfg.training.seed = spec.seed
        run_cfg.training.loss = spec.loss
        run_cfg.training.epochs = spec.epochs
        run_cfg.training.patience = spec.patience
        run_cfg.training.snapshots_per_batch = spec.snapshots_per_batch
        run_cfg.training.max_flights_per_batch = spec.max_flights_per_batch

        set_seed(spec.seed)
        if spec.model in HierDualFlightNet.VALID_MODES:
            run_cfg.model.mode = spec.model
            model = HierDualFlightNet(graphs, train_ds.num_cell_features, train_ds.num_flight_features, run_cfg.model)
        elif spec.model == "stpn_airport":
            model = AirportSTPNBaseline(graphs, train_ds.num_cell_features, train_ds.num_flight_features, run_cfg.model)
        elif spec.model == "mlp":
            model = TabularMLPBaseline(
                graphs.num_carriers, graphs.num_airports,
                train_ds.num_flight_features, train_ds.num_hist_features, run_cfg.model,
            )
        else:
            raise ValueError(f"Unknown model: {spec.model}")

        summary = train_neural_model(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            cfg=run_cfg.training,
            save_dir=save_dir,
            run_name=spec.run_name,
            device=device,
        )

        want_gates = spec.save_gates and isinstance(model, HierDualFlightNet)
        inference_start = time.perf_counter()
        eval_res = evaluate_model(
            model, test_ds, device,
            snapshots_per_batch=spec.snapshots_per_batch,
            max_flights_per_batch=spec.max_flights_per_batch,
            use_amp=run_cfg.training.use_amp,
            return_gates=want_gates,
        )
        evaluation_seconds = time.perf_counter() - inference_start
        if want_gates:
            tm, te_p, _, _, gates = eval_res
        else:
            tm, te_p, _, _ = eval_res
            gates = None

        save_preds_fast(save_dir, spec.run_name, test_ds, te_p, gates=gates)
        case_metrics = {
            name: compute_regression_metrics(test_ds.flight_target_raw[mask], te_p[mask])
            for name, mask in case_masks.items() if mask.any()
        }
        out = {
            "run_name": spec.run_name,
            "model": spec.model,
            "seed": spec.seed,
            "loss": spec.loss,
            "use_activity_mask": spec.use_activity_mask,
            "num_params": summary["num_params"],
            "best_epoch": summary["best_epoch"],
            "val_metrics": summary["best_val_metrics"],
            "test_metrics": tm,
            "disruption_case_metrics": case_metrics,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "snapshots_per_batch": spec.snapshots_per_batch,
            "lookback_bins": cfg.data.lookback_bins,
            "evaluation_seconds": evaluation_seconds,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        (save_dir / f"{spec.run_name}_test_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(
            f"[{spec.run_name}] TEST 2024: MAE={tm['mae']:.3f}m | RMSE={tm['rmse']:.3f}m | "
            f"P90={tm['p90_abs_err']:.2f}m | F1(>15m)={tm['f1_delay_gt15']:.3f} | "
            f"params={summary['num_params']:,} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n[benchmark] All requested runs completed!", flush=True)


if __name__ == "__main__":
    main()
