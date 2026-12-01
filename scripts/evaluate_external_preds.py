#!/usr/bin/env python3
"""Standardized evaluator for external paper baselines (STPN, DST-GAT, SGDAN, Flight-Chain, GBDTs).

Verifies exact flight-level alignment against the audited 2024 test split (`test_2024.npz`),
computes matched MAE / RMSE / P90 / F1(>15m) + paired weekly block-bootstrap 95% CIs vs.
HierDualFlightNet (`full`), and saves JSON/NPZ artifacts compatible with `evaluate_ablations.py`
and `analyze_defense_results.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.training.metrics import compute_regression_metrics, paired_weekly_bootstrap_ci


def _load_pred_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float32).reshape(-1)
    if path.suffix == ".npz":
        d = np.load(path)
        key = "y_pred" if "y_pred" in d.files else d.files[0]
        return np.asarray(d[key], dtype=np.float32).reshape(-1)
    raise ValueError(f"Unsupported prediction file format: {path} (expected .npy or .npz)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", type=str, required=True, help="External model name (e.g. dst_gat, sgdan, lightgbm)")
    parser.add_argument("--test-preds", type=str, required=True, help="Path to 1D .npy or .npz containing 2024 test predictions")
    parser.add_argument("--val-preds", type=str, default=None, help="Optional path to 2023 val predictions (.npy or .npz)")
    parser.add_argument("--data-dir", type=str, default="data/processed_60m", help="Directory containing val_2023.npz & test_2024.npz")
    parser.add_argument("--runs-dir", type=str, default="runs/cross_year_60m", help="Output directory for standardized metrics & preds")
    parser.add_argument("--num-params", type=int, default=0, help="Optional trainable parameter count")
    parser.add_argument(
        "--order",
        type=str,
        default="dataset",
        choices=["dataset", "raw_npz"],
        help=(
            "'dataset' (default): aligned with SnapshotFlightDataset.from_npz(test_2024.npz) order "
            "(sorted by flight_snap_idx, same as evaluate_model); "
            "'raw_npz': aligned with raw unsorted arrays inside test_2024.npz"
        ),
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    test_ds = SnapshotFlightDataset.from_npz(data_dir / "test_2024.npz")
    y_pred_test = _load_pred_array(Path(args.test_preds))

    if len(y_pred_test) != test_ds.num_flights:
        raise ValueError(
            f"Test prediction length mismatch: got {len(y_pred_test):,}, expected {test_ds.num_flights:,} "
            f"for {data_dir / 'test_2024.npz'}"
        )
    if not np.isfinite(y_pred_test).all():
        n_bad = int((~np.isfinite(y_pred_test)).sum())
        raise ValueError(f"Found {n_bad:,} non-finite values in test predictions.")

    if args.order == "raw_npz":
        raw_snap = np.load(data_dir / "test_2024.npz")["flight_snap_idx"]
        order = np.argsort(raw_snap, kind="stable")
        y_pred_test = y_pred_test[order]

    test_metrics = compute_regression_metrics(test_ds.flight_target_raw, y_pred_test)

    val_metrics = {"mae": float("nan"), "rmse": float("nan"), "p90_abs_err": float("nan"), "f1_delay_gt15": float("nan"), "n_flights": 0}
    if args.val_preds:
        val_ds = SnapshotFlightDataset.from_npz(data_dir / "val_2023.npz")
        y_pred_val = _load_pred_array(Path(args.val_preds))
        if len(y_pred_val) != val_ds.num_flights:
            raise ValueError(f"Val prediction length mismatch: got {len(y_pred_val):,}, expected {val_ds.num_flights:,}")
        if args.order == "raw_npz":
            raw_snap_v = np.load(data_dir / "val_2023.npz")["flight_snap_idx"]
            y_pred_val = y_pred_val[np.argsort(raw_snap_v, kind="stable")]
        val_metrics = compute_regression_metrics(val_ds.flight_target_raw, y_pred_val)

    # Save standardized prediction cache for evaluate_ablations.py / analyze_defense_results.py
    np.savez(
        runs_dir / f"{args.name}_test_preds.npz",
        y_pred=y_pred_test.astype(np.float32),
        y_true=test_ds.flight_target_raw.astype(np.float32),
        week_id=test_ds.flight_week_id,
    )

    out = {
        "run_name": args.name,
        "model": args.name,
        "external_baseline": True,
        "num_params": int(args.num_params),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }

    # Optional paired weekly block-bootstrap 95% CI vs HierDualFlightNet (`full`)
    full_preds_path = runs_dir / "full_test_preds.npz"
    if full_preds_path.exists():
        fd = np.load(full_preds_path)
        assert np.array_equal(fd["y_true"], test_ds.flight_target_raw), "Reference y_true mismatch!"
        ci = paired_weekly_bootstrap_ci(
            y_true=test_ds.flight_target_raw,
            pred_a=fd["y_pred"],
            pred_b=y_pred_test,
            week_ids=test_ds.flight_week_id,
            n_boot=500,
            seed=42,
        )
        out["paired_ci_full_minus_external"] = {
            "delta_mae": [round(x, 4) for x in ci["delta_mae"]],
            "delta_rmse": [round(x, 4) for x in ci["delta_rmse"]],
        }
        dm = ci["delta_mae"]
        dr = ci["delta_rmse"]
        print(
            f"[external] Paired 95% CI (full - {args.name}): "
            f"ΔMAE={dm[0]:+.3f} [{dm[1]:+.3f}, {dm[2]:+.3f}] | "
            f"ΔRMSE={dr[0]:+.3f} [{dr[1]:+.3f}, {dr[2]:+.3f}]"
        )

    metrics_path = runs_dir / f"{args.name}_test_metrics.json"
    metrics_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[external] {args.name} | 2024 TEST ({test_ds.num_flights:,} flights): "
        f"MAE={test_metrics['mae']:.3f}m | RMSE={test_metrics['rmse']:.3f}m | "
        f"P90={test_metrics['p90_abs_err']:.2f}m | F1(>15m)={test_metrics['f1_delay_gt15']:.3f}"
    )
    print(f"[external] Saved -> {metrics_path}")


if __name__ == "__main__":
    main()
