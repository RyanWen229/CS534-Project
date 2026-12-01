#!/usr/bin/env python3
"""Aggregate saved ablation runs into a clean Markdown comparison table + paired bootstrap CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from flight_delay.training.metrics import paired_weekly_bootstrap_ci


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ablation metrics and paired CIs.")
    parser.add_argument("--runs-dir", type=str, default="runs/default")
    parser.add_argument("--reference", type=str, default="full", help="Reference model for paired CIs")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    metric_files = sorted(runs_dir.glob("*_test_metrics.json"))
    if not metric_files:
        raise FileNotFoundError(f"No *_test_metrics.json files found in {runs_dir}")

    rows = []
    for mf in metric_files:
        with open(mf, "r", encoding="utf-8") as f:
            rows.append(json.load(f))

    rows.sort(key=lambda r: r["test_metrics"]["mae"])

    print("\n### 2024 Held-Out Test Results (1-hour before scheduled departure)\n")
    print("| Model | Params | Val MAE (min) | Test MAE (min) | Test RMSE (min) | P90 Abs Err | F1 (>15m) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        tm = r["test_metrics"]
        vm = r["val_metrics"]
        params = f"{r.get('num_params', 0):,}" if r.get("num_params") else "—"
        print(
            f"| `{r['run_name']}` | {params} | {vm['mae']:.2f} | "
            f"**{tm['mae']:.2f}** | {tm['rmse']:.2f} | {tm['p90_abs_err']:.2f} | {tm['f1_delay_gt15']:.3f} |"
        )

    # Paired weekly block-bootstrap CIs vs reference model
    ref_pred_path = runs_dir / f"{args.reference}_test_preds.npz"
    if ref_pred_path.exists():
        ref_d = np.load(ref_pred_path)
        print(f"\n### Paired Weekly Block-Bootstrap 95% CIs (`{args.reference}` minus baseline; negative = better)\n")
        print("| Comparison | Δ MAE (min) [95% CI] | Δ RMSE (min) [95% CI] |")
        print("| :--- | :--- | :--- |")
        for r in rows:
            name = r["run_name"]
            if name == args.reference:
                continue
            p_path = runs_dir / f"{name}_test_preds.npz"
            if not p_path.exists():
                continue
            d = np.load(p_path)
            ci = paired_weekly_bootstrap_ci(
                y_true=ref_d["y_true"],
                pred_a=ref_d["y_pred"],
                pred_b=d["y_pred"],
                week_ids=ref_d["week_id"],
            )
            dm = ci["delta_mae"]
            dr = ci["delta_rmse"]
            print(
                f"| `{args.reference}` vs `{name}` | "
                f"{dm[0]:+.3f} [{dm[1]:+.3f}, {dm[2]:+.3f}] | "
                f"{dr[0]:+.3f} [{dr[1]:+.3f}, {dr[2]:+.3f}] |"
            )


if __name__ == "__main__":
    main()
