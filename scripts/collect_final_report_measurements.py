#!/usr/bin/env python3
"""Expose completed full-data run metrics to the final report."""

from pathlib import Path
import csv
import json
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REFERENCE = RUNS / "cross_year_60m"
EXPECTED_VALIDATION = 6_645_020
EXPECTED_TEST = 6_284_670


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def collect():
    values = {}
    rows = []

    def number(key, value, decimals=3):
        if value is not None:
            values[key] = f"{value:.{decimals}f}"

    def capture(directory, model, prefix, metrics_suffix="test_metrics"):
        run = read(directory / f"{model}_{metrics_suffix}.json")
        val = run.get("val_metrics", {})
        test = run.get("test_metrics", {})
        if val.get("n_flights") != EXPECTED_VALIDATION or test.get("n_flights") != EXPECTED_TEST:
            return
        for metric in ("mae", "rmse", "p90_abs_err", "f1_delay_gt15"):
            number(f"{prefix}_test_{metric}", test.get(metric))
        number(f"{prefix}_val_mae", val.get("mae"))

        for case, count in (("crowdstrike_delta", 9413), ("dfw_storm", 463)):
            result = run.get("disruption_case_metrics", {}).get(case, {})
            if result.get("n_flights") == count:
                number(f"{prefix}_{case}", result.get("mae"), decimals=2)

        epochs = read(directory / f"{model}_summary.json").get("history", [])
        training_times = [epoch["training_seconds"] for epoch in epochs if "training_seconds" in epoch]
        if training_times:
            number(f"{prefix}_train", median(training_times), decimals=1)
        memory = [epoch["peak_training_gpu_bytes"] for epoch in epochs if epoch.get("peak_training_gpu_bytes")]
        if memory:
            number(f"{prefix}_gpu", max(memory) / 1024**2, decimals=0)
        if "evaluation_seconds" in run:
            number(f"{prefix}_infer", run["evaluation_seconds"] * 10_000_000 / EXPECTED_TEST, decimals=1)

        if prefix.startswith("w") or model in ("full_no_gate", "full_mean_pool", "full_no_loo", "full_no_flow_gnn"):
            width = int(directory.name.split("m_")[0].split("_")[-1]) if prefix.startswith("w") else 60
            lookback = run["lookback_bins"]
            cases = run.get("disruption_case_metrics", {})
            rows.append({
                "model": model, "bin_minutes": width, "lookback_bins": lookback,
                "lookback_minutes": width * lookback, "seed": run["seed"],
                "snapshots_per_batch": run["snapshots_per_batch"],
                "device": run["device"], "best_epoch": run["best_epoch"], "epochs": len(epochs),
                "val_flights": val["n_flights"], "val_mae_minutes": val["mae"],
                "val_rmse_minutes": val["rmse"], "test_flights": test["n_flights"],
                "test_mae_minutes": test["mae"], "test_rmse_minutes": test["rmse"],
                "test_p90_minutes": test["p90_abs_err"], "test_f1_delay_gt15": test["f1_delay_gt15"],
                "crowdstrike_flights": cases.get("crowdstrike_delta", {}).get("n_flights"),
                "crowdstrike_mae_minutes": cases.get("crowdstrike_delta", {}).get("mae"),
                "dfw_flights": cases.get("dfw_storm", {}).get("n_flights"),
                "dfw_mae_minutes": cases.get("dfw_storm", {}).get("mae"),
                "train_wall_seconds_per_epoch_median": median(training_times),
                "test_evaluation_wall_seconds": run["evaluation_seconds"],
                "peak_training_gpu_mib": max(memory) / 1024**2,
                "active_parameters": run["num_params"],
            })

        paired = run.get("paired_ci_full_minus_external", {}).get("delta_mae")
        if paired and len(paired) == 3:
            values[f"{prefix}_ci"] = "$" + ", ".join(
                (f"{paired[0]:+.3f} [{paired[1]:+.3f}", f"{paired[2]:+.3f}]")
            ) + "$"

    for model in ("full", "airport_only", "full_no_gate", "full_mean_pool", "full_no_loo",
                  "full_no_flow_gnn", "flat_cell", "mlp", "stpn_airport", "catboost_mae",
                  "rf_matched_hist", "stpn_flight_adapter", "dst_gat_flight_adapter",
                  "lstm_flight_adapter", "aeolus_chain_adapter", "sgdan_flightnumber_adapter"):
        capture(REFERENCE, model, model)

    for model in ("dst_gat_flight_adapter", "sgdan_flightnumber_adapter"):
        suffix = "metrics" if model == "sgdan_flightnumber_adapter" else "test_metrics"
        capture(RUNS / "paper_baselines" / model, model, f"timing_{model}", suffix)

    for width, bins in ((60, 1), (60, 3), (60, 12), (60, 24), (30, 12), (15, 24)):
        for model in ("full", "airport_only"):
            capture(RUNS / f"report_{width}m_k{bins}", model, f"w{width}k{bins}_{model}")
    return values, rows


def main():
    values, rows = collect()
    if len(rows) != 15:
        raise RuntimeError(f"Expected 15 complete supplemental runs, found {len(rows)}")
    destination = ROOT / "reports" / "final_report_measurements.tex"
    source = "% Generated by scripts/collect_final_report_measurements.py.\n"
    source += "".join(
        rf"\expandafter\def\csname report@{key}\endcsname{{{value}}}" + "\n"
        for key, value in sorted(values.items())
    )
    if not destination.exists() or destination.read_text(encoding="utf-8") != source:
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(source, encoding="utf-8")
        temporary.replace(destination)
    with (ROOT / "reports" / "final_report_experiments.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
