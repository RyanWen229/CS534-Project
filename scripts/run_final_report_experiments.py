#!/usr/bin/env python3
"""Run the missing cross-year experiments from a verified local Aeolus download."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--only", nargs="+", choices=("components", "windows", "rf"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    os.environ["PYTHONPATH"] = str(root / "src")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ARROW_NUM_THREADS"):
        os.environ[variable] = "2"
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    work_temp = (runs / "tmp").resolve()
    work_temp.mkdir(exist_ok=True)
    for variable in ("TEMP", "TMP", "TMPDIR"):
        os.environ[variable] = str(work_temp)

    def run(script, *flags):
        command = [sys.executable, "-u", f"scripts/{script}.py", *map(str, flags)]
        print(f"[final-report] {' '.join(command[2:])}", flush=True)
        subprocess.run(command, check=True)

    def prepare(width, bins):
        cache = Path("data") / ("processed_60m" if (width, bins) == (60, 6) else f"processed_{width}m_k{bins}")
        if not (cache / "prepare_report.json").exists():
            run("prepare_aeolus", "--raw-dir", "data/raw", "--output-dir", cache,
                "--bin-minutes", width, "--lookback-bins", bins)
        return cache

    def benchmark(cache, output, suite, *models):
        flags = ["--only", *models] if models else []
        run("run_cross_year_benchmark", "--data-dir", cache, "--save-dir", output,
            "--suite", suite, "--snapshots-per-batch", args.batch,
            "--epochs", args.epochs, "--patience", args.patience, *flags)

    def components():
        benchmark(cache, reference, "components")

    def windows():
        for width, bins in ((60, 1), (60, 3), (60, 12), (60, 24), (30, 12), (15, 24)):
            models = ("airport_only",) if width == 30 else ("full", "airport_only")
            benchmark(prepare(width, bins), runs / f"report_{width}m_k{bins}",
                      "main", *models)

    def rf():
        rf_dir = runs / "external" / "rf"
        run("run_rf_baseline", "--data-dir", cache, "--save-dir", rf_dir,
            "--trees", 100, "--max-depth", 16, "--min-samples-leaf", 20,
            "--max-features", "sqrt", "--max-samples", 1000000, "--jobs", 16)
        run("evaluate_external_preds", "--name", "rf_matched_hist",
            "--test-preds", rf_dir / "rf_test_preds.npy",
            "--val-preds", rf_dir / "rf_val_preds.npy",
            "--order", "raw_npz", "--data-dir", cache, "--runs-dir", reference)

    cache = prepare(60, 6)
    reference = runs / "cross_year_60m"
    stages = {"components": components, "windows": windows, "rf": rf}
    failures = []
    for name in args.only or ("components", "windows"):
        try:
            stages[name]()
        except subprocess.CalledProcessError as exc:
            print(f"[final-report] {name} failed with exit status {exc.returncode}", flush=True)
            failures.append(name)
    if failures:
        raise SystemExit(f"Failed stages: {', '.join(failures)}")


if __name__ == "__main__":
    main()
