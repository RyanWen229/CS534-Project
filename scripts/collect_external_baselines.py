#!/usr/bin/env python3
"""Collect completed local baseline predictions through the standard evaluator."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_60m"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/cross_year_60m"))
    parser.add_argument("--wait", action="store_true", help="Wait up to 48 hours for running jobs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    pending = {
        "rf_matched_hist": (Path("runs/external/rf"), "rf_test_preds.npy", "rf_val_preds.npy", "raw_npz"),
        **{f"{name}_flight_adapter": (Path(f"runs/paper_baselines/{name}_flight_adapter"), "test_preds.npy", "val_preds.npy", "dataset")
           for name in ("stpn", "lstm", "dst_gat")},
        **{f"{name}_adapter": (Path(f"runs/paper_baselines/{name}_adapter"), "test_preds.npy", "val_preds.npy", "raw_npz")
           for name in ("aeolus_chain", "sgdan_flightnumber")},
    }
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 48 * 3600
    print(f"[collect] Pending: {', '.join(pending)}", flush=True)
    while pending:
        for name, (directory, test_file, val_file, order) in list(pending.items()):
            if name == "rf_matched_hist" and (args.runs_dir / f"{name}_test_metrics.json").exists():
                # The already-running RF workflow invokes the evaluator itself.
                del pending[name]
                continue
            # Metric files are written after predictions: avoid reading partial .npy files.
            finished = list(directory.glob("*metrics.json"))
            if not finished or not (directory / test_file).exists() or not (directory / val_file).exists():
                continue
            subprocess.run([sys.executable, str(root / "scripts/evaluate_external_preds.py"),
                            "--name", name, "--test-preds", str(directory / test_file),
                            "--val-preds", str(directory / val_file), "--order", order,
                            "--data-dir", str(args.data_dir), "--runs-dir", str(args.runs_dir)], check=True)
            del pending[name]
        (args.runs_dir / "external_collection_status.json").write_text(
            json.dumps(dict(pending=list(pending), full_reference_available=(args.runs_dir / "full_test_preds.npz").exists()), indent=2) + "\n")
        if not args.wait or not pending:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"Still waiting for {list(pending)}; inspect individual training jobs")
        time.sleep(30)
    print(f"[collect] Remaining: {list(pending)}", flush=True)


if __name__ == "__main__":
    main()
