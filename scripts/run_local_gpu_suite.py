#!/usr/bin/env python3
"""Run unfinished neural baselines sequentially on Apple Metal, with a durable log.

RF is deliberately excluded: sklearn RandomForestRegressor cannot use MPS.
The completed Aeolus chain run is reused by the collection step.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple Metal GPU unavailable; run with macOS GPU access")
    directory = root / "runs"
    directory.mkdir(exist_ok=True)
    status_path = directory / "local_gpu_status.json"
    status = dict(device="mps", state="running", completed=[], rf="paused_cpu_process",
                  log=str(directory / "local_gpu_suite.log"))

    def update(**values):
        status.update(values, updated_utc=datetime.now(timezone.utc).isoformat())
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(status_path)

    steps = [(name, [sys.executable, "-u", "scripts/run_paper_baselines.py", "--device", "mps",
                     "--models", name, "--threads", "2", "--epochs", "15", "--patience", "4"])
             for name in ("stpn", "lstm", "dst_gat")]
    steps.append(("sgdan_flightnumber", [sys.executable, "-u", "scripts/run_chain_baseline.py",
                                        "--device", "mps", "--model", "sgdan_flightnumber", "--threads", "2"]))
    with (directory / "local_gpu_suite.log").open("a", buffering=1) as log:
        for name, command in steps:
            update(current=name)
            log.write(f"\n=== {datetime.now(timezone.utc).isoformat()} {name} device=mps ===\n")
            print(f"[gpu-suite] Running {name}; log={status['log']}", flush=True)
            result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                update(state="failed", failed=name, exit_code=result.returncode)
                raise SystemExit(f"{name} failed; inspect {status['log']}")
            status["completed"].append(name)
        update(current="collecting")
        result = subprocess.run([sys.executable, "-u", "scripts/collect_external_baselines.py"], cwd=root,
                                stdout=log, stderr=subprocess.STDOUT)
        update(state="neural_complete" if result.returncode == 0 else "collection_failed", current=None)
        print(f"[gpu-suite] Neural training finished; RF remains paused. Status: {status_path}", flush=True)


if __name__ == "__main__":
    main()
