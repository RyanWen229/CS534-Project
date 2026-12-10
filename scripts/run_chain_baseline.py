#!/usr/bin/env python3
"""Train and score the Aeolus schedule-only flight-number-chain adaptation."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from flight_delay.config import load_config
from flight_delay.data.preprocessing import EntityVocab
from flight_delay.models.chain_baseline import AeolusChainLSTM, ChainDataset, SGDANFlightNumber
from flight_delay.training.trainer import evaluate_model, resolve_device, set_seed, train_neural_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_60m"))
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--model", choices=["aeolus_chain", "sgdan_flightnumber"], default="aeolus_chain")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()
    name = f"{args.model}_adapter"
    args.save_dir = args.save_dir or Path("runs/paper_baselines") / name
    torch.set_num_threads(args.threads)
    cfg = load_config("configs/default.yaml")
    cfg.training.epochs = args.epochs
    cfg.training.max_flights_per_batch = 1024 if args.model == "sgdan_flightnumber" else 8192
    cfg.training.patience = args.patience
    args.save_dir.mkdir(parents=True, exist_ok=True)
    provenance = dict(source="https://github.com/Flnny/Delay-data/blob/main/exp/Chain_exp/LSTM.ipynb",
                      grouping="carrier/flight_number/date, not verified aircraft chains",
                      inputs="schedule features and frozen entity embeddings; no weather or realized outcomes",
                      task="arrival-delay regression, not original classification", paper_reproduction=False,
                      training=asdict(cfg.training), data_dir=str(args.data_dir.resolve()))
    if args.model == "sgdan_flightnumber":
        provenance.update(source="https://www.mdpi.com/1424-8220/20/22/6433",
                          implementation="independent paper-inspired adaptation; not author code",
                          neighbors="up to 8 earlier-scheduled flights plus self; same airport and scheduled-departure UTC hour; schedule features only")
    config_path = args.save_dir / "provenance.json"
    if config_path.exists() and json.loads(config_path.read_text()) != provenance:
        raise ValueError("Existing run configuration differs; use a new --save-dir")
    config_path.write_text(json.dumps(provenance, indent=2) + "\n")
    vocab = EntityVocab.load(args.data_dir / "vocab.json")
    set_seed(cfg.training.seed)
    constructor = SGDANFlightNumber if args.model == "sgdan_flightnumber" else AeolusChainLSTM
    model = constructor(vocab.num_carriers, vocab.num_airports)
    device = resolve_device(args.device)
    def dataset(split, year, training=False):
        neighbor = args.data_dir / f"sgdan_neighbors_{year}.npz" if args.model == "sgdan_flightnumber" else None
        return ChainDataset(args.data_dir / f"{split}_{year}.npz", args.data_dir / f"chain_{year}.npz", training=training, neighbor_path=neighbor)
    train, val = dataset("train", 2022, True), dataset("val", 2023)
    print(f"[chain] Training on {train.num_flights:,} flights; device={device}", flush=True)
    if (args.save_dir / f"{name}_summary.json").exists():
        state = torch.load(args.save_dir / f"{name}_best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        model.to(device)
    else:
        train_neural_model(model, train, val, cfg.training, args.save_dir, name, device=device)
    val_metrics, pred, _, _ = evaluate_model(model, val, device, max_flights_per_batch=cfg.training.max_flights_per_batch)
    np.save(args.save_dir / "val_preds.npy", pred)
    del train, val, pred
    gc.collect()
    test = dataset("test", 2024)
    metrics, pred, true, weeks = evaluate_model(model, test, device, max_flights_per_batch=cfg.training.max_flights_per_batch)
    np.save(args.save_dir / "test_preds.npy", pred)
    np.savez(args.save_dir / f"{name}_test_preds_raw_order.npz", y_pred=pred, y_true=true, week_id=weeks)
    result = dict(run_name=name, paper_reproduction=False, prediction_order="raw_npz", val_metrics=val_metrics, test_metrics=metrics)
    (args.save_dir / f"{name}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
