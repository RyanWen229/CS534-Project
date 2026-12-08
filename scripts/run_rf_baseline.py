#!/usr/bin/env python3
"""Matched-history random forest control (adaptation, not a paper reproduction).

Uses the frozen cross-year caches, one-hot carrier/airport IDs and the same
schedule/history features as the tabular controls. Predictions retain raw NPZ
order; evaluate with evaluate_external_preds.py --order raw_npz.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder


def read_features(path, encoder=None):
    with np.load(path) as data:
        categories = np.column_stack([data[key] for key in (
            "flight_carrier_id", "flight_origin_id", "flight_dest_id")])
        if encoder is None:
            encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
            encoded = encoder.fit_transform(categories)
        else:
            encoded = encoder.transform(categories)
        numeric = np.concatenate([
            data["flight_num_feats"], data["flight_hist_feats"]], axis=1).astype(np.float32)
        features = sparse.hstack([encoded, sparse.csr_matrix(numeric)], format="csr")
        target = data["flight_target"].astype(np.float32)
    return features, target, encoder


def parse_max_features(value: str):
    if value in ("sqrt", "log2"):
        return value
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Unsupported --max-features value: {value}") from exc
    return int(parsed) if parsed > 1.0 and parsed.is_integer() else parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_60m"))
    parser.add_argument("--save-dir", type=Path, default=Path("runs/external/rf"))
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=20)
    parser.add_argument("--min-samples-leaf", type=int, default=20)
    parser.add_argument("--max-features", type=parse_max_features, default=1.0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.save_dir / "model.joblib"
    settings = vars(args).copy()
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()}
    settings.update(training_loss="squared_error", train_target_clip=[-60, 360],
                    prediction_order="raw_npz", paper_reproduction=False)
    if model_path.exists():
        saved = joblib.load(model_path)
        if saved["settings"] != settings:
            raise ValueError("Existing checkpoint configuration differs; choose a new --save-dir")
        model, encoder = saved["model"], saved["encoder"]
    else:
        print("[rf] Loading 2022 training features", flush=True)
        features, target, encoder = read_features(args.data_dir / "train_2022.npz")
        model = RandomForestRegressor(
            n_estimators=args.trees, max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, max_features=args.max_features,
            max_samples=args.max_samples,
            random_state=args.seed, n_jobs=args.jobs, verbose=1)
        print(f"[rf] Training on all {len(target):,} flights", flush=True)
        model.fit(features, np.clip(target, -60, 360))
        joblib.dump(dict(model=model, encoder=encoder, settings=settings), model_path)
        del features, target
        gc.collect()
    (args.save_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    for split, year in (("val", 2023), ("test", 2024)):
        print(f"[rf] Predicting {year} (unclipped targets)", flush=True)
        features, target, _ = read_features(args.data_dir / f"{split}_{year}.npz", encoder)
        predictions = np.empty(len(target), dtype=np.float32)
        for start in range(0, len(target), 100_000):
            predictions[start:start + 100_000] = model.predict(features[start:start + 100_000])
        np.save(args.save_dir / f"rf_{split}_preds.npy", predictions)
        print(f"[rf] {year} MAE={np.mean(np.abs(target-predictions)):.4f}", flush=True)
        del features, target, predictions
        gc.collect()


if __name__ == "__main__":
    main()
