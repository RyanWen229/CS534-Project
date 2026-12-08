#!/usr/bin/env python3
"""Standardized single-machine/GPU runtime & memory benchmark for Table 6 (Sec. 4.4 & 5.5).

Measures standardized wall-clock training time (sec/epoch), inference latency
(ms per 10,000 flights across all 6,284,670 held-out 2024 test flights), and peak
PyTorch GPU memory (MiB) on a single machine/GPU across all 8 models in Table 6:
  1. catboost_mae
  2. mlp
  3. stpn_airport
  4. dst_gat_flight_adapter
  5. sgdan_flightnumber_adapter
  6. flat_cell
  7. airport_only
  8. full (HierDualFlightNet)
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
from statistics import median
import sys
import time
from typing import Dict, Iterator, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn

from flight_delay.config import load_config
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.data.preprocessing import EntityVocab
from flight_delay.models.baselines import AirportSTPNBaseline, TabularMLPBaseline
from flight_delay.models.chain_baseline import ChainDataset, SGDANFlightNumber
from flight_delay.models.hierarchical_gnn import HierDualFlightNet
from flight_delay.models.paper_baselines import PaperAirportLSTM
from flight_delay.training.trainer import set_seed


def iter_tabular_batches(
    ds: SnapshotFlightDataset,
    batch_size: int = 20480,
    shuffle: bool = True,
    seed: int = 42,
) -> Iterator[Dict[str, torch.Tensor]]:
    """Yield pure tabular flight batches (no graph snapshot tensor construction)."""
    n = ds.num_flights
    order = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    for start in range(0, n, batch_size):
        rows = order[start : start + batch_size]
        yield {
            "flight_carrier": torch.from_numpy(ds.flight_carrier_id[rows].astype(np.int64)),
            "flight_origin": torch.from_numpy(ds.flight_origin_id[rows].astype(np.int64)),
            "flight_dest": torch.from_numpy(ds.flight_dest_id[rows].astype(np.int64)),
            "flight_num": torch.from_numpy(ds.flight_num_feats[rows]),
            "flight_hist": torch.from_numpy(ds.flight_hist_feats[rows]),
            "target": torch.from_numpy(ds.flight_target[rows]),
        }


def benchmark_neural_model(
    name: str,
    model: nn.Module,
    train_iter_fn,
    test_iter_fn,
    n_test_flights: int,
    device: torch.device,
    train_epochs: int = 3,
    infer_repeats: int = 3,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    huber_delta: float = 15.0,
    grad_clip: float = 2.0,
    use_amp: bool = True,
) -> Dict[str, object]:
    """Benchmark median training s/epoch, peak GPU MiB, and median inference ms/10k flights."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

    model = model.to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.HuberLoss(delta=huber_delta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # Warmup (12 training steps)
    model.train()
    for step, batch in enumerate(train_iter_fn(seed=999)):
        if step >= 12:
            break
        b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "target_raw" and k != "week_id"}
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            pred = model(b_dev)
            loss = criterion(pred, b_dev["target"])
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        del b_dev, pred, loss

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    train_epoch_times: List[float] = []
    peak_train_bytes = 0
    for ep in range(1, train_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        model.train()
        for batch in train_iter_fn(seed=42 + ep):
            b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "target_raw" and k != "week_id"}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pred = model(b_dev)
                loss = criterion(pred, b_dev["target"])
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_train_bytes = max(peak_train_bytes, int(torch.cuda.max_memory_allocated(device)))
        dt = time.perf_counter() - t0
        train_epoch_times.append(dt)
        print(f"  [{name}] train epoch {ep}/{train_epochs}: {dt:.2f}s", flush=True)

    # Inference warmup (12 batches)
    model.eval()
    with torch.no_grad():
        for step, batch in enumerate(test_iter_fn()):
            if step >= 12:
                break
            b_dev = {
                k: v.to(device, non_blocking=True)
                for k, v in batch.items()
                if k not in ("target", "target_raw", "week_id")
            }
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                _ = model(b_dev).float().cpu().numpy()
            del b_dev

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    infer_pass_times: List[float] = []
    peak_infer_bytes = 0
    with torch.no_grad():
        for rep in range(1, infer_repeats + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out_chunks: List[np.ndarray] = []
            for batch in test_iter_fn():
                b_dev = {
                    k: v.to(device, non_blocking=True)
                    for k, v in batch.items()
                    if k not in ("target", "target_raw", "week_id")
                }
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    p = model(b_dev)
                out_chunks.append(p.float().cpu().numpy())
            y_pred = np.concatenate(out_chunks)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_infer_bytes = max(peak_infer_bytes, int(torch.cuda.max_memory_allocated(device)))
            dt = time.perf_counter() - t0
            assert len(y_pred) == n_test_flights, f"Expected {n_test_flights}, got {len(y_pred)}"
            infer_pass_times.append(dt)
            print(
                f"  [{name}] infer pass {rep}/{infer_repeats}: {dt:.2f}s "
                f"({dt * 10_000_000 / n_test_flights:.1f} ms/10k)",
                flush=True,
            )
            del out_chunks, y_pred

    med_train = float(median(train_epoch_times))
    med_infer = float(median(infer_pass_times))
    ms_per_10k = med_infer * 10_000_000.0 / n_test_flights
    peak_train_mib = peak_train_bytes / (1024.0 ** 2) if device.type == "cuda" else None
    peak_infer_mib = peak_infer_bytes / (1024.0 ** 2) if device.type == "cuda" else None

    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": name,
        "num_params": int(num_params),
        "train_epoch_seconds_all": [round(x, 3) for x in train_epoch_times],
        "train_sec_per_epoch_median": round(med_train, 2),
        "infer_test_seconds_all": [round(x, 3) for x in infer_pass_times],
        "infer_test_seconds_median": round(med_infer, 3),
        "infer_ms_per_10k_flights": round(ms_per_10k, 1),
        "peak_train_gpu_mib": round(peak_train_mib, 1) if peak_train_mib is not None else None,
        "peak_infer_gpu_mib": round(peak_infer_mib, 1) if peak_infer_mib is not None else None,
    }


def benchmark_catboost(
    train_ds: SnapshotFlightDataset,
    val_ds: SnapshotFlightDataset,
    test_ds: SnapshotFlightDataset,
    use_gpu: bool = True,
    infer_repeats: int = 3,
) -> Dict[str, object]:
    """Benchmark CatBoost (MAE, 1000 depth-8 trees) fit time and test predict ms/10k flights."""
    from catboost import CatBoostRegressor, Pool
    import pandas as pd

    def _make_pool(ds: SnapshotFlightDataset, label=None) -> Pool:
        num = np.concatenate([ds.flight_num_feats, ds.flight_hist_feats], axis=1)
        cols = {
            "carrier": ds.flight_carrier_id.astype(np.int32),
            "origin": ds.flight_origin_id.astype(np.int32),
            "dest": ds.flight_dest_id.astype(np.int32),
        }
        for j in range(num.shape[1]):
            cols[f"f{j}"] = num[:, j]
        df = pd.DataFrame(cols)
        del num, cols
        pool = Pool(df, label=label, cat_features=[0, 1, 2])
        del df
        gc.collect()
        return pool

    print("  [catboost_mae] Building train/val pools ...", flush=True)
    tr_pool = _make_pool(train_ds, label=train_ds.flight_target)
    va_pool = _make_pool(val_ds, label=val_ds.flight_target_raw)

    kwargs = dict(
        iterations=1000,
        depth=8,
        learning_rate=0.08,
        loss_function="MAE",
        eval_metric="MAE",
        random_seed=42,
        task_type="GPU" if use_gpu else "CPU",
        allow_writing_files=False,
        verbose=250,
    )
    if use_gpu:
        kwargs["gpu_ram_part"] = 0.7
        kwargs["border_count"] = 128

    cb = CatBoostRegressor(**kwargs)
    t0 = time.perf_counter()
    cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=100, verbose=250)
    fit_seconds = time.perf_counter() - t0
    tree_count = int(cb.tree_count_)
    print(f"  [catboost_mae] Fit {tree_count} trees in {fit_seconds:.2f}s", flush=True)

    del tr_pool, va_pool
    gc.collect()

    print("  [catboost_mae] Building test pool ...", flush=True)
    te_pool = _make_pool(test_ds)
    # Warmup
    _ = cb.predict(te_pool)

    infer_times: List[float] = []
    for rep in range(1, infer_repeats + 1):
        t_inf = time.perf_counter()
        preds = cb.predict(te_pool)
        dt = time.perf_counter() - t_inf
        assert len(preds) == test_ds.num_flights
        infer_times.append(dt)
        print(
            f"  [catboost_mae] infer pass {rep}/{infer_repeats}: {dt:.3f}s "
            f"({dt * 10_000_000 / test_ds.num_flights:.1f} ms/10k)",
            flush=True,
        )
        del preds

    del te_pool, cb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    med_infer = float(median(infer_times))
    return {
        "model": "catboost_mae",
        "num_params": None,
        "tree_count": tree_count,
        "train_total_fit_seconds": round(fit_seconds, 1),
        "train_sec_per_100_trees": round(fit_seconds * 100.0 / max(tree_count, 1), 2),
        "infer_test_seconds_all": [round(x, 3) for x in infer_times],
        "infer_test_seconds_median": round(med_infer, 3),
        "infer_ms_per_10k_flights": round(med_infer * 10_000_000.0 / test_ds.num_flights, 1),
        "peak_train_gpu_mib": None,
        "peak_infer_gpu_mib": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_60m"))
    parser.add_argument("--output", type=Path, default=Path("reports/runtime_benchmark_table6.json"))
    parser.add_argument("--snapshots-per-batch", type=int, default=24)
    parser.add_argument("--max-flights-per-batch", type=int, default=32768)
    parser.add_argument("--train-epochs", type=int, default=3)
    parser.add_argument("--infer-repeats", type=int, default=3)
    args = parser.parse_args()

    torch.set_num_threads(4)
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"[runtime-bench] Hardware: {gpu_name} | PyTorch {torch.__version__}", flush=True)

    graphs = DualGraphBundle.load(args.data_dir / "dual_graphs.npz")
    vocab = EntityVocab.load(args.data_dir / "vocab.json")
    train_ds = SnapshotFlightDataset.from_npz(
        args.data_dir / "train_2022.npz",
        lookback_bins=cfg.data.lookback_bins,
        target_clip=cfg.data.train_target_clip,
    )
    val_ds = SnapshotFlightDataset.from_npz(
        args.data_dir / "val_2023.npz",
        lookback_bins=cfg.data.lookback_bins,
        target_clip=None,
    )
    test_ds = SnapshotFlightDataset.from_npz(
        args.data_dir / "test_2024.npz",
        lookback_bins=cfg.data.lookback_bins,
        target_clip=None,
    )

    results: Dict[str, Dict[str, object]] = {}

    # 1. CatBoost (MAE)
    print("\n[runtime-bench] 1/8 catboost_mae", flush=True)
    results["catboost_mae"] = benchmark_catboost(
        train_ds, val_ds, test_ds,
        use_gpu=(device.type == "cuda"),
        infer_repeats=args.infer_repeats,
    )
    del val_ds
    gc.collect()

    # 2. Tabular MLP + Hist
    print("\n[runtime-bench] 2/8 mlp", flush=True)
    set_seed(42)
    mlp_model = TabularMLPBaseline(
        graphs.num_carriers, graphs.num_airports,
        train_ds.num_flight_features, train_ds.num_hist_features, cfg.model,
    )
    results["mlp"] = benchmark_neural_model(
        "mlp",
        mlp_model,
        train_iter_fn=lambda seed: iter_tabular_batches(train_ds, batch_size=20480, shuffle=True, seed=seed),
        test_iter_fn=lambda: iter_tabular_batches(test_ds, batch_size=32768, shuffle=False),
        n_test_flights=test_ds.num_flights,
        device=device,
        train_epochs=args.train_epochs,
        infer_repeats=args.infer_repeats,
    )

    # Helper for snapshot-batched graph models (identical B=24, max_flights=32768)
    def snap_train_iter(seed: int):
        return train_ds.iter_batches(
            snapshots_per_batch=args.snapshots_per_batch,
            max_flights_per_batch=args.max_flights_per_batch,
            shuffle=True,
            seed=seed,
        )

    def snap_test_iter():
        return test_ds.iter_batches(
            snapshots_per_batch=args.snapshots_per_batch,
            max_flights_per_batch=args.max_flights_per_batch,
            shuffle=False,
        )

    # 3. stpn_airport
    print("\n[runtime-bench] 3/8 stpn_airport", flush=True)
    set_seed(42)
    results["stpn_airport"] = benchmark_neural_model(
        "stpn_airport",
        AirportSTPNBaseline(graphs, train_ds.num_cell_features, train_ds.num_flight_features, cfg.model),
        train_iter_fn=snap_train_iter,
        test_iter_fn=snap_test_iter,
        n_test_flights=test_ds.num_flights,
        device=device,
        train_epochs=args.train_epochs,
        infer_repeats=args.infer_repeats,
    )

    # 4. dst_gat_flight_adapter
    print("\n[runtime-bench] 4/8 dst_gat_flight_adapter", flush=True)
    set_seed(42)
    results["dst_gat_flight_adapter"] = benchmark_neural_model(
        "dst_gat_flight_adapter",
        PaperAirportLSTM(graphs, train_ds.num_cell_features, train_ds.num_flight_features, cfg.model, use_gat=True),
        train_iter_fn=snap_train_iter,
        test_iter_fn=snap_test_iter,
        n_test_flights=test_ds.num_flights,
        device=device,
        train_epochs=args.train_epochs,
        infer_repeats=args.infer_repeats,
    )

    # 6. flat_cell
    print("\n[runtime-bench] 5/8 flat_cell", flush=True)
    set_seed(42)
    flat_cfg = load_config(args.config).model
    flat_cfg.mode = "flat_cell"
    results["flat_cell"] = benchmark_neural_model(
        "flat_cell",
        HierDualFlightNet(graphs, train_ds.num_cell_features, train_ds.num_flight_features, flat_cfg),
        train_iter_fn=snap_train_iter,
        test_iter_fn=snap_test_iter,
        n_test_flights=test_ds.num_flights,
        device=device,
        train_epochs=args.train_epochs,
        infer_repeats=args.infer_repeats,
    )

    # 7. airport_only
    print("\n[runtime-bench] 6/8 airport_only", flush=True)
    set_seed(42)
    apt_cfg = load_config(args.config).model
    apt_cfg.mode = "airport_only"
    results["airport_only"] = benchmark_neural_model(
        "airport_only",
        HierDualFlightNet(graphs, train_ds.num_cell_features, train_ds.num_flight_features, apt_cfg),
        train_iter_fn=snap_train_iter,
        test_iter_fn=snap_test_iter,
        n_test_flights=test_ds.num_flights,
        device=device,
        train_epochs=args.train_epochs,
        infer_repeats=args.infer_repeats,
    )

    # 8. full (HierDualFlightNet)
    print("\n[runtime-bench] 7/8 full", flush=True)
    set_seed(42)
    full_cfg = load_config(args.config).model
    full_cfg.mode = "full"
    results["full"] = benchmark_neural_model(
        "full",
        HierDualFlightNet(graphs, train_ds.num_cell_features, train_ds.num_flight_features, full_cfg),
        train_iter_fn=snap_train_iter,
        test_iter_fn=snap_test_iter,
        n_test_flights=test_ds.num_flights,
        device=device,
        train_epochs=args.train_epochs,
        infer_repeats=args.infer_repeats,
    )

    n_train = train_ds.num_flights
    n_test = test_ds.num_flights
    del train_ds, test_ds
    gc.collect()

    # 5. sgdan_flightnumber_adapter (flight-level neighborhoods; no snapshot amortization)
    print("\n[runtime-bench] 8/8 sgdan_flightnumber_adapter", flush=True)
    chain_train = ChainDataset(
        args.data_dir / "train_2022.npz",
        args.data_dir / "chain_2022.npz",
        training=True,
        neighbor_path=args.data_dir / "sgdan_neighbors_2022.npz",
    )
    chain_test = ChainDataset(
        args.data_dir / "test_2024.npz",
        args.data_dir / "chain_2024.npz",
        training=False,
        neighbor_path=args.data_dir / "sgdan_neighbors_2024.npz",
    )
    set_seed(42)
    results["sgdan_flightnumber_adapter"] = benchmark_neural_model(
        "sgdan_flightnumber_adapter",
        SGDANFlightNumber(vocab.num_carriers, vocab.num_airports),
        train_iter_fn=lambda seed: chain_train.iter_batches(max_flights_per_batch=1024, shuffle=True, seed=seed),
        test_iter_fn=lambda: chain_test.iter_batches(max_flights_per_batch=1024, shuffle=False),
        n_test_flights=n_test,
        device=device,
        train_epochs=min(args.train_epochs, 2),
        infer_repeats=min(args.infer_repeats, 2),
    )
    del chain_train, chain_test
    gc.collect()

    payload = {
        "hardware": {
            "gpu": gpu_name,
            "gpu_total_mib": round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2), 0)
            if device.type == "cuda"
            else None,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
        },
        "protocol": {
            "train_flights_2022": n_train,
            "test_flights_2024": n_test,
            "snapshots_per_batch": args.snapshots_per_batch,
            "max_flights_per_batch": args.max_flights_per_batch,
            "tabular_mlp_batch_flights": 20480,
            "sgdan_batch_flights": 1024,
            "amp_fp16": device.type == "cuda",
            "train_epochs_measured": args.train_epochs,
            "infer_repeats_measured": args.infer_repeats,
            "notes": (
                "Neural Train (s/ep) is median pure training epoch wall time excluding validation "
                "after 12-batch CUDA warmup; CatBoost reports total 1,000-tree GPU fit time. "
                "Infer (ms/10k) is median full-2024 forward prediction pass latency (6,284,670 flights) "
                "scaled per 10,000 flights."
            ),
        },
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[runtime-bench] Saved standardized benchmark -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
