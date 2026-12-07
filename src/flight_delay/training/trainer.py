"""AMP-accelerated PyTorch trainer with snapshot-shared batching and early stopping."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import time
import numpy as np
import torch
import torch.nn as nn

from flight_delay.config import TrainingConfig
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.training.metrics import compute_regression_metrics


def resolve_device(name: str = "auto") -> torch.device:
    """Prefer CUDA, then Apple's Metal backend, then CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process; on macOS check GPU sandbox access")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    return torch.device(name)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loss(cfg: TrainingConfig) -> nn.Module:
    name = cfg.loss.lower()
    if name == "huber":
        return nn.HuberLoss(delta=cfg.huber_delta)
    if name == "l1":
        return nn.L1Loss()
    if name == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss: {cfg.loss}")


def _to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataset: SnapshotFlightDataset,
    device: torch.device,
    snapshots_per_batch: int = 32,
    max_flights_per_batch: int = 65536,
    use_amp: bool = True,
    return_gates: bool = False,
):
    """Evaluate model on unclipped raw ARR_DELAY targets (optionally returning per-flight gates)."""
    model.eval()
    preds_all: List[np.ndarray] = []
    trues_all: List[np.ndarray] = []
    weeks_all: List[np.ndarray] = []
    gates_acc: Dict[str, List[np.ndarray]] = {
        "orig_g_apt": [], "orig_g_air": [], "dest_g_apt": [], "dest_g_air": [],
    }

    amp_enabled = use_amp and device.type == "cuda"
    for batch in dataset.iter_batches(
        snapshots_per_batch=snapshots_per_batch,
        max_flights_per_batch=max_flights_per_batch,
        shuffle=False,
    ):
        b_dev = _to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            if return_gates:
                pred, g_dict = model(b_dev, return_gates=True)
                for k, v in g_dict.items():
                    gates_acc[k].append(v.float().cpu().numpy())
            else:
                pred = model(b_dev)
        preds_all.append(pred.float().cpu().numpy())
        trues_all.append(batch["target_raw"].numpy())
        weeks_all.append(batch["week_id"].numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(trues_all)
    weeks = np.concatenate(weeks_all)
    metrics = compute_regression_metrics(y_true, y_pred)
    if return_gates:
        gates_out = {k: np.concatenate(v) for k, v in gates_acc.items()}
        return metrics, y_pred, y_true, weeks, gates_out
    return metrics, y_pred, y_true, weeks


def train_neural_model(
    model: nn.Module,
    train_ds: SnapshotFlightDataset,
    val_ds: SnapshotFlightDataset,
    cfg: TrainingConfig,
    save_dir: Path,
    run_name: str,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Train a neural model with AMP, cosine LR schedule, and val-MAE early stopping."""
    set_seed(cfg.seed)
    if device is None:
        device = resolve_device()

    save_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    criterion = _make_loss(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    amp_enabled = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_mae = float("inf")
    best_epoch = -1
    no_improve = 0
    history: List[Dict[str, float]] = []
    ckpt_path = save_dir / f"{run_name}_best.pt"

    for epoch in range(1, cfg.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_flights = 0

        for batch in train_ds.iter_batches(
            snapshots_per_batch=cfg.snapshots_per_batch,
            max_flights_per_batch=cfg.max_flights_per_batch,
            shuffle=True,
            seed=cfg.seed + epoch,
        ):
            b_dev = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                pred = model(b_dev)
                loss = criterion(pred, b_dev["target"])

            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            n_f = int(b_dev["target"].numel())
            total_loss += float(loss.item()) * n_f
            total_flights += n_f

        scheduler.step()
        train_loss = total_loss / max(total_flights, 1)
        training_seconds = time.perf_counter() - t0
        peak_gpu_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        val_metrics, _, _, _ = evaluate_model(
            model, val_ds, device,
            snapshots_per_batch=cfg.snapshots_per_batch,
            max_flights_per_batch=cfg.max_flights_per_batch,
            use_amp=cfg.use_amp,
        )
        elapsed = time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "seconds": elapsed,
            "training_seconds": training_seconds,
            "peak_training_gpu_bytes": peak_gpu_bytes,
        }
        history.append(rec)
        print(
            f"[{run_name}] Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"loss={train_loss:.3f} | val_MAE={val_metrics['mae']:.2f}m | "
            f"val_RMSE={val_metrics['rmse']:.2f}m | {elapsed:.1f}s"
        )

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {"model_state": model.state_dict(), "epoch": epoch, "val_metrics": val_metrics},
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                print(f"[{run_name}] Early stopping at epoch {epoch} (best={best_epoch}, MAE={best_val_mae:.2f}m)")
                break

    # Restore best checkpoint
    best_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state"])

    summary = {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        "best_val_metrics": best_state["val_metrics"],
        "num_params": sum(p.numel() for p in model.parameters()),
        "checkpoint": str(ckpt_path),
        "history": history,
    }
    with open(save_dir / f"{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
