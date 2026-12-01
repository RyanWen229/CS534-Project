"""Evaluation metrics matching the spotlight specification (MAE, RMSE + diagnostics)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute primary metrics (MAE, RMSE in minutes) and operational diagnostics."""
    err = y_pred.astype(np.float64) - y_true.astype(np.float64)
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err * err)))
    p90 = float(np.percentile(abs_err, 90))
    # Severe-delay diagnostic (> 15 min arrival delay, FAA standard threshold)
    true_pos = y_true > 15.0
    pred_pos = y_pred > 15.0
    tp = float(np.sum(true_pos & pred_pos))
    fp = float(np.sum((~true_pos) & pred_pos))
    fn = float(np.sum(true_pos & (~pred_pos)))
    f1_15 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    return {
        "mae": mae,
        "rmse": rmse,
        "p90_abs_err": p90,
        "f1_delay_gt15": f1_15,
        "n_flights": int(len(y_true)),
    }


def paired_weekly_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    week_ids: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute paired block-bootstrap 95% CIs for (model_a - model_b) MAE and RMSE.

    Resampling whole weeks preserves shared weather/system disruption correlation.
    Negative delta means model_a has lower error (better) than model_b.
    """
    rng = np.random.default_rng(seed)
    uniq_weeks = np.unique(week_ids)
    # Pre-aggregate per-week sums for O(W * n_boot) speed
    w_cnt = []
    w_ae_a, w_ae_b = [], []
    w_se_a, w_se_b = [], []
    for w in uniq_weeks:
        m = week_ids == w
        ea = pred_a[m].astype(np.float64) - y_true[m].astype(np.float64)
        eb = pred_b[m].astype(np.float64) - y_true[m].astype(np.float64)
        w_cnt.append(float(np.sum(m)))
        w_ae_a.append(float(np.sum(np.abs(ea))))
        w_ae_b.append(float(np.sum(np.abs(eb))))
        w_se_a.append(float(np.sum(ea * ea)))
        w_se_b.append(float(np.sum(eb * eb)))

    w_cnt = np.asarray(w_cnt)
    w_ae_a, w_ae_b = np.asarray(w_ae_a), np.asarray(w_ae_b)
    w_se_a, w_se_b = np.asarray(w_se_a), np.asarray(w_se_b)

    W = len(uniq_weeks)
    d_mae = np.empty(n_boot, dtype=np.float64)
    d_rmse = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, W, size=W)
        n_tot = np.sum(w_cnt[idx])
        d_mae[b] = (np.sum(w_ae_a[idx]) - np.sum(w_ae_b[idx])) / n_tot
        d_rmse[b] = np.sqrt(np.sum(w_se_a[idx]) / n_tot) - np.sqrt(np.sum(w_se_b[idx]) / n_tot)

    return {
        "delta_mae": (float(np.mean(d_mae)), float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))),
        "delta_rmse": (float(np.mean(d_rmse)), float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))),
    }
