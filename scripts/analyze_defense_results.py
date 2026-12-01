#!/usr/bin/env python3
"""Comprehensive 2024 held-out diagnostics, gate interpretability, and publication figures.

Generates:
  - reports/defense_analysis.json
  - reports/final_results_summary.md
  - reports/figures/fig1_main_benchmark_ci.png
  - reports/figures/fig2_subgroup_stratified.png
  - reports/figures/fig3_monthly_stability_2024.png
  - reports/figures/fig4_crowdstrike_vs_storm_gates.png
  - reports/figures/fig5_design_ablations.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flight_delay.data.preprocessing import EntityVocab
from flight_delay.training.metrics import compute_regression_metrics, paired_weekly_bootstrap_ci


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "full": "#1b6ca8",
    "airport_only": "#2a9d8f",
    "airline_only": "#e76f51",
    "flat_cell": "#8d5b4c",
    "rewired_graph": "#6c757d",
    "no_graph": "#f4a261",
    "stpn_airport": "#9b5de5",
    "mlp": "#577590",
    "catboost_mae": "#d62828",
    "catboost_rmse": "#bc4749",
    "constant_median": "#adb5bd",
    "constant_mean": "#ced4da",
}

LABELS = {
    "full": "HierDualFlightNet (Full)",
    "airport_only": "Airport-Only (G_apt)",
    "airline_only": "Airline-Only (G_flow)",
    "flat_cell": "Flat Cell GNN",
    "rewired_graph": "Rewired Graph Control",
    "no_graph": "No-Graph Cell GRU",
    "stpn_airport": "Airport-Only STPN",
    "mlp": "Tabular MLP + Hist",
    "catboost_mae": "CatBoost (MAE)",
    "catboost_rmse": "CatBoost (RMSE)",
    "constant_median": "Constant Median",
    "constant_mean": "Constant Mean",
}


def load_metrics_dict(run_dir: Path) -> Dict[str, dict]:
    out = {}
    if not run_dir.exists():
        return out
    for p in sorted(run_dir.glob("*_test_metrics.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["run_name"]] = d
    return out


def compute_train_route_and_airport_stats(data_dir: Path, vocab: EntityVocab) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 2022 training route counts (A x A) and airport total flight counts (A,)."""
    tr = np.load(data_dir / "train_2022.npz")
    ori = tr["flight_origin_id"]
    dst = tr["flight_dest_id"]
    A = vocab.num_airports
    route_counts = np.zeros((A, A), dtype=np.int64)
    np.add.at(route_counts, (ori, dst), 1)
    apt_counts = np.bincount(ori, minlength=A) + np.bincount(dst, minlength=A)
    return route_counts, apt_counts


def fig1_main_benchmark(
    main_metrics: Dict[str, dict],
    paired_cis: Dict[str, dict],
    fig_path: Path,
) -> None:
    core_order = [
        "full", "airport_only", "airline_only", "flat_cell", "rewired_graph",
        "no_graph", "stpn_airport", "mlp", "catboost_mae", "catboost_rmse",
        "constant_median", "constant_mean",
    ]
    present = [m for m in core_order if m in main_metrics]
    present.sort(key=lambda m: main_metrics[m]["test_metrics"]["mae"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Test MAE & RMSE horizontal bars
    y_pos = np.arange(len(present))
    maes = [main_metrics[m]["test_metrics"]["mae"] for m in present]
    rmses = [main_metrics[m]["test_metrics"]["rmse"] for m in present]
    colors = [PALETTE.get(m, "#4c72b0") for m in present]
    ylabels = [LABELS.get(m, m) for m in present]

    bars = ax1.barh(y_pos, maes, height=0.62, color=colors, edgecolor="black", linewidth=0.5, alpha=0.92)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels)
    ax1.invert_yaxis()
    ax1.set_xlabel("2024 Held-Out Test MAE (minutes, lower is better)")
    ax1.set_title("A. 2024 Held-Out Test MAE (6.28M Flights, 1h Cutoff)")
    x_max = max(maes) * 1.24
    ax1.set_xlim(0, x_max)
    for bar, mae, rmse, m in zip(bars, maes, rmses, present):
        f1 = main_metrics[m]["test_metrics"]["f1_delay_gt15"]
        ax1.text(
            mae + x_max * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{mae:.2f}m  (RMSE {rmse:.1f}, F1 {f1:.2f})",
            va="center", ha="left", fontsize=8.5,
            fontweight="bold" if m == "full" else "normal",
        )

    # Panel B: Paired Weekly Block-Bootstrap 95% CIs (full - baseline)
    comp_models = [m for m in present if m != "full" and m in paired_cis]
    y_c = np.arange(len(comp_models))
    means = [paired_cis[m]["delta_mae"][0] for m in comp_models]
    lo = [paired_cis[m]["delta_mae"][0] - paired_cis[m]["delta_mae"][1] for m in comp_models]
    hi = [paired_cis[m]["delta_mae"][2] - paired_cis[m]["delta_mae"][0] for m in comp_models]
    c_colors = ["#1b6ca8" if val < 0 else "#d62828" for val in means]

    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.errorbar(
        means, y_c, xerr=[lo, hi], fmt="o", markersize=6,
        ecolor="#333333", elinewidth=1.4, capsize=3.5, color="#1b6ca8",
    )
    for yi, val, col in zip(y_c, means, c_colors):
        ax2.plot(val, yi, "o", color=col, markersize=6.5, zorder=5)
        offset = -0.15 if val < 0 else 0.15
        ha = "right" if val < 0 else "left"
        ax2.text(val, yi - 0.28, f"{val:+.3f}m", ha="center", va="bottom", fontsize=8, color=col, fontweight="bold")
    ax2.set_yticks(y_c)
    ax2.set_yticklabels([LABELS.get(m, m) for m in comp_models])
    ax2.invert_yaxis()
    ax2.set_xlim(min(means) - 0.85, 0.45)
    ax2.set_xlabel("Δ MAE = Full − Baseline (minutes; negative = Full better)")
    ax2.set_title("B. Paired Weekly Block-Bootstrap 95% CIs")

    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def fig2_subgroups(subgroups: dict, fig_path: Path) -> None:
    models = [m for m in ["full", "airport_only", "airline_only", "flat_cell", "stpn_airport", "no_graph", "catboost_mae"] if m in subgroups["severity"]]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    def _plot_grouped(ax, section_key: str, buckets: List[str], title: str, xlabel: str):
        x = np.arange(len(buckets))
        w = 0.80 / max(len(models), 1)
        for i, m in enumerate(models):
            vals = [subgroups[section_key][m][b]["mae"] for b in buckets]
            ax.bar(
                x + (i - (len(models) - 1) / 2.0) * w,
                vals, width=w * 0.92,
                label=LABELS.get(m, m),
                color=PALETTE.get(m, "#555555"),
                edgecolor="black", linewidth=0.35, alpha=0.92,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(buckets, rotation=15, ha="right", fontsize=8.8)
        ax.set_ylabel("2024 Test MAE (minutes)")
        ax.set_title(title)
        ax.set_xlabel(xlabel)

    _plot_grouped(axes[0], "severity", ["Early/On-time (<=0m)", "Minor (1-15m)", "Moderate (15-60m)", "Severe (>60m)"],
                  "A. Error by True Delay Severity", "True ARR_DELAY Regime")
    _plot_grouped(axes[1], "route_sparsity", ["Unseen in 2022", "Sparse (1-99)", "Medium (100-999)", "Dense (>=1000)"],
                  "B. Error by 2022 Route Frequency", "Training-Year Route Volume")
    axes[1].set_ylim(18.0, 25.5)
    axes[1].set_ylabel("2024 Test MAE (minutes, zoomed)")
    _plot_grouped(axes[2], "airport_tier", ["Top-15 Hubs", "Medium Hubs", "Regional Spokes", "Cold-Start Cell"],
                  "C. Error by Airport Tier & Cold-Start Cells", "Origin Airport / Cell Type")
    axes[2].set_ylim(18.0, 26.5)
    axes[2].set_ylabel("2024 Test MAE (minutes, zoomed)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=min(len(models), 4), frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def fig3_monthly(monthly: dict, fig_path: Path) -> None:
    models = [m for m in ["full", "flat_cell", "stpn_airport", "no_graph", "catboost_mae", "constant_median"] if m in monthly]
    months = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    m_labels = ["Jan", "Feb", "Mar*", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.6))
    for m in models:
        maes = [monthly[m].get(str(mo), {}).get("mae", np.nan) for mo in months]
        rmses = [monthly[m].get(str(mo), {}).get("rmse", np.nan) for mo in months]
        lw = 2.6 if m == "full" else (1.5 if m == "constant_median" else 1.8)
        ls = "--" if m == "constant_median" else "-"
        marker = "o" if m == "full" else "s"
        ax1.plot(months, maes, label=LABELS.get(m, m), color=PALETTE.get(m, "#333"), linewidth=lw, linestyle=ls, marker=marker, markersize=4.5)
        ax2.plot(months, rmses, label=LABELS.get(m, m), color=PALETTE.get(m, "#333"), linewidth=lw, linestyle=ls, marker=marker, markersize=4.5)

    for ax, ylabel, title in [
        (ax1, "Monthly MAE (minutes)", "A. 2024 Monthly MAE Stability"),
        (ax2, "Monthly RMSE (minutes)", "B. 2024 Monthly RMSE Stability"),
    ]:
        ax.axvspan(2.6, 3.4, color="#ffe5d9", alpha=0.55, label=None)
        ax.text(3.0, ax.get_ylim()[1] * 0.98, "Mar 2024\nmissing\nin Aeolus", ha="center", va="top", fontsize=7.5, color="#9d0208")
        ax.set_xticks(months)
        ax.set_xticklabels(m_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def fig4_case_studies(crowdstrike: dict, storm: dict, fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # --- Top-Left: CrowdStrike July 16-26 Delay & Model MAE on DL Jul 19-23 ---
    ax = axes[0, 0]
    cs_models = [m for m in ["full", "airline_only", "airport_only", "flat_cell", "stpn_airport", "no_graph", "catboost_mae"] if m in crowdstrike["dl_peak_metrics"]]
    x = np.arange(len(cs_models))
    vals = [crowdstrike["dl_peak_metrics"][m]["mae"] for m in cs_models]
    bars = ax.bar(x, vals, color=[PALETTE.get(m, "#555") for m in cs_models], edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(m, m).replace(" (", "\n(") for m in cs_models], rotation=20, ha="right", fontsize=8.3)
    ax.set_ylabel("MAE on Delta Flights (minutes)")
    ax.set_title(f"A. CrowdStrike Airline Meltdown (Delta, Jul 19–23, 2024)\nMean DL Delay: +{crowdstrike['dl_mean_delay']:.1f}m vs Other Carriers: +{crowdstrike['other_mean_delay']:.1f}m")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.1f}m", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.15)

    # --- Bottom-Left: CrowdStrike Daily Gate Activation (DL vs Others) ---
    ax = axes[1, 0]
    days = crowdstrike["daily_series"]["dates"]
    x_d = np.arange(len(days))
    ax.plot(x_d, crowdstrike["daily_series"]["dl_g_air"], "o-", color="#d62828", linewidth=2.4, label="Delta: Airline Gate (g_air)")
    ax.plot(x_d, crowdstrike["daily_series"]["other_g_air"], "s--", color="#e76f51", linewidth=1.6, alpha=0.8, label="Other Carriers: Airline Gate (g_air)")
    ax.plot(x_d, crowdstrike["daily_series"]["dl_g_apt"], "^-", color="#1b6ca8", linewidth=2.2, label="Delta: Airport Gate (g_apt)")
    ax.plot(x_d, crowdstrike["daily_series"]["other_g_apt"], "v--", color="#2a9d8f", linewidth=1.6, alpha=0.8, label="Other Carriers: Airport Gate (g_apt)")
    # Highlight July 19-23
    peak_idx = [i for i, d in enumerate(days) if "07-19" <= d[5:] <= "07-23"]
    if peak_idx:
        ax.axvspan(min(peak_idx) - 0.35, max(peak_idx) + 0.35, color="#ffd6d6", alpha=0.45, label="CrowdStrike Peak (Jul 19–23)")
    ax.set_xticks(x_d)
    ax.set_xticklabels([d[5:] for d in days], rotation=25)
    ax.set_ylabel("Mean Learned Sigmoid Gate Weight")
    ax.set_title("B. Learned Hierarchical Gates During CrowdStrike Outage")
    ax.legend(fontsize=8, loc="best", frameon=True)

    # --- Top-Right: Regional Airport-Wide Weather Storm MAE ---
    ax = axes[0, 1]
    st_models = [m for m in ["full", "airport_only", "airline_only", "flat_cell", "stpn_airport", "no_graph", "catboost_mae"] if m in storm["storm_metrics"]]
    x = np.arange(len(st_models))
    vals = [storm["storm_metrics"][m]["mae"] for m in st_models]
    bars = ax.bar(x, vals, color=[PALETTE.get(m, "#555") for m in st_models], edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(m, m).replace(" (", "\n(") for m in st_models], rotation=20, ha="right", fontsize=8.3)
    ax.set_ylabel(f"MAE at {storm['airport']} (minutes)")
    ax.set_title(f"C. Regional Airport Storm ({storm['airport']}, {storm['date_str']})\nMean Hub Delay: +{storm['mean_delay']:.1f}m across {storm['num_carriers']} carriers")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.1f}m", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.15)

    # --- Bottom-Right: Gate Shift Comparison (Normal vs Regional Storm vs CrowdStrike DL) ---
    ax = axes[1, 1]
    regimes = ["2024 Normal\nBaseline", f"Regional Storm\n({storm['airport']} {storm['date_str'][5:]})", "Airline Meltdown\n(Delta Jul 19–23)"]
    g_apt_vals = [storm["normal_g_apt"], storm["storm_g_apt"], crowdstrike["dl_peak_g_apt"]]
    g_air_vals = [storm["normal_g_air"], storm["storm_g_air"], crowdstrike["dl_peak_g_air"]]
    xr = np.arange(len(regimes))
    w = 0.34
    b1 = ax.bar(xr - w / 2, g_apt_vals, width=w, color="#1b6ca8", edgecolor="black", linewidth=0.5, label="Airport Gate (g_apt)")
    b2 = ax.bar(xr + w / 2, g_air_vals, width=w, color="#d62828", edgecolor="black", linewidth=0.5, label="Airline Gate (g_air)")
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Mean Origin Cell Gate Activation")
    ax.set_ylim(0, max(g_apt_vals + g_air_vals) * 1.18)
    ax.set_title("D. Dynamic Gate Specialization Across Disruption Regimes")
    ax.legend(fontsize=8.5, loc="best")

    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def fig5_design_ablations(design_data: dict, fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))

    # Panel A: Active-Cell Masking & Multi-Seed Reproducibility
    ax = axes[0, 0]
    ms = design_data.get("multiseed", {})
    names_a, means_a, stds_a, cols_a = [], [], [], []
    for key, lbl, col in [
        ("full", "Full (Masked, 3 seeds)", "#1b6ca8"),
        ("full_no_mask", "Full (No Mask)", "#6c757d"),
        ("airport_only", "Airport-Only (3 seeds)", "#2a9d8f"),
        ("airline_only", "Airline-Only (3 seeds)", "#e76f51"),
        ("flat_cell", "Flat Cell (3 seeds)", "#8d5b4c"),
        ("rewired_graph", "Rewired Graph (3 seeds)", "#9b5de5"),
        ("no_graph", "No-Graph GRU (3 seeds)", "#f4a261"),
    ]:
        if key in ms:
            names_a.append(lbl)
            means_a.append(ms[key]["mae_mean"])
            stds_a.append(ms[key]["mae_std"])
            cols_a.append(col)
    if names_a:
        ya = np.arange(len(names_a))
        bars = ax.barh(ya, means_a, xerr=stds_a, height=0.58, color=cols_a, edgecolor="black", linewidth=0.5, capsize=3.5)
        ax.set_yticks(ya)
        ax.set_yticklabels(names_a, fontsize=8.8)
        ax.invert_yaxis()
        x_lo = min(means_a) - 0.6
        x_hi = max(means_a) + 1.0
        ax.set_xlim(max(0, x_lo), x_hi)
        for b, mn, sd in zip(bars, means_a, stds_a):
            txt = f"{mn:.3f} ± {sd:.3f}m" if sd > 0 else f"{mn:.3f}m"
            ax.text(mn + sd + 0.06, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=8.3)
    ax.set_xlabel("2024 Test MAE (minutes)")
    ax.set_title("A. Active-Cell Masking & 3-Seed Reproducibility")

    # Panel B: Loss Function Pareto Frontier (MAE vs RMSE)
    ax = axes[0, 1]
    losses = design_data.get("loss_ablation", {})
    offsets = {
        "full": (10, -18),
        "full_l1": (10, 8),
        "full_mse": (10, 4),
        "catboost_mae": (-92, -16),
        "catboost_rmse": (-95, 10),
    }
    for key, lbl, col, mk in [
        ("full", "Huber (δ=15)", "#1b6ca8", "o"),
        ("full_l1", "L1 (MAE Loss)", "#2a9d8f", "s"),
        ("full_mse", "MSE (RMSE Loss)", "#e76f51", "^"),
        ("catboost_mae", "CatBoost (MAE)", "#d62828", "D"),
        ("catboost_rmse", "CatBoost (RMSE)", "#bc4749", "v"),
    ]:
        if key in losses:
            tm = losses[key]
            ax.scatter(tm["mae"], tm["rmse"], s=95, color=col, marker=mk, edgecolor="black", linewidth=0.6, label=lbl, zorder=5)
            dx, dy = offsets.get(key, (7, 5))
            ax.annotate(
                f"{lbl}\n(F1={tm['f1_delay_gt15']:.2f})",
                (tm["mae"], tm["rmse"]),
                textcoords="offset points", xytext=(dx, dy), fontsize=8.2,
            )
    ax.set_xlim(21.55, 24.35)
    ax.set_ylim(54.45, 58.35)
    ax.set_xlabel("2024 Test MAE (minutes, lower is better)")
    ax.set_ylabel("2024 Test RMSE (minutes, lower is better)")
    ax.set_title("B. Loss Function Trade-Off (MAE vs. RMSE & F1>15m)")
    ax.legend(fontsize=8, loc="center right")

    # Panel C: Temporal Bin Resolution (60m vs 30m)
    ax = axes[1, 0]
    res = design_data.get("temporal_resolution", {})
    m_keys = [m for m in ["full", "flat_cell", "no_graph", "mlp", "catboost_mae"] if m in res.get("60m", {}) and m in res.get("30m", {})]
    if m_keys:
        xc = np.arange(len(m_keys))
        w = 0.35
        v60 = [res["60m"][m]["mae"] for m in m_keys]
        v30 = [res["30m"][m]["mae"] for m in m_keys]
        b60 = ax.bar(xc - w / 2, v60, width=w, color="#577590", edgecolor="black", linewidth=0.5, label="60-min bins (K=6)")
        b30 = ax.bar(xc + w / 2, v30, width=w, color="#1b6ca8", edgecolor="black", linewidth=0.5, label="30-min bins (K=12)")
        for b, v in list(zip(b60, v60)) + list(zip(b30, v30)):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xc)
        ax.set_xticklabels([LABELS.get(m, m).replace(" (", "\n(") for m in m_keys], rotation=15, ha="right", fontsize=8.3)
        ax.set_ylim(max(0, min(v60 + v30) - 1.5), max(v60 + v30) + 1.0)
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "30-min ablation pending", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("2024 Test MAE (minutes)")
    ax.set_title("C. Temporal Bin Granularity (60-min vs. 30-min)")

    # Panel D: Weather Causality Ablation
    ax = axes[1, 1]
    wx = design_data.get("weather_ablation", {})
    w_modes = [k for k in ["none", "origin_only", "all"] if k in wx]
    w_labels = {"none": "No Weather\n(Strict Cutoff)", "origin_only": "Origin Weather Only\n(Pre-Departure Safe)", "all": "Origin + Dest Weather\n(Risk of Dest Leakage)"}
    if w_modes:
        xd = np.arange(len(w_modes))
        w = 0.34
        vf = [wx[k].get("full", {}).get("mae", np.nan) for k in w_modes]
        vc = [wx[k].get("catboost_mae", {}).get("mae", np.nan) for k in w_modes]
        bf = ax.bar(xd - w / 2, vf, width=w, color="#1b6ca8", edgecolor="black", linewidth=0.5, label="HierDualFlightNet (Full)")
        bc = ax.bar(xd + w / 2, vc, width=w, color="#d62828", edgecolor="black", linewidth=0.5, label="CatBoost (MAE)")
        for b, v in list(zip(bf, vf)) + list(zip(bc, vc)):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xd)
        ax.set_xticklabels([w_labels[k] for k in w_modes], fontsize=8.5)
        vals_fin = [v for v in vf + vc if np.isfinite(v)]
        ax.set_ylim(max(0, min(vals_fin) - 1.5), max(vals_fin) + 1.0)
        ax.legend(fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "Weather ablation pending", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("2024 Test MAE (minutes)")
    ax.set_title("D. Weather Causality Ablation")

    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    main_dir = ROOT / "runs/cross_year_60m"
    data_60m = ROOT / "data/processed_60m"
    fig_dir = ROOT / "reports/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    vocab = EntityVocab.load(data_60m / "vocab.json")
    main_metrics = load_metrics_dict(main_dir)
    if "full" not in main_metrics:
        raise FileNotFoundError(f"Expected full_test_metrics.json in {main_dir}")

    meta = np.load(main_dir / "test_2024_meta.npz")
    y_true = meta["y_true"]
    week_id = meta["week_id"]
    date_ymd = meta["date_ymd"]
    month = meta["month"]
    carrier_id = meta["carrier_id"]
    origin_id = meta["origin_id"]
    dest_id = meta["dest_id"]
    orig_cell_id = meta["orig_cell_id"]
    dest_cell_id = meta["dest_cell_id"]

    # Load predictions for core models
    core_models = [
        "full", "airport_only", "airline_only", "flat_cell", "rewired_graph",
        "no_graph", "stpn_airport", "mlp", "catboost_mae", "catboost_rmse",
        "constant_median", "constant_mean",
    ]
    preds: Dict[str, np.ndarray] = {}
    full_gates: Dict[str, np.ndarray] = {}
    for m in core_models:
        p = main_dir / f"{m}_test_preds.npz"
        if p.exists():
            d = np.load(p)
            preds[m] = d["y_pred"]
            if m == "full" and "orig_g_apt" in d.files:
                for gk in ("orig_g_apt", "orig_g_air", "dest_g_apt", "dest_g_air"):
                    full_gates[gk] = d[gk]

    # 1) Paired weekly block-bootstrap 95% CIs (full minus each baseline)
    print("[analyze] Computing paired weekly block-bootstrap 95% CIs ...", flush=True)
    paired_cis = {}
    for m in preds:
        if m == "full":
            continue
        ci = paired_weekly_bootstrap_ci(y_true, preds["full"], preds[m], week_id, n_boot=500, seed=42)
        paired_cis[m] = {
            "delta_mae": [round(x, 4) for x in ci["delta_mae"]],
            "delta_rmse": [round(x, 4) for x in ci["delta_rmse"]],
        }

    # 2) Stratified subgroups on 2024
    print("[analyze] Computing 2024 stratified subgroup breakdowns ...", flush=True)
    route_counts, apt_counts = compute_train_route_and_airport_stats(data_60m, vocab)
    test_route_freq = route_counts[origin_id, dest_id]
    top15_apts = set(np.argsort(-apt_counts)[:15].tolist())
    top60_apts = set(np.argsort(-apt_counts)[:60].tolist())
    is_top15 = np.isin(origin_id, list(top15_apts))
    is_med = np.isin(origin_id, list(top60_apts - top15_apts))
    is_spoke = ~(is_top15 | is_med)
    is_cold_cell = (orig_cell_id < 0) | (dest_cell_id < 0)

    sev_masks = {
        "Early/On-time (<=0m)": y_true <= 0.0,
        "Minor (1-15m)": (y_true > 0.0) & (y_true <= 15.0),
        "Moderate (15-60m)": (y_true > 15.0) & (y_true <= 60.0),
        "Severe (>60m)": y_true > 60.0,
    }
    route_masks = {
        "Unseen in 2022": test_route_freq == 0,
        "Sparse (1-99)": (test_route_freq >= 1) & (test_route_freq < 100),
        "Medium (100-999)": (test_route_freq >= 100) & (test_route_freq < 1000),
        "Dense (>=1000)": test_route_freq >= 1000,
    }
    tier_masks = {
        "Top-15 Hubs": is_top15,
        "Medium Hubs": is_med,
        "Regional Spokes": is_spoke,
        "Cold-Start Cell": is_cold_cell,
    }

    subgroups = {"severity": {}, "route_sparsity": {}, "airport_tier": {}, "bucket_counts": {}}
    for sec, mm in [("severity", sev_masks), ("route_sparsity", route_masks), ("airport_tier", tier_masks)]:
        subgroups["bucket_counts"][sec] = {k: int(v.sum()) for k, v in mm.items()}
        for m, yp in preds.items():
            subgroups[sec][m] = {}
            for bname, bmask in mm.items():
                if np.any(bmask):
                    subgroups[sec][m][bname] = compute_regression_metrics(y_true[bmask], yp[bmask])

    # 3) Month-by-month 2024 stability
    monthly = {}
    for m, yp in preds.items():
        monthly[m] = {}
        for mo in range(1, 13):
            mm = month == mo
            if np.any(mm):
                monthly[m][str(mo)] = compute_regression_metrics(y_true[mm], yp[mm])

    # 4) Case Study 1: July 19-23, 2024 CrowdStrike Delta Meltdown
    print("[analyze] Running CrowdStrike & Regional Storm gate interpretability case studies ...", flush=True)
    dl_id = vocab.carrier_to_id.get("DL", -1)
    cs_peak_dl = (date_ymd >= 20240719) & (date_ymd <= 20240723) & (carrier_id == dl_id)
    cs_peak_oth = (date_ymd >= 20240719) & (date_ymd <= 20240723) & (carrier_id != dl_id)
    cs_days = list(range(20240716, 20240727))

    daily_series = {"dates": [], "dl_delay": [], "other_delay": [], "dl_g_air": [], "other_g_air": [], "dl_g_apt": [], "other_g_apt": []}
    for d_int in cs_days:
        m_dl = (date_ymd == d_int) & (carrier_id == dl_id)
        m_ot = (date_ymd == d_int) & (carrier_id != dl_id)
        ds = f"{d_int // 10000:04d}-{(d_int // 100) % 100:02d}-{d_int % 100:02d}"
        daily_series["dates"].append(ds)
        daily_series["dl_delay"].append(float(np.mean(y_true[m_dl])) if np.any(m_dl) else float("nan"))
        daily_series["other_delay"].append(float(np.mean(y_true[m_ot])) if np.any(m_ot) else float("nan"))
        if full_gates:
            daily_series["dl_g_air"].append(float(np.nanmean(full_gates["orig_g_air"][m_dl])))
            daily_series["other_g_air"].append(float(np.nanmean(full_gates["orig_g_air"][m_ot])))
            daily_series["dl_g_apt"].append(float(np.nanmean(full_gates["orig_g_apt"][m_dl])))
            daily_series["other_g_apt"].append(float(np.nanmean(full_gates["orig_g_apt"][m_ot])))

    crowdstrike = {
        "dl_flights": int(cs_peak_dl.sum()),
        "other_flights": int(cs_peak_oth.sum()),
        "dl_mean_delay": float(np.mean(y_true[cs_peak_dl])),
        "other_mean_delay": float(np.mean(y_true[cs_peak_oth])),
        "dl_peak_metrics": {m: compute_regression_metrics(y_true[cs_peak_dl], yp[cs_peak_dl]) for m, yp in preds.items()},
        "other_peak_metrics": {m: compute_regression_metrics(y_true[cs_peak_oth], yp[cs_peak_oth]) for m, yp in preds.items()},
        "dl_peak_g_apt": float(np.nanmean(full_gates["orig_g_apt"][cs_peak_dl])) if full_gates else float("nan"),
        "dl_peak_g_air": float(np.nanmean(full_gates["orig_g_air"][cs_peak_dl])) if full_gates else float("nan"),
        "other_peak_g_apt": float(np.nanmean(full_gates["orig_g_apt"][cs_peak_oth])) if full_gates else float("nan"),
        "other_peak_g_air": float(np.nanmean(full_gates["orig_g_air"][cs_peak_oth])) if full_gates else float("nan"),
        "daily_series": daily_series,
    }

    # 5) Case Study 2: Auto-detect Top Regional Airport-Wide Weather Storm Day (outside Jul 19-23)
    # Find (hub_airport, date) with >= 300 departing flights, >= 5 carriers all averaging > 25m delay, highest mean delay
    not_cs = ~((date_ymd >= 20240719) & (date_ymd <= 20240724))
    best_storm = None
    best_score = -1.0
    for aid in sorted(top15_apts):
        m_a = (origin_id == aid) & not_cs
        u_dates, inv_d, cnt_d = np.unique(date_ymd[m_a], return_inverse=True, return_counts=True)
        y_a = y_true[m_a]
        c_a = carrier_id[m_a]
        for di, d_int in enumerate(u_dates):
            if cnt_d[di] < 250:
                continue
            md = inv_d == di
            mean_d = float(np.mean(y_a[md]))
            if mean_d <= best_score:
                continue
            # Check multi-carrier breadth (true airport-wide storm, not 1 airline)
            u_c = np.unique(c_a[md])
            bad_carriers = sum(1 for ci in u_c if np.sum(c_a[md] == ci) >= 10 and np.mean(y_a[md][c_a[md] == ci]) > 30.0)
            if bad_carriers >= 4:
                best_score = mean_d
                best_storm = (int(aid), int(d_int), int(cnt_d[di]), int(bad_carriers), mean_d)

    s_aid, s_date, s_cnt, s_ncar, s_mean = best_storm
    s_mask = (origin_id == s_aid) & (date_ymd == s_date)
    normal_mask = (y_true >= -15.0) & (y_true <= 15.0) & not_cs
    s_date_str = f"{s_date // 10000:04d}-{(s_date // 100) % 100:02d}-{s_date % 100:02d}"
    storm = {
        "airport": vocab.airports[s_aid],
        "date_ymd": s_date,
        "date_str": s_date_str,
        "flights": s_cnt,
        "num_carriers": s_ncar,
        "mean_delay": s_mean,
        "storm_metrics": {m: compute_regression_metrics(y_true[s_mask], yp[s_mask]) for m, yp in preds.items()},
        "storm_g_apt": float(np.nanmean(full_gates["orig_g_apt"][s_mask])) if full_gates else float("nan"),
        "storm_g_air": float(np.nanmean(full_gates["orig_g_air"][s_mask])) if full_gates else float("nan"),
        "normal_g_apt": float(np.nanmean(full_gates["orig_g_apt"][normal_mask])) if full_gates else float("nan"),
        "normal_g_air": float(np.nanmean(full_gates["orig_g_air"][normal_mask])) if full_gates else float("nan"),
    }

    # 6) Collect Design Ablations (Masking, Loss, Multi-seed, 30m, Weather)
    multiseed = {}
    for base in ["full", "flat_cell", "rewired_graph", "no_graph", "airport_only", "airline_only"]:
        runs = [base, f"{base}_seed1024", f"{base}_seed2025"]
        maes_r = [main_metrics[r]["test_metrics"]["mae"] for r in runs if r in main_metrics]
        rmses_r = [main_metrics[r]["test_metrics"]["rmse"] for r in runs if r in main_metrics]
        if maes_r:
            multiseed[base] = {
                "n_seeds": len(maes_r),
                "mae_mean": float(np.mean(maes_r)),
                "mae_std": float(np.std(maes_r, ddof=1)) if len(maes_r) > 1 else 0.0,
                "rmse_mean": float(np.mean(rmses_r)),
                "rmse_std": float(np.std(rmses_r, ddof=1)) if len(rmses_r) > 1 else 0.0,
            }
    if "full_no_mask" in main_metrics:
        multiseed["full_no_mask"] = {
            "n_seeds": 1,
            "mae_mean": float(main_metrics["full_no_mask"]["test_metrics"]["mae"]),
            "mae_std": 0.0,
            "rmse_mean": float(main_metrics["full_no_mask"]["test_metrics"]["rmse"]),
            "rmse_std": 0.0,
        }

    loss_ablation = {
        k: main_metrics[k]["test_metrics"]
        for k in ["full", "full_l1", "full_mse", "catboost_mae", "catboost_rmse"]
        if k in main_metrics
    }

    m30 = load_metrics_dict(ROOT / "runs/ablation_30m")
    temporal_resolution = {
        "60m": {k: main_metrics[k]["test_metrics"] for k in main_metrics},
        "30m": {k: m30[k]["test_metrics"] for k in m30},
    }

    m_ow = load_metrics_dict(ROOT / "runs/ablation_orig_weather")
    m_aw = load_metrics_dict(ROOT / "runs/ablation_all_weather")
    weather_ablation = {
        "none": {k: main_metrics[k]["test_metrics"] for k in ["full", "catboost_mae"] if k in main_metrics},
    }
    if m_ow:
        weather_ablation["origin_only"] = {k: m_ow[k]["test_metrics"] for k in m_ow}
    if m_aw:
        weather_ablation["all"] = {k: m_aw[k]["test_metrics"] for k in m_aw}

    design_data = {
        "multiseed": multiseed,
        "loss_ablation": loss_ablation,
        "temporal_resolution": temporal_resolution,
        "weather_ablation": weather_ablation,
    }

    # Generate all 5 publication figures
    print("[analyze] Generating 5 publication figures ...", flush=True)
    fig1_main_benchmark(main_metrics, paired_cis, fig_dir / "fig1_main_benchmark_ci.png")
    fig2_subgroups(subgroups, fig_dir / "fig2_subgroup_stratified.png")
    fig3_monthly(monthly, fig_dir / "fig3_monthly_stability_2024.png")
    fig4_case_studies(crowdstrike, storm, fig_dir / "fig4_crowdstrike_vs_storm_gates.png")
    fig5_design_ablations(design_data, fig_dir / "fig5_design_ablations.png")

    full_payload = {
        "main_metrics": main_metrics,
        "paired_cis": paired_cis,
        "subgroups": subgroups,
        "monthly": monthly,
        "crowdstrike": crowdstrike,
        "storm": storm,
        "design": design_data,
    }
    (ROOT / "reports/defense_analysis.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")

    # Write clean Markdown report
    core_sorted = sorted([m for m in core_models if m in main_metrics], key=lambda m: main_metrics[m]["test_metrics"]["mae"])
    lines = [
        "# CS 534 Final Cross-Year Benchmark & Interpretability Report (2022 → 2023 → 2024)",
        "",
        "## 1. Audited Dataset Scope (Exact OpenFlights IANA-UTC + Clock Audit)",
        "",
        "- **Train (2022):** 6,413,036 audited flights (380 clock/DST anomalies rejected; 17 carriers, 316 airports, 1,794 active cells).",
        "- **Validation (2023):** 6,645,020 audited flights (441 rejected; 21,644 unseen origin cells handled via Airport Supernode fallback).",
        "- **Held-Out Test (2024):** 6,284,670 audited flights across 11 available months (**March 2024 is absent in upstream Aeolus**; 170 anomalies rejected; 36,177 unseen origin cells).",
        "- **Frozen 2022 Graphs:** $\\mathcal{G}_{\\text{apt}}$ has 6,853 directed edges; $\\mathcal{G}_{\\text{flow}}$ has 7,752 directed edges (5.8× sparser than `flat_cell`'s 85,480 clique edges).",
        "",
        "## 2. Main 2024 Held-Out Test Benchmark (60-min bins, 1-hour cutoff)",
        "",
        "| Model | Active Params | Val MAE (2023) | Test MAE (2024) | Test RMSE (2024) | P90 Abs Err | F1 (>15m) | Δ MAE vs Full [95% CI] |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for m in core_sorted:
        r = main_metrics[m]
        vm, tm = r["val_metrics"], r["test_metrics"]
        p_str = f"{r.get('num_params', 0):,}" if r.get("num_params") else "—"
        if m == "full":
            ci_str = "Reference"
        elif m in paired_cis:
            dm = paired_cis[m]["delta_mae"]
            ci_str = f"{dm[0]:+.3f} [{dm[1]:+.3f}, {dm[2]:+.3f}]"
        else:
            ci_str = "—"
        lines.append(
            f"| **{LABELS.get(m, m)}** (`{m}`) | {p_str} | {vm['mae']:.3f} | **{tm['mae']:.3f}** | "
            f"{tm['rmse']:.3f} | {tm['p90_abs_err']:.2f} | {tm['f1_delay_gt15']:.3f} | {ci_str} |"
        )

    lines += [
        "",
        "![Main Benchmark & Bootstrap CIs](figures/fig1_main_benchmark_ci.png)",
        "",
        "## 3. Multi-Seed Reproducibility & Controlled Engineering Ablations",
        "",
        "### Multi-Seed Stability (2024 Test, Seeds 42 / 1024 / 2025)",
        "",
        "| Model | Seeds | Test MAE (mean ± std) | Test RMSE (mean ± std) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k, v in multiseed.items():
        lines.append(f"| `{k}` | {v['n_seeds']} | {v['mae_mean']:.3f} ± {v['mae_std']:.3f} | {v['rmse_mean']:.3f} ± {v['rmse_std']:.3f} |")

    lines += [
        "",
        "### Loss Function Trade-Off (2024 Test)",
        "",
        "| Run | Test MAE (min) | Test RMSE (min) | P90 Abs Err | F1 (>15m) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for k, tm in loss_ablation.items():
        lines.append(f"| `{k}` | {tm['mae']:.3f} | {tm['rmse']:.3f} | {tm['p90_abs_err']:.2f} | {tm['f1_delay_gt15']:.3f} |")

    if m30:
        lines += [
            "",
            "### Temporal Resolution Ablation: 60-min (K=6) vs. 30-min (K=12)",
            "",
            "| Model | 60m MAE | 30m MAE | Δ MAE (30m − 60m) | 60m RMSE | 30m RMSE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k in ["full", "flat_cell", "no_graph", "mlp", "catboost_mae"]:
            if k in m30 and k in main_metrics:
                t60 = main_metrics[k]["test_metrics"]
                t30 = m30[k]["test_metrics"]
                lines.append(
                    f"| `{k}` | {t60['mae']:.3f} | {t30['mae']:.3f} | {t30['mae']-t60['mae']:+.3f} | {t60['rmse']:.3f} | {t30['rmse']:.3f} |"
                )

    if m_ow or m_aw:
        lines += [
            "",
            "### Weather Causality Ablation (2024 Test)",
            "",
            "| Weather Mode | Full MAE | Full RMSE | CatBoost MAE | CatBoost RMSE |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for mode_k in ["none", "origin_only", "all"]:
            if mode_k in weather_ablation:
                f_m = weather_ablation[mode_k].get("full", {})
                c_m = weather_ablation[mode_k].get("catboost_mae", {})
                lines.append(
                    f"| `{mode_k}` | {f_m.get('mae', float('nan')):.3f} | {f_m.get('rmse', float('nan')):.3f} | "
                    f"{c_m.get('mae', float('nan')):.3f} | {c_m.get('rmse', float('nan')):.3f} |"
                )

    lines += [
        "",
        "![Design Ablations](figures/fig5_design_ablations.png)",
        "",
        "## 4. Stratified 2024 Diagnostics & Real-World Disruption Case Studies",
        "",
        "### Stratified 2024 Test MAE Breakdown (minutes)",
        "",
        "| Slice | Flights | `full` | `airport_only` | `flat_cell` | `stpn_airport` | `no_graph` | `catboost_mae` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sec, bkeys in [
        ("severity", ["Early/On-time (<=0m)", "Minor (1-15m)", "Moderate (15-60m)", "Severe (>60m)"]),
        ("route_sparsity", ["Unseen in 2022", "Sparse (1-99)", "Medium (100-999)", "Dense (>=1000)"]),
        ("airport_tier", ["Top-15 Hubs", "Medium Hubs", "Regional Spokes", "Cold-Start Cell"]),
    ]:
        for bk in bkeys:
            cnt = subgroups["bucket_counts"][sec].get(bk, 0)
            vals = [
                f"{subgroups[sec].get(m, {}).get(bk, {}).get('mae', float('nan')):.2f}"
                for m in ["full", "airport_only", "flat_cell", "stpn_airport", "no_graph", "catboost_mae"]
            ]
            lines.append(f"| {bk} | {cnt:,} | **{vals[0]}** | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} | {vals[5]} |")

    lines += [
        "",
        f"- **Case Study 1 — July 19–23, 2024 CrowdStrike Airline Meltdown (Delta):** "
        f"{crowdstrike['dl_flights']:,} Delta flights averaged **+{crowdstrike['dl_mean_delay']:.1f} min** delay vs. **+{crowdstrike['other_mean_delay']:.1f} min** for all other carriers. "
        f"`full` achieved **{crowdstrike['dl_peak_metrics']['full']['mae']:.2f}m MAE** on Delta vs. "
        f"`stpn_airport` ({crowdstrike['dl_peak_metrics'].get('stpn_airport', {}).get('mae', float('nan')):.2f}m) and "
        f"`airport_only` ({crowdstrike['dl_peak_metrics'].get('airport_only', {}).get('mae', float('nan')):.2f}m). "
        f"Mean Delta gates shifted to `g_air={crowdstrike['dl_peak_g_air']:.4f}`, `g_apt={crowdstrike['dl_peak_g_apt']:.4f}`.",
        f"- **Case Study 2 — Regional Airport Storm ({storm['airport']} on {storm['date_str']}):** "
        f"{storm['flights']:,} departures averaged **+{storm['mean_delay']:.1f} min** across {storm['num_carriers']} carriers. "
        f"`full` achieved **{storm['storm_metrics']['full']['mae']:.2f}m MAE**, with gates `g_apt={storm['storm_g_apt']:.4f}`, `g_air={storm['storm_g_air']:.4f}` "
        f"(vs. normal baseline `g_apt={storm['normal_g_apt']:.4f}`, `g_air={storm['normal_g_air']:.4f}`).",
        "",
        "![Subgroup Stratified Analysis](figures/fig2_subgroup_stratified.png)",
        "",
        "![Monthly 2024 Stability](figures/fig3_monthly_stability_2024.png)",
        "",
        "![CrowdStrike vs Regional Storm Gates](figures/fig4_crowdstrike_vs_storm_gates.png)",
        "",
    ]
    (ROOT / "reports/final_results_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("[analyze] Done! Wrote reports/defense_analysis.json, reports/final_results_summary.md, and 5 figures.", flush=True)


if __name__ == "__main__":
    main()
