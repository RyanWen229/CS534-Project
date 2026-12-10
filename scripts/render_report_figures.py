#!/usr/bin/env python3
"""Render publication-grade unified subplot figures for final_report.tex from committed JSON/TeX data.

All figures are calibrated to single-column full textwidth (6.9 in on letterpaper with 0.8 in margins)
using figsize width ~8.5 in and 10.5-12 pt fonts so rendered text in the PDF is ~8.5-10 pt with
zero nested subfigure wrappers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.26,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

PALETTE = {
    "full": "#1b6ca8",
    "airport_only": "#2a9d8f",
    "airline_only": "#e76f51",
    "flat_cell": "#8d5b4c",
    "rewired_graph": "#6c757d",
    "no_graph": "#f4a261",
    "stpn_airport": "#9b5de5",
    "dst_gat_flight_adapter": "#7b2cbf",
    "lstm_flight_adapter": "#9d4edd",
    "stpn_flight_adapter": "#b56576",
    "mlp": "#577590",
    "catboost_mae": "#d62828",
    "catboost_rmse": "#bc4749",
    "aeolus_chain_adapter": "#8d99ae",
    "sgdan_flightnumber_adapter": "#6d597a",
    "rf_matched_hist": "#c17c74",
    "constant_median": "#adb5bd",
    "constant_mean": "#ced4da",
}

SHORT_LABELS = {
    "full": "HierDualFlightNet (Full)",
    "airport_only": "Airport-Only (G_apt)",
    "rewired_graph": "Rewired Graph Control",
    "flat_cell": "Flat Cell Clique GNN",
    "airline_only": "Airline-Only (G_flow)",
    "no_graph": "No-Graph Cell GRU",
    "stpn_airport": "Airport STPN (GAT)",
    "dst_gat_flight_adapter": "DST-GAT Adapter",
    "lstm_flight_adapter": "Airport LSTM Adapter",
    "mlp": "Tabular MLP + Hist",
    "catboost_mae": "CatBoost (MAE)",
    "stpn_flight_adapter": "STPN Paper Adapter",
    "aeolus_chain_adapter": "Aeolus Chain LSTM",
    "sgdan_flightnumber_adapter": "SGDAN Flight-Graph",
    "constant_median": "Constant Median",
    "catboost_rmse": "CatBoost (RMSE)",
    "rf_matched_hist": "Random Forest + Hist",
    "constant_mean": "Constant Mean",
}

BAR_LABELS = {
    "full": "Full (Ours)",
    "airport_only": "Airport-Only",
    "airline_only": "Airline-Only",
    "flat_cell": "Flat Cell",
    "stpn_airport": "Airport STPN",
    "no_graph": "Cell GRU",
    "mlp": "Tabular MLP",
    "catboost_mae": "CatBoost",
    "constant_median": "Const. Med.",
}


def load_extra_from_tex(tex_path: Path, main_metrics: dict, paired_cis: dict) -> None:
    """Supplement defense_analysis.json with external adapters & RF from final_report_measurements.tex."""
    if not tex_path.exists():
        return
    raw = tex_path.read_text(encoding="utf-8")
    defs = dict(re.findall(r"\\csname report@([a-zA-Z0-9_]+)\\endcsname\{([^}]*)\}", raw))
    extras = [
        "dst_gat_flight_adapter",
        "lstm_flight_adapter",
        "stpn_flight_adapter",
        "aeolus_chain_adapter",
        "sgdan_flightnumber_adapter",
        "rf_matched_hist",
    ]
    for m in extras:
        mae_k = f"{m}_test_mae"
        ci_k = f"{m}_ci"
        if mae_k in defs and m not in main_metrics:
            main_metrics[m] = {
                "test_metrics": {
                    "mae": float(defs[mae_k]),
                    "rmse": float(defs.get(f"{m}_test_rmse", "nan")),
                    "f1_delay_gt15": float(defs.get(f"{m}_test_f1_delay_gt15", "nan")),
                }
            }
        if ci_k in defs and m not in paired_cis:
            nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", defs[ci_k])]
            if len(nums) == 3:
                paired_cis[m] = {"delta_mae": nums}


def render_fig1_main_benchmark(main_metrics: dict, paired_cis: dict, fig_path: Path) -> None:
    selected = [
        "full",
        "airport_only",
        "rewired_graph",
        "flat_cell",
        "airline_only",
        "no_graph",
        "stpn_airport",
        "dst_gat_flight_adapter",
        "mlp",
        "catboost_mae",
        "aeolus_chain_adapter",
        "sgdan_flightnumber_adapter",
        "constant_median",
        "rf_matched_hist",
    ]
    present = [m for m in selected if m in main_metrics]
    present.sort(key=lambda m: main_metrics[m]["test_metrics"]["mae"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.8, 3.00), sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08},
    )

    y_pos = np.arange(len(present))
    maes = [main_metrics[m]["test_metrics"]["mae"] for m in present]
    colors = [PALETTE.get(m, "#4c72b0") for m in present]
    ylabels = [SHORT_LABELS.get(m, m) for m in present]

    # (a) Zoomed MAE horizontal bars for clear visual separation
    x_min = 20.5
    bars = ax1.barh(
        y_pos, [v - x_min for v in maes], left=x_min, height=0.68,
        color=colors, edgecolor="black", linewidth=0.55, alpha=0.93,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels, fontsize=9.6)
    for tick_lbl, m in zip(ax1.get_yticklabels(), present):
        if m == "full":
            tick_lbl.set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(x_min, max(maes) + 1.15)
    ax1.set_xlabel("2024 Test MAE (min, lower is better)")
    ax1.set_title("(a) 2024 Held-Out Test MAE")
    for bar, mae, m in zip(bars, maes, present):
        ax1.text(
            mae + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{mae:.2f}",
            va="center", ha="left", fontsize=9.2,
            fontweight="bold" if m == "full" else "normal",
        )

    # (b) Paired Weekly Block-Bootstrap 95% CIs (shared y-axis)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.1, alpha=0.85)
    all_lo = []
    for yi, m in enumerate(present):
        if m == "full":
            ax2.plot(0.0, yi, "D", color="#1b6ca8", markersize=6.0, zorder=5)
            ax2.text(-0.08, yi, "Ref.", ha="right", va="center", fontsize=9.0, fontweight="bold", color="#1b6ca8")
            continue
        if m not in paired_cis:
            continue
        mean_v, lo_v, hi_v = paired_cis[m]["delta_mae"]
        all_lo.append(lo_v)
        ax2.errorbar(
            mean_v, yi, xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
            fmt="o", markersize=5.2, color="#1b6ca8", ecolor="#222222",
            elinewidth=1.4, capsize=3.0, zorder=4,
        )
        # Place label cleanly to the left of the lower CI bound
        ax2.text(
            lo_v - 0.07, yi, f"{mean_v:+.2f}",
            ha="right", va="center", fontsize=8.9, color="#1b6ca8", fontweight="bold",
        )

    min_x = min(all_lo) - 0.72 if all_lo else -3.8
    ax2.set_xlim(min_x, 0.25)
    ax2.set_xlabel("ΔMAE = Full − Model (min)")
    ax2.set_title("(b) Paired Weekly Bootstrap 95% CI")
    ax2.tick_params(axis="y", left=False)

    fig.savefig(fig_path)
    plt.close(fig)


def render_fig5_design_ablations(design_data: dict, monthly: dict, fig_path: Path) -> None:
    """2x2 unified subplot grid covering Section 5.3: Loss Trade-Off, Bin Resolution, Weather, and 2024 Monthly MAE."""
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 4.12), gridspec_kw={"hspace": 0.52, "wspace": 0.24})

    # (a) Loss Function Trade-Off (MAE vs. RMSE)
    ax = axes[0, 0]
    losses = design_data.get("loss_ablation", {})
    pts = [
        ("full", "Full (Huber)", "#1b6ca8", "o", (-2, -13), "left"),
        ("full_l1", "Full (L1)", "#2a9d8f", "s", (8, 4), "left"),
        ("full_mse", "Full (MSE)", "#e76f51", "^", (0, 8), "center"),
        ("catboost_mae", "CatBoost (MAE)", "#d62828", "D", (0, -15), "center"),
        ("catboost_rmse", "CatBoost (RMSE)", "#bc4749", "v", (4, 10), "right"),
    ]
    for key, lbl, col, mk, (dx, dy), ha in pts:
        if key in losses:
            tm = losses[key]
            ax.scatter(tm["mae"], tm["rmse"], s=72, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=5)
            ax.annotate(lbl, (tm["mae"], tm["rmse"]), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8.8, fontweight="bold" if key == "full" else "normal")
    ax.set_xlim(21.45, 24.45)
    ax.set_ylim(54.40, 58.35)
    ax.set_xlabel("Test MAE (min)")
    ax.set_ylabel("Test RMSE (min)")
    ax.set_title("(a) Loss Trade-Off (MAE vs. RMSE)")

    # (b) Temporal Bin Granularity (60m vs 30m)
    ax = axes[0, 1]
    res = design_data.get("temporal_resolution", {})
    m_keys = [m for m in ["full", "flat_cell", "no_graph", "mlp", "catboost_mae"] if m in res.get("60m", {}) and m in res.get("30m", {})]
    xc = np.arange(len(m_keys))
    w = 0.36
    v60 = [res["60m"][m]["mae"] for m in m_keys]
    v30 = [res["30m"][m]["mae"] for m in m_keys]
    b60 = ax.bar(xc - w / 2, v60, width=w, color="#6c757d", edgecolor="black", linewidth=0.5, label="60-min (K=6)")
    b30 = ax.bar(xc + w / 2, v30, width=w, color="#1b6ca8", edgecolor="black", linewidth=0.5, label="30-min (K=12)")
    for b, v in zip(b60, v60):
        ax.text(b.get_x() + b.get_width() / 2 - 0.10, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    for b, v in zip(b30, v30):
        ax.text(b.get_x() + b.get_width() / 2 + 0.10, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xc)
    ax.set_xticklabels([BAR_LABELS.get(m, m) for m in m_keys], rotation=18, ha="right", fontsize=8.9)
    ax.set_ylim(21.1, 23.45)
    ax.set_ylabel("Test MAE (min)")
    ax.set_title("(b) Temporal Bin Resolution (60m vs. 30m)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.8)

    # (c) Weather Causality Ablation
    ax = axes[1, 0]
    wx = design_data.get("weather_ablation", {})
    w_modes = [k for k in ["none", "origin_only", "all"] if k in wx]
    w_short = {"none": "No Weather\n(Strict Cutoff)", "origin_only": "Origin Weather\nOnly", "all": "Origin + Dest\nWeather"}
    xd = np.arange(len(w_modes))
    w = 0.34
    vf = [wx[k].get("full", {}).get("mae", np.nan) for k in w_modes]
    vc = [wx[k].get("catboost_mae", {}).get("mae", np.nan) for k in w_modes]
    bf = ax.bar(xd - w / 2, vf, width=w, color="#1b6ca8", edgecolor="black", linewidth=0.5, label="Full (Ours)")
    bc = ax.bar(xd + w / 2, vc, width=w, color="#d62828", edgecolor="black", linewidth=0.5, label="CatBoost (MAE)")
    for b, v in list(zip(bf, vf)) + list(zip(bc, vc)):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([w_short[k] for k in w_modes], fontsize=9.0)
    ax.set_ylim(21.1, 23.65)
    ax.set_ylabel("Test MAE (min)")
    ax.set_title("(c) Weather Feature Ablation")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.7, columnspacing=0.9, handletextpad=0.4)

    # (d) 2024 Monthly MAE Stability
    ax = axes[1, 1]
    m_list = [m for m in ["full", "flat_cell", "stpn_airport", "no_graph", "catboost_mae", "constant_median"] if m in monthly]
    months = list(range(1, 13))
    m_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    short_m = {
        "full": "Full",
        "flat_cell": "Flat Cell",
        "stpn_airport": "STPN",
        "no_graph": "Cell GRU",
        "catboost_mae": "CatBoost",
        "constant_median": "Median",
    }
    for m in m_list:
        maes = [monthly[m].get(str(mo), {}).get("mae", np.nan) for mo in months]
        lw = 2.2 if m == "full" else (1.3 if m == "constant_median" else 1.5)
        ls = "--" if m == "constant_median" else "-"
        mk = "o" if m == "full" else "s"
        ms = 4.0 if m == "full" else 3.2
        ax.plot(months, maes, label=short_m.get(m, m), color=PALETTE.get(m, "#333"), linewidth=lw, linestyle=ls, marker=mk, markersize=ms)
    ax.axvspan(2.62, 3.38, color="#ffe5d9", alpha=0.65)
    ax.text(3.0, 29.8, "Mar\nabsent", ha="center", va="top", fontsize=8.1, color="#9d0208", fontweight="bold")
    ax.set_xticks(months)
    ax.set_xticklabels(m_labels, rotation=20, ha="right", fontsize=8.7)
    ax.set_ylim(15.5, 36.8)
    ax.set_ylabel("Monthly MAE (min)")
    ax.set_title("(d) 2024 Monthly MAE Stability")
    ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=8.1, columnspacing=0.6, handletextpad=0.35, handlelength=1.4)

    fig.savefig(fig_path)
    plt.close(fig)


def render_fig3_monthly(monthly: dict, fig_path: Path) -> None:
    """1x2 unified subplot row for 2024 Monthly MAE and RMSE stability."""
    models = [m for m in ["full", "flat_cell", "stpn_airport", "no_graph", "catboost_mae", "constant_median"] if m in monthly]
    months = list(range(1, 13))
    m_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 2.75), gridspec_kw={"wspace": 0.24})
    for m in models:
        maes = [monthly[m].get(str(mo), {}).get("mae", np.nan) for mo in months]
        rmses = [monthly[m].get(str(mo), {}).get("rmse", np.nan) for mo in months]
        lw = 2.3 if m == "full" else (1.4 if m == "constant_median" else 1.6)
        ls = "--" if m == "constant_median" else "-"
        mk = "o" if m == "full" else "s"
        ms = 4.2 if m == "full" else 3.4
        lbl = SHORT_LABELS.get(m, m)
        ax1.plot(months, maes, label=lbl, color=PALETTE.get(m, "#333"), linewidth=lw, linestyle=ls, marker=mk, markersize=ms)
        ax2.plot(months, rmses, label=lbl, color=PALETTE.get(m, "#333"), linewidth=lw, linestyle=ls, marker=mk, markersize=ms)

    for ax, ylabel, title in [
        (ax1, "Monthly MAE (min)", "(a) 2024 Monthly MAE"),
        (ax2, "Monthly RMSE (min)", "(b) 2024 Monthly RMSE"),
    ]:
        ax.axvspan(2.62, 3.38, color="#ffe5d9", alpha=0.65)
        y_top = ax.get_ylim()[1]
        y_bot = ax.get_ylim()[0]
        ax.text(3.0, y_bot + 0.86 * (y_top - y_bot), "Mar\nabsent", ha="center", va="top", fontsize=8.3, color="#9d0208", fontweight="bold")
        ax.set_xticks(months)
        ax.set_xticklabels(m_labels, rotation=20, ha="right", fontsize=8.8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=9.2)
    fig.savefig(fig_path)
    plt.close(fig)


def render_fig2_subgroups(subgroups: dict, fig_path: Path) -> None:
    """1x3 unified subplot row for stratified 2024 MAE across severity, route volume, and airport tier."""
    models = [m for m in ["full", "airport_only", "flat_cell", "stpn_airport", "no_graph", "catboost_mae"] if m in subgroups["severity"]]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.32), gridspec_kw={"wspace": 0.25})

    short_buckets = {
        "Early/On-time (<=0m)": "≤0",
        "Minor (1-15m)": "(0, 15]",
        "Moderate (15-60m)": "(15, 60]",
        "Severe (>60m)": ">60",
        "Unseen in 2022": "Unseen",
        "Sparse (1-99)": "1–99",
        "Medium (100-999)": "100–999",
        "Dense (>=1000)": "≥1000",
        "Top-15 Hubs": "Top-15",
        "Medium Hubs": "Medium",
        "Regional Spokes": "Spokes",
        "Cold-Start Cell": "Cold cell",
    }

    def _plot_grouped(ax, section_key: str, buckets: List[str], title: str, xlabel: str):
        x = np.arange(len(buckets))
        w = 0.82 / len(models)
        for i, m in enumerate(models):
            vals = [subgroups[section_key][m][b]["mae"] for b in buckets]
            ax.bar(
                x + (i - (len(models) - 1) / 2.0) * w,
                vals, width=w * 0.92,
                label=SHORT_LABELS.get(m, m),
                color=PALETTE.get(m, "#555"),
                edgecolor="black", linewidth=0.35, alpha=0.93,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([short_buckets.get(b, b) for b in buckets], rotation=22, ha="right", fontsize=8.8)
        ax.set_title(title)
        ax.set_xlabel(xlabel, fontsize=9.6)

    _plot_grouped(
        axes[0], "severity",
        ["Early/On-time (<=0m)", "Minor (1-15m)", "Moderate (15-60m)", "Severe (>60m)"],
        "(a) By Delay Severity", "True Arrival Delay (min)",
    )
    axes[0].set_ylabel("2024 Test MAE (min)")

    _plot_grouped(
        axes[1], "route_sparsity",
        ["Unseen in 2022", "Sparse (1-99)", "Medium (100-999)", "Dense (>=1000)"],
        "(b) By Route Volume", "2022 Flights on Route",
    )
    axes[1].set_ylim(19.5, 25.3)

    _plot_grouped(
        axes[2], "airport_tier",
        ["Top-15 Hubs", "Medium Hubs", "Regional Spokes", "Cold-Start Cell"],
        "(c) By Hub Tier & Cold-Start", "Origin Tier / Cell Status",
    )
    axes[2].set_ylim(19.5, 26.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.21), ncol=3, frameon=False, fontsize=9.2)
    fig.savefig(fig_path)
    plt.close(fig)


def render_fig4_case_studies(crowdstrike: dict, storm: dict, fig_path: Path) -> None:
    """2x2 unified subplot grid for CrowdStrike Delta meltdown, DFW storm, and dynamic gate specialization."""
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 4.15), gridspec_kw={"hspace": 0.56, "wspace": 0.25})

    # (a) CrowdStrike Delta Outage MAE
    ax = axes[0, 0]
    cs_models = [m for m in ["full", "airline_only", "airport_only", "flat_cell", "no_graph", "stpn_airport", "catboost_mae"] if m in crowdstrike["dl_peak_metrics"]]
    x = np.arange(len(cs_models))
    vals = [crowdstrike["dl_peak_metrics"][m]["mae"] for m in cs_models]
    bars = ax.bar(x, vals, width=0.66, color=[PALETTE.get(m, "#555") for m in cs_models], edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([BAR_LABELS.get(m, m) for m in cs_models], rotation=22, ha="right", fontsize=8.9)
    ax.set_ylabel("Delta MAE (min)")
    ax.set_ylim(75, max(vals) + 11)
    ax.set_title("(a) CrowdStrike Outage (Delta, Jul 19–23)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # (b) DFW Regional Storm MAE
    ax = axes[0, 1]
    st_models = [m for m in ["full", "airport_only", "airline_only", "flat_cell", "no_graph", "stpn_airport", "catboost_mae"] if m in storm["storm_metrics"]]
    x = np.arange(len(st_models))
    vals = [storm["storm_metrics"][m]["mae"] for m in st_models]
    bars = ax.bar(x, vals, width=0.66, color=[PALETTE.get(m, "#555") for m in st_models], edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([BAR_LABELS.get(m, m) for m in st_models], rotation=22, ha="right", fontsize=8.9)
    ax.set_ylabel(f"{storm['airport']} MAE (min)")
    ax.set_ylim(155, max(vals) + 18)
    ax.set_title(f"(b) Regional Hub Storm ({storm['airport']}, Dec 24)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # (c) Learned Daily Gates During CrowdStrike
    ax = axes[1, 0]
    days = crowdstrike["daily_series"]["dates"]
    x_d = np.arange(len(days))
    ax.plot(x_d, crowdstrike["daily_series"]["dl_g_air"], "o-", color="#d62828", linewidth=2.2, markersize=4.5, label="Delta g_air")
    ax.plot(x_d, crowdstrike["daily_series"]["other_g_air"], "s--", color="#e76f51", linewidth=1.5, markersize=3.8, label="Others g_air")
    ax.plot(x_d, crowdstrike["daily_series"]["dl_g_apt"], "^-", color="#1b6ca8", linewidth=2.0, markersize=4.5, label="Delta g_apt")
    ax.plot(x_d, crowdstrike["daily_series"]["other_g_apt"], "v--", color="#2a9d8f", linewidth=1.5, markersize=3.8, label="Others g_apt")
    peak_idx = [i for i, d in enumerate(days) if "07-19" <= d[5:] <= "07-23"]
    if peak_idx:
        ax.axvspan(min(peak_idx) - 0.35, max(peak_idx) + 0.35, color="#ffd6d6", alpha=0.45)
    ax.set_xticks(x_d[::2])
    ax.set_xticklabels([days[i][5:] for i in x_d[::2]], fontsize=9.1)
    ax.set_ylabel("Mean Gate Weight")
    ax.set_ylim(0.22, 0.62)
    ax.set_title("(c) Daily Gate Activation (Jul 16–26)")
    ax.legend(fontsize=8.3, ncol=2, loc="upper right", frameon=True, facecolor="white", framealpha=0.92, columnspacing=0.8, handletextpad=0.4)

    # (d) Gate Specialization Across Regimes
    ax = axes[1, 1]
    regimes = ["Normal\nBaseline", f"{storm['airport']} Storm\n(Dec 24)", "Delta Outage\n(Jul 19–23)"]
    g_apt_vals = [storm["normal_g_apt"], storm["storm_g_apt"], crowdstrike["dl_peak_g_apt"]]
    g_air_vals = [storm["normal_g_air"], storm["storm_g_air"], crowdstrike["dl_peak_g_air"]]
    xr = np.arange(len(regimes))
    w = 0.37
    b1 = ax.bar(xr - w / 2, g_apt_vals, width=w, color="#1b6ca8", edgecolor="black", linewidth=0.5, label="Airport (g_apt)")
    b2 = ax.bar(xr + w / 2, g_air_vals, width=w, color="#d62828", edgecolor="black", linewidth=0.5, label="Airline (g_air)")
    for i_g, bars_g in enumerate((b1, b2)):
        dx_shift = -0.02 if i_g == 0 else 0.02
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2 + dx_shift, v + 0.009, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=9.1)
    ax.set_ylabel("Mean Gate Weight")
    ax.set_ylim(0.0, 0.64)
    ax.set_title("(d) Gate Shift Across Regimes")
    ax.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False, columnspacing=0.9, handletextpad=0.4)

    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    payload = json.loads((ROOT / "reports/defense_analysis.json").read_text(encoding="utf-8"))
    main_metrics = dict(payload["main_metrics"])
    paired_cis = dict(payload["paired_cis"])
    load_extra_from_tex(ROOT / "reports/final_report_measurements.tex", main_metrics, paired_cis)

    fig_dir = ROOT / "reports/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    render_fig1_main_benchmark(main_metrics, paired_cis, fig_dir / "fig1_main_benchmark_ci.png")
    render_fig2_subgroups(payload["subgroups"], fig_dir / "fig2_subgroup_stratified.png")
    render_fig3_monthly(payload["monthly"], fig_dir / "fig3_monthly_stability_2024.png")
    render_fig4_case_studies(payload["crowdstrike"], payload["storm"], fig_dir / "fig4_crowdstrike_vs_storm_gates.png")
    render_fig5_design_ablations(payload["design"], payload["monthly"], fig_dir / "fig5_design_ablations.png")
    print("[render_report_figures] Regenerated all 5 figures in reports/figures/")


if __name__ == "__main__":
    main()
