# Hierarchical Dual-Graph Spatio-Temporal Networks for Short-Horizon Flight Delay Prediction

**Authors:** Shenghan Wen, Oliver Sun, Zanxu Wang (Emory University, CS 534 Final Project)

Predicting **continuous flight arrival-delay minutes (`ARR_DELAY`) strictly one hour before scheduled departure** ($t^{\text{cut}}_f = t^{\text{dep}}_f - 60\text{ min}$) on the **Aeolus** benchmark (**2022 train / 2023 validation / 2024 held-out test**, 19.34M audited U.S. flights) using a **Hierarchical Dual-Graph Spatio-Temporal Network (`HierDualFlightNet`)**.

- **Final Report:** [`final_report.pdf`](final_report.pdf) (source: [`final_report.tex`](final_report.tex))
- **Dataset:** [Aeolus on Kaggle](https://www.kaggle.com/datasets/flnny123/mfddmulti-modal-flight-delay-dataset)

**Collaboration and AI use.** The three authors collaborated on the project. Individual contributions are listed in Section 7 of the report. AI coding assistants supported literature searches, code scaffolding, and LaTeX formatting. ChatGPT (Codex) also checked report consistency and synchronized the documented training settings with the code.

---

## Problem Overview

When predicting arrival delay **one hour before scheduled departure**, delays build up through two distinct operational mechanisms:

1. **Airport-level congestion:** Bad weather or runway bottlenecks at a hub (such as Dallas `DFW` or Atlanta `ATL`) slow down *all* carriers operating there and ripple to nearby or route-connected airports.
2. **Airline-level disruption propagation:** Late incoming aircraft, crew rotations, or carrier-wide IT outages (such as the **July 2024 CrowdStrike Delta meltdown**) spread delays across *one airline's* network even when an airport is clear for other carriers.

Existing tabular models treat flights independently, sequence models lack live airport context, airport-only GNNs average all carriers into a single airport node, and flat cell cliques blur hierarchy with $5.85\times$ denser edges. **`HierDualFlightNet`** models 1,794 **`(carrier, airport)` cells**, pools them bottom-up into 316 **Airport supernodes** and 17 **Airline supernodes**, passes messages over two sparse domain graphs, and combines projected airport and airline contexts ($\mathbf{u}^{\text{apt}}_{c,a}, \mathbf{u}^{\text{air}}_{c,a}$) through a standalone **Gated Fusion Unit** alongside direct supernode skip connections to the flight readout:

- **Airport Branch ($\mathcal{G}_{\text{apt}}$, 6,853 edges):** Captures leave-one-out same-airport peer carriers ($\mathbf{s}^{-c}_a$) plus multi-airport route and geographic proximity ($\le 400\text{ km}$) propagation ($\tilde{\mathbf{s}}_a$).
- **Airline Branch ($\mathcal{G}_{\text{flow}}$, 7,752 edges):** Captures carrier-wide summary state ($\mathbf{s}_c$) plus directed upstream inbound carrier flows $(c, a') \to (c, a)$ across cells ($\mathbf{m}^{\text{flow}}_{c,a}$).

### Key Empirical Findings (6.28 Million Held-Out 2024 Flights)

- **Best across the 18-model cross-year benchmark:** `HierDualFlightNet (full)` achieves **`21.750 min`** 2024 Test MAE (`21.752 ± 0.007 min` across 3 seeds), outperforming Random Forest (`24.821m`), CatBoost (`22.910m`), Tabular MLP (`22.359m`), five adapted paper baselines (`22.314–23.660m`), and every controlled graph ablation with all 95% paired weekly block-bootstrap confidence intervals strictly below zero.
- **5.85× sparser and 2.38× more memory-efficient than flat cell cliques:** Beats `flat_cell` (85,480 clique edges) by `-0.122m` MAE using **14,605 total edges** and **2.38× less peak GPU memory** (`1,242 MiB` vs. `2,958 MiB`), and beats a degree-preserving `rewired_graph` control (`182,500` identical parameters) by `-0.088m`.
- **Tail-risk and carrier-outage gains explain the dual-graph trade-off:** About 63.8% of 2024 flights arrive early or on time ($\le 0\text{ min}$), compressing full-year MAE differences between `full` and `airport_only` (`-0.032m`). On **severe delays ($>60\text{ min}$)**, `full` reduces MAE by **0.78m** over `airport_only`, **1.88m** over `flat_cell`, **3.66m** over `stpn_airport`, and **15.58m** over `catboost_mae`.
- **Zero-retraining adaptation to 2024 disruptions:** Without retraining on 2024 data, `full` automatically shifts Delta's mean airline gate from `0.275` to `0.415` during the **July 19–23, 2024 CrowdStrike Delta outage**, cutting Delta MAE by **1.29m** over `airport_only` (`92.47m` vs. `93.76m`) and **18.54m** over `stpn_airport` (`111.01m`). During the **Dec 24, 2024 DFW regional storm**, the mean airport gate rises from `0.266` to `0.395`.

---

## Completed Cross-Year Benchmark Results (2022 → 2023 → 2024)

Machine-readable metrics, CIs, supplemental ablations, and standardized runtime benchmarks are tracked in [`reports/final_report_measurements.tex`](reports/final_report_measurements.tex), [`reports/final_report_experiments.csv`](reports/final_report_experiments.csv), [`reports/runtime_benchmark_table6.json`](reports/runtime_benchmark_table6.json), [`reports/defense_analysis.json`](reports/defense_analysis.json), and [`reports/cross_year_data_audit.json`](reports/cross_year_data_audit.json).

### Audited Dataset Scope (OpenFlights IANA-UTC + Clock Audit)
- **Train (2022):** `6,413,036` flights (`380` clock/DST anomalies removed; `17` carriers, `316` airports, `1,794` active carrier-airport cells with $\ge 50$ training flights).
- **Validation (2023):** `6,645,020` flights (`441` anomalies removed; `21,644` cold-start origin flights handled via Airport Supernode fallback).
- **Held-Out Test (2024):** `6,284,670` flights across 11 available months (**March 2024 is absent in upstream Aeolus**; `170` anomalies removed; `36,177` cold-start origin flights; unclipped test targets).
- **Strict Cutoff Causality:** Only events observed at or before $t^{\text{cut}}_f = t^{\text{dep}}_f - 60\text{ min}$ enter historical bins. Upstream weather fields are excluded from the primary benchmark and tested separately in Figure 5(c).

### Main 2024 Held-Out Test Benchmark (60-Min Bins, 60-Min Cutoff)

| Group / Model | Params | Val MAE (2023) | Test MAE (2024) | RMSE | P90 Err | F1 (`>15m`) | ΔMAE vs. `full` [95% Weekly CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Group A: Constant & Schedule-Only Sequence / Flight-Graph** | | | | | | | |
| Constant Mean | 1 | 26.242 | 27.140 | 57.665 | 42.92 | 0.000 | `-5.390 [-5.669, -5.088]` |
| Constant Median | 1 | 23.028 | 23.828 | 58.922 | 48.00 | 0.000 | `-2.088 [-2.446, -1.814]` |
| `sgdan_flightnumber_adapter` | 25,837 | 22.680 | 23.660 | 58.122 | 46.11 | 0.111 | `-1.917 [-2.182, -1.674]` |
| `aeolus_chain_adapter` | 19,849 | 22.544 | 23.554 | 58.235 | 45.67 | 0.008 | `-1.812 [-2.094, -1.592]` |
| **Group B: Tabular Models with Matched Causal History** | | | | | | | |
| `rf_matched_hist` (Random Forest) | N/A | 24.038 | 24.821 | 55.637 | 42.77 | 0.400 | `-3.071 [-3.199, -2.946]` |
| `catboost_rmse` | N/A | 23.339 | 24.091 | 54.936 | 43.94 | 0.429 | `-2.342 [-2.510, -2.190]` |
| `catboost_mae` | N/A | 22.062 | 22.910 | 57.952 | 45.61 | 0.016 | `-1.166 [-1.410, -0.971]` |
| `mlp` (Tabular MLP + Hist) | 46,641 | 21.567 | 22.359 | 56.397 | 44.08 | 0.267 | `-0.609 [-0.685, -0.537]` |
| **Group C: Airport-Level Temporal & Spatio-Temporal GNNs** | | | | | | | |
| `stpn_flight_adapter` | 129,117 | 22.332 | 23.239 | 57.739 | 45.22 | 0.105 | `-1.493 [-1.678, -1.335]` |
| `lstm_flight_adapter` | 596,285 | 21.507 | 22.328 | 56.218 | 43.67 | 0.283 | `-0.582 [-0.728, -0.489]` |
| `dst_gat_flight_adapter` | 106,265 | 21.470 | 22.314 | 56.101 | 43.67 | 0.302 | `-0.570 [-0.757, -0.461]` |
| `stpn_airport` (Project STPN) | 81,073 | 21.359 | 22.169 | 56.151 | 44.24 | 0.288 | `-0.424 [-0.579, -0.329]` |
| **Group D: Carrier-Airport Cell & Hierarchical Dual-Graph** | | | | | | | |
| `no_graph` (Cell GRU) | 115,426 | 21.340 | 22.104 | 56.003 | 43.62 | 0.291 | `-0.354 [-0.396, -0.313]` |
| `airline_only` ($\mathcal{G}_{\text{flow}}$) | 149,027 | 21.204 | 21.978 | 55.860 | 43.50 | 0.296 | `-0.228 [-0.258, -0.198]` |
| `flat_cell` (Flat Clique GNN) | 152,994 | 21.120 | 21.872 | 55.723 | 43.28 | 0.304 | `-0.122 [-0.142, -0.101]` |
| `rewired_graph` (Topology control) | 182,500 | 21.079 | 21.838 | 55.621 | 43.14 | 0.313 | `-0.088 [-0.104, -0.071]` |
| `airport_only` ($\mathcal{G}_{\text{apt}}$) | 149,027 | 21.010 | 21.781 | 55.548 | 43.14 | 0.323 | `-0.032 [-0.046, -0.021]` |
| **`full` (`HierDualFlightNet`)** | **182,500** | **20.985** | **21.750** | **55.411** | **42.82** | **0.330** | **Reference** |

> **Multi-Seed Stability (Seeds 42, 1024, 2025):** `full` (`21.752 ± 0.007`), `airport_only` (`21.793 ± 0.013`), `rewired_graph` (`21.841 ± 0.007`), `flat_cell` (`21.873 ± 0.005`), `airline_only` (`21.987 ± 0.008`), `no_graph` (`22.108 ± 0.004`).

---

## Result Figures Guide

### Figure 1: Main Benchmark & Paired Weekly Block-Bootstrap 95% CIs
![Main Benchmark & Bootstrap CIs](reports/figures/fig1_main_benchmark_ci.png)

- **(a) 2024 Held-Out Test MAE:** Horizontal bar comparison across representative models from all four families (6.28M test flights, 60-minute cutoff).
- **(b) Paired Weekly Bootstrap 95% CI:** Mean paired difference ($\text{MAE}_{\text{full}} - \text{MAE}_{\text{model}}$) across 500 weekly block-bootstrap resamples; every interval lies strictly below zero.

### Figure 2: Stratified 2024 Error Breakdown
![Subgroup Stratified Analysis](reports/figures/fig2_subgroup_stratified.png)

- **(a) By Delay Severity:** On early/on-time flights ($\le 0\text{m}$), all models sit near ~9.4–9.8m; on moderate (15–60m) and severe ($>60\text{m}$) delays, `full` leads every baseline (`132.50m` vs. `133.28m` for `airport_only`, `136.16m` for `stpn_airport`, and `148.08m` for `catboost_mae`).
- **(b) By Route Volume:** `full` leads on sparse (`1–99`) and dense ($\ge 1000$) routes, while `airport_only` and `full` tie closely on routes unseen in 2022.
- **(c) By Hub Tier & Cold-Start:** Airport supernode fallback keeps cold-start cell error (`24.81m`) lower than `flat_cell` (`25.04m`), `no_graph` (`25.22m`), and `catboost_mae` (`25.48m`).

### Figure 3: Monthly 2024 Stability
![Monthly 2024 Stability](reports/figures/fig3_monthly_stability_2024.png)

- **(a) Monthly MAE & (b) Monthly RMSE:** `HierDualFlightNet (Full)` maintains the lowest error across all 11 available months of 2024 (March 2024 is absent in upstream Aeolus), with larger margins in peak disruption months (January, May, July, December).

### Figure 4: Real-World Disruptions & Dynamic Gate Specialization
![CrowdStrike vs Regional Storm Gates](reports/figures/fig4_crowdstrike_vs_storm_gates.png)

- **(a) CrowdStrike Outage (Delta, Jul 19–23):** Delta averaged `+120.8m` arrival delay vs. `+32.0m` for other carriers. `full` (`92.47m`) beats `airport_only` (`93.76m`), `stpn_airport` (`111.01m`), and `catboost_mae` (`120.5m`).
- **(b) Regional Hub Storm (DFW, Dec 24):** Across 463 DFW departures spanning 8 carriers (`+242.2m` average delay), `full` reaches `187.05m` MAE vs. `203.8m` for `stpn_airport` and `240.9m` for `catboost_mae`.
- **(c) Daily Gate Activation (Jul 16–26):** Delta's mean airline gate $g_{\text{air}}$ surges automatically during July 19–23 while its airport gate $g_{\text{apt}}$ stays near baseline.
- **(d) Gate Shift Across Regimes:** Summarizes mean origin-cell gate shifts across normal operations (`0.266 / 0.275`), the DFW regional storm (`0.395 / 0.419`), and the Delta CrowdStrike outage (`0.249 / 0.415`).

### Figure 5: Sensitivity Checks & Temporal Stability
![Design Ablations](reports/figures/fig5_design_ablations.png)

- **(a) Loss Trade-Off (MAE vs. RMSE):** `full` trained with Huber, L1 (`21.712m` MAE), or MSE (`54.698m` RMSE) dominates `catboost_mae` and `catboost_rmse` under matched objectives.
- **(b) Temporal Bin Resolution (60m vs. 30m):** Finer 30-min bins ($K=12$, 6h lookback) lower `full` MAE from `21.750m` to `21.613m` while preserving the exact model ranking.
- **(c) Weather Feature Ablation:** Adding `origin_only` or `all` weather fields produces negligible MAE change (`21.84m` and `21.75m` vs. `21.75m`), showing recent observed flight history already captures short-horizon local weather impact.
- **(d) 2024 Monthly MAE Stability:** Compact view of full-year monthly ranking consistency across 2024.

---

## Standardized Single-GPU Runtime & Memory Benchmark

Measured on a single NVIDIA GeForce RTX 4090 Laptop GPU (16 GB VRAM, PyTorch 2.14, CUDA 12.6, AMP FP16; median over 3 epochs/passes on 6.41M train and 6.28M test flights via `scripts/benchmark_runtime_table6.py`):

| Model | Params | Train (`s/epoch`) | Infer (`ms / 10k flights`) | Peak GPU (`MiB`) |
| :--- | ---: | ---: | ---: | ---: |
| `catboost_mae` (1,000 depth-8 GPU trees) | N/A | 214.8 (total fit) | 6.2 | N/A |
| `mlp` | 46,641 | 10.0 | 3.9 | 104 |
| `stpn_airport` | 81,073 | 30.7 | 29.4 | 324 |
| `dst_gat_flight_adapter` | 106,265 | 34.0 | 33.8 | 2,798 |
| `sgdan_flightnumber_adapter` | 25,837 | 359.7 | 242.7 | 200 |
| `flat_cell` ($B=24$ matched) | 152,994 | 41.9 | 35.1 | 2,958 |
| `airport_only` ($B=24$ matched) | 149,027 | 44.2 | 34.4 | 1,241 |
| **`full` (`HierDualFlightNet`, $B=24$)** | **182,500** | **56.6** | **38.4** | **1,242** |

---

## Architecture Overview

`HierDualFlightNet` couples carrier-airport cell dynamics with explicit airport and airline supernodes:

1. **Shared Cell Temporal Encoder ($\mathbf{z}_{c,a}(b) \in \mathbb{R}^{64}$):** Encodes $K$ completed UTC lookback bins of 12 cutoff-safe features (arrival/departure delay stats, traffic counts, active overdue departures, and 3 binary observation masks) plus learned carrier and airport embeddings via a shared GRU and temporal attention across 1,794 cells.
2. **Bottom-Up Supernode Pooling ($\mathbf{s}_a(b), \mathbf{s}_c(b)$) & LOO Peers ($\mathbf{s}^{-c}_a(b)$):** Pools active cells into 316 Airport supernodes and 17 Airline supernodes using traffic- and attention-weighted pooling with activity masks, plus exact leave-one-out same-airport peer averages.
3. **Dual-Graph Message Passing:**
   - **Graph 1, Airport Neighbor Graph ($\mathcal{G}_{\text{apt}}$, 6,853 edges):** 4-head edge-aware GATv2 over 316 airports (top-15 inbound routes + Haversine neighbors within 400 km) $\to \tilde{\mathbf{s}}_a(b)$.
   - **Graph 2, Airline Flow Graph ($\mathcal{G}_{\text{flow}}$, 7,752 edges):** 4-head edge-aware GATv2 directly over 1,794 carrier-airport cells along each airline's top-12 inbound routes $(c,a') \to (c,a)$ $\to \mathbf{m}^{\text{flow}}_{c,a}(b)$.
4. **Standalone Gated Fusion Unit & Direct Flight Readout:** Projects airport context $\mathbf{u}^{\text{apt}}_{c,a} = \text{Proj}_{\text{apt}}([\mathbf{s}^{-c}_a, \tilde{\mathbf{s}}_a])$ and airline context $\mathbf{u}^{\text{air}}_{c,a} = \text{Proj}_{\text{air}}([\mathbf{m}^{\text{flow}}_{c,a}, \mathbf{s}_c])$, fuses them with $\mathbf{z}_{c,a}$ via element-wise sigmoid gates ($\mathbf{g}^{\text{apt}}_{c,a}, \mathbf{g}^{\text{air}}_{c,a}$) to obtain $\mathbf{h}_{c,a}(b)$, and concatenates $[\mathbf{h}_{c,o}, \mathbf{h}_{c,d}, \tilde{\mathbf{s}}_o, \tilde{\mathbf{s}}_d, \mathbf{s}_c, \phi(T_f)] \in \mathbb{R}^{384}$ into a 3-layer readout MLP to predict `ARR_DELAY` (with Airport Supernode fallback for unseen cold-start cells).

See [`docs/methodology.md`](docs/methodology.md) for equations, [`docs/aeolus_dataset_guide.md`](docs/aeolus_dataset_guide.md) for the schema/leakage audit, and [`docs/paper_baselines.md`](docs/paper_baselines.md) for external paper baseline adapter details.

---

## Reproducing the Benchmark, Ablations, and Figures

### 1. Environment Setup & Unit Tests
```bash
pip install -r requirements.txt tzdata pytest matplotlib
PYTHONPATH=src pytest tests/ -v
```

### 2. Download Audited 2022–2024 Aeolus CSVs & Build 60-Min Caches
```bash
python scripts/download_aeolus_raw.py --out-dir data/raw

PYTHONPATH=src python scripts/prepare_aeolus.py \
    --config configs/default.yaml \
    --raw-dir data/raw \
    --output-dir data/processed_60m
```

### 3. Primary Cross-Year Benchmark, Design Ablations & Multi-Seed Runs
Neural models default to up to **15 epochs** with early stopping (**patience 4**) on 2023 validation MAE (`configs/default.yaml`):
```bash
# Core 12 models + 3 design ablations (full_no_mask, full_l1, full_mse)
PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m \
    --save-dir runs/cross_year_60m \
    --suite main+design \
    --epochs 15 --patience 4

# Multi-seed stability replications (seeds 1024 & 2025)
PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m \
    --save-dir runs/cross_year_60m \
    --suite multiseed \
    --epochs 15 --patience 4
```

### 4. Temporal Granularity (30-Min), Weather, Component & Window Sweeps
```bash
# Build 30-min and weather caches reusing frozen 2022 vocab & graphs
PYTHONPATH=src python scripts/prepare_ablations_fast.py \
    --raw-dir data/raw \
    --ref-60m-dir data/processed_60m \
    --variants 30m orig_weather all_weather

PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_30m --save-dir runs/ablation_30m \
    --suite compact --epochs 15 --patience 4

PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m_orig_weather --save-dir runs/ablation_orig_weather \
    --suite compact --only full catboost_mae --epochs 15 --patience 4

PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m_all_weather --save-dir runs/ablation_all_weather \
    --suite compact --only full catboost_mae --epochs 15 --patience 4

# Supplemental component ablations, 1h–24h / 15m–60m window sweep & Random Forest baseline
python scripts/run_final_report_experiments.py --epochs 15 --patience 4 --only components windows rf
```

### 5. Paper Baseline Adapters, Runtime Benchmark & Publication Figures
```bash
# Paper-backed airport & flight-chain adapters (see docs/paper_baselines.md)
PYTHONPATH=src python scripts/run_paper_baselines.py --fetch-stpn
PYTHONPATH=src python scripts/run_paper_baselines.py \
    --models stpn lstm dst_gat --data-dir data/processed_60m \
    --save-dir runs/paper_baselines --epochs 15 --patience 4

PYTHONPATH=src python scripts/prepare_chain_baseline.py
PYTHONPATH=src python scripts/prepare_sgdan_neighbors.py
PYTHONPATH=src python scripts/run_chain_baseline.py --model aeolus_chain --epochs 15 --patience 4
PYTHONPATH=src python scripts/run_chain_baseline.py --model sgdan_flightnumber --epochs 15 --patience 4
PYTHONPATH=src python scripts/collect_external_baselines.py

# Standardized single-GPU runtime & peak VRAM benchmark (Table 6)
PYTHONPATH=src python scripts/benchmark_runtime_table6.py
python scripts/collect_final_report_measurements.py

# Recompute diagnostics from raw predictions or re-render unified subplot figures directly
PYTHONPATH=src python scripts/analyze_defense_results.py
python scripts/render_report_figures.py
```

---

## Repository Structure

```text
├── configs/default.yaml                        # Unified data, graph, model, and training config (15 epochs, patience 4)
├── final_report.tex / final_report.pdf         # CS 534 report source & PDF (12 pages plus references)
├── proposal.tex / carrier_airport_spotlight.pdf# Earlier project proposal & midterm spotlight artifacts
├── docs/
│   ├── methodology.md                          # Mathematical formulation & ablation matrix
│   ├── aeolus_dataset_guide.md                 # Aeolus schema audit, UTC alignment & leakage rules
│   ├── paper_baselines.md                      # Paper-backed adapter architectures & provenance
│   └── external_baselines_guide.md             # Prediction alignment contract for external baselines
├── notebooks/
│   └── colab_train_aeolus.ipynb                # Google Colab GPU training notebook
├── reports/
│   ├── final_report_measurements.tex           # Auto-collected LaTeX macros for report tables
│   ├── final_report_experiments.csv            # Supplemental component & temporal-window GPU runs
│   ├── runtime_benchmark_table6.json           # Standardized single-GPU wall-clock & peak memory stats
│   ├── defense_analysis.json                   # Bootstrap CIs, stratified slices, and gate diagnostics
│   ├── final_results_summary.md                # Full markdown summary tables
│   ├── cross_year_data_audit.json              # Audited row & clock/DST counts across 2022–2024
│   └── figures/                                # Unified large-font subplot figures (fig1–fig5)
├── scripts/
│   ├── download_aeolus_raw.py                  # Byte-verified 2022–2024 Aeolus CSV downloader
│   ├── prepare_aeolus.py                       # IANA-UTC clock audit, frozen vocab/graphs & snapshot caches
│   ├── prepare_ablations_fast.py               # Fast cache builder for 30-min & weather ablations
│   ├── run_cross_year_benchmark.py             # Resumable GPU trainer for main, design & multiseed suites
│   ├── run_final_report_experiments.py         # Runner for component ablations, window sweeps & RF control
│   ├── run_paper_baselines.py                  # Airport-level paper adapters (STPN, LSTM, DST-GAT)
│   ├── run_chain_baseline.py                   # Flight-chain adapters (Aeolus LSTM, SGDAN flight-graph)
│   ├── run_rf_baseline.py                      # Matched-history Random Forest baseline
│   ├── benchmark_runtime_table6.py             # Standardized single-GPU runtime & memory benchmark
│   ├── collect_final_report_measurements.py    # Exports JSON/CSV measurements to LaTeX macros
│   ├── analyze_defense_results.py              # Computes weekly block-bootstrap CIs & gate case studies
│   ├── render_report_figures.py                # Renders unified subplot figures (fig1–fig5) from JSON/TeX
│   └── train.py                                # Single-model CLI trainer (supports --synthetic smoke test)
├── src/flight_delay/
│   ├── config.py                               # Typed configuration dataclasses
│   ├── data/                                   # UTC schema audit, causal binning, dual-graph builders, dataset
│   ├── models/                                 # HierDualFlightNet, temporal encoder, tabular & paper baselines
│   └── training/                               # AMP trainer, early stopping, metrics & weekly block bootstrap
└── tests/                                      # Unit tests for UTC/DST causality, chain/paper baselines & pipeline
```

### Quickstart (Synthetic Smoke Test)
```bash
pip install -r requirements.txt tzdata
PYTHONPATH=src python scripts/prepare_aeolus.py --synthetic --output-dir data/synthetic
PYTHONPATH=src python scripts/train.py --data-dir data/synthetic --model full --epochs 3
```
