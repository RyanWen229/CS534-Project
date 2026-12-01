# CS 534 Final Cross-Year Benchmark & Interpretability Report (2022 → 2023 → 2024)

## 1. Audited Dataset Scope (Exact OpenFlights IANA-UTC + Clock Audit)

- **Train (2022):** 6,413,036 audited flights (380 clock/DST anomalies rejected; 17 carriers, 316 airports, 1,794 active cells).
- **Validation (2023):** 6,645,020 audited flights (441 rejected; 21,644 unseen origin cells handled via Airport Supernode fallback).
- **Held-Out Test (2024):** 6,284,670 audited flights across 11 available months (**March 2024 is absent in upstream Aeolus**; 170 anomalies rejected; 36,177 unseen origin cells).
- **Frozen 2022 Graphs:** $\mathcal{G}_{\text{apt}}$ has 6,853 directed edges; $\mathcal{G}_{\text{flow}}$ has 7,752 directed edges (5.8× sparser than `flat_cell`'s 85,480 clique edges).

## 2. Main 2024 Held-Out Test Benchmark (60-min bins, 1-hour cutoff)

| Model | Active Params | Val MAE (2023) | Test MAE (2024) | Test RMSE (2024) | P90 Abs Err | F1 (>15m) | Δ MAE vs Full [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **HierDualFlightNet (Full)** (`full`) | 182,500 | 20.985 | **21.750** | 55.411 | 42.82 | 0.330 | Reference |
| **Airport-Only (G_apt)** (`airport_only`) | 149,027 | 21.010 | **21.781** | 55.548 | 43.14 | 0.323 | -0.032 [-0.046, -0.021] |
| **Rewired Graph Control** (`rewired_graph`) | 182,500 | 21.079 | **21.838** | 55.621 | 43.14 | 0.313 | -0.088 [-0.104, -0.071] |
| **Flat Cell GNN** (`flat_cell`) | 152,994 | 21.120 | **21.872** | 55.723 | 43.28 | 0.304 | -0.122 [-0.142, -0.101] |
| **Airline-Only (G_flow)** (`airline_only`) | 149,027 | 21.204 | **21.978** | 55.860 | 43.50 | 0.296 | -0.228 [-0.258, -0.198] |
| **No-Graph Cell GRU** (`no_graph`) | 115,426 | 21.340 | **22.104** | 56.003 | 43.62 | 0.291 | -0.354 [-0.396, -0.313] |
| **Airport-Only STPN** (`stpn_airport`) | 81,073 | 21.359 | **22.169** | 56.151 | 44.24 | 0.288 | -0.424 [-0.579, -0.329] |
| **Tabular MLP + Hist** (`mlp`) | 46,641 | 21.567 | **22.359** | 56.397 | 44.08 | 0.267 | -0.609 [-0.685, -0.537] |
| **CatBoost (MAE)** (`catboost_mae`) | — | 22.062 | **22.910** | 57.952 | 45.61 | 0.016 | -1.166 [-1.410, -0.971] |
| **Constant Median** (`constant_median`) | — | 23.028 | **23.828** | 58.922 | 48.00 | 0.000 | -2.088 [-2.446, -1.814] |
| **CatBoost (RMSE)** (`catboost_rmse`) | — | 23.339 | **24.091** | 54.936 | 43.94 | 0.429 | -2.342 [-2.510, -2.190] |
| **Constant Mean** (`constant_mean`) | — | 26.242 | **27.140** | 57.665 | 42.92 | 0.000 | -5.390 [-5.669, -5.088] |

![Main Benchmark & Bootstrap CIs](figures/fig1_main_benchmark_ci.png)

## 3. Multi-Seed Reproducibility & Controlled Engineering Ablations

### Multi-Seed Stability (2024 Test, Seeds 42 / 1024 / 2025)

| Model | Seeds | Test MAE (mean ± std) | Test RMSE (mean ± std) |
| :--- | ---: | ---: | ---: |
| `full` | 3 | 21.752 ± 0.007 | 55.457 ± 0.050 |
| `flat_cell` | 3 | 21.873 ± 0.005 | 55.718 ± 0.006 |
| `rewired_graph` | 3 | 21.841 ± 0.007 | 55.629 ± 0.024 |
| `no_graph` | 3 | 22.108 ± 0.004 | 56.077 ± 0.070 |
| `airport_only` | 3 | 21.793 ± 0.013 | 55.538 ± 0.027 |
| `airline_only` | 3 | 21.987 ± 0.008 | 55.879 ± 0.021 |
| `full_no_mask` | 1 | 21.739 ± 0.000 | 55.417 ± 0.000 |

### Loss Function Trade-Off (2024 Test)

| Run | Test MAE (min) | Test RMSE (min) | P90 Abs Err | F1 (>15m) |
| :--- | ---: | ---: | ---: | ---: |
| `full` | 21.750 | 55.411 | 42.82 | 0.330 |
| `full_l1` | 21.712 | 55.612 | 43.40 | 0.320 |
| `full_mse` | 23.116 | 54.698 | 42.94 | 0.425 |
| `catboost_mae` | 22.910 | 57.952 | 45.61 | 0.016 |
| `catboost_rmse` | 24.091 | 54.936 | 43.94 | 0.429 |

### Temporal Resolution Ablation: 60-min (K=6) vs. 30-min (K=12)

| Model | 60m MAE | 30m MAE | Δ MAE (30m − 60m) | 60m RMSE | 30m RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `full` | 21.750 | 21.613 | -0.137 | 55.411 | 55.325 |
| `flat_cell` | 21.872 | 21.759 | -0.113 | 55.723 | 55.583 |
| `no_graph` | 22.104 | 21.976 | -0.128 | 56.003 | 55.907 |
| `mlp` | 22.359 | 22.289 | -0.070 | 56.397 | 56.131 |
| `catboost_mae` | 22.910 | 22.900 | -0.011 | 57.952 | 57.937 |

### Weather Causality Ablation (2024 Test)

| Weather Mode | Full MAE | Full RMSE | CatBoost MAE | CatBoost RMSE |
| :--- | ---: | ---: | ---: | ---: |
| `none` | 21.750 | 55.411 | 22.910 | 57.952 |
| `origin_only` | 21.839 | 55.622 | 22.900 | 57.942 |
| `all` | 21.748 | 55.503 | 22.892 | 57.931 |

![Design Ablations](figures/fig5_design_ablations.png)

## 4. Stratified 2024 Diagnostics & Real-World Disruption Case Studies

### Stratified 2024 Test MAE Breakdown (minutes)

| Slice | Flights | `full` | `airport_only` | `flat_cell` | `stpn_airport` | `no_graph` | `catboost_mae` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early/On-time (<=0m) | 4,009,250 | **9.81** | 9.63 | 9.62 | 9.72 | 9.83 | 9.39 |
| Minor (1-15m) | 1,009,958 | **12.04** | 12.30 | 12.16 | 12.47 | 12.10 | 11.30 |
| Moderate (15-60m) | 811,813 | **30.93** | 31.27 | 31.57 | 32.03 | 31.62 | 34.19 |
| Severe (>60m) | 453,649 | **132.50** | 133.28 | 134.38 | 136.16 | 135.84 | 148.08 |
| Unseen in 2022 | 53,578 | **23.48** | 23.44 | 23.59 | 23.76 | 23.72 | 24.12 |
| Sparse (1-99) | 67,765 | **23.39** | 23.50 | 23.58 | 24.26 | 23.88 | 24.45 |
| Medium (100-999) | 1,322,230 | **22.46** | 22.50 | 22.60 | 22.85 | 22.81 | 23.49 |
| Dense (>=1000) | 4,841,097 | **21.52** | 21.54 | 21.63 | 21.94 | 21.87 | 22.72 |
| Top-15 Hubs | 2,751,363 | **22.00** | 22.02 | 22.12 | 22.41 | 22.40 | 23.24 |
| Medium Hubs | 2,486,261 | **21.08** | 21.12 | 21.21 | 21.52 | 21.43 | 22.22 |
| Regional Spokes | 1,047,046 | **22.69** | 22.72 | 22.79 | 23.07 | 22.93 | 23.68 |
| Cold-Start Cell | 72,145 | **24.81** | 24.71 | 25.04 | 24.94 | 25.22 | 25.48 |

- **Case Study 1 — July 19–23, 2024 CrowdStrike Airline Meltdown (Delta):** 9,413 Delta flights averaged **+120.8 min** delay vs. **+32.0 min** for all other carriers. `full` achieved **92.47m MAE** on Delta vs. `stpn_airport` (111.01m) and `airport_only` (93.76m). Mean Delta gates shifted to `g_air=0.4150`, `g_apt=0.2491`.
- **Case Study 2 — Regional Airport Storm (DFW on 2024-12-24):** 463 departures averaged **+242.2 min** across 8 carriers. `full` achieved **187.05m MAE**, with gates `g_apt=0.3949`, `g_air=0.4187` (vs. normal baseline `g_apt=0.2661`, `g_air=0.2749`).

![Subgroup Stratified Analysis](figures/fig2_subgroup_stratified.png)

![Monthly 2024 Stability](figures/fig3_monthly_stability_2024.png)

![CrowdStrike vs Regional Storm Gates](figures/fig4_crowdstrike_vs_storm_gates.png)
