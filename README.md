# Flight-Delay Prediction with Hierarchical Airport + Airline Context

**Authors:** Shenghan Wen, Oliver Sun, Zanxu Wang (Emory CS 534)

Predicting **continuous flight arrival-delay minutes (`ARR_DELAY`) strictly one hour before scheduled departure** ($t_{\text{cut}} = t_{\text{sched\_dep}} - 60\text{ min}$) on the **Aeolus** dataset (**2022 train / 2023 validation / 2024 held-out test**, 19.34M audited US flights) using a **3-Level Hierarchical Dual-Graph Spatio-Temporal Network (`HierDualFlightNet`)**.

---

## Plain-English Summary: What Problem Are We Solving?

When you are sitting at an airport gate **1 hour before boarding**, delays happen for **two very different real-world reasons**:

1. **Airport-wide problems** — e.g., a thunderstorm, snowstorm, or runway closure at Dallas (`DFW`) delays *every* airline operating there (American, Delta, United, Southwest).
2. **Airline-wide problems** — e.g., a crew-scheduling cascade or IT crash (like the **July 2024 CrowdStrike outage**) delays *one airline* nationwide (Delta), even while other airlines at the exact same airport leave on time.

Most existing models either **blend all airlines together at each airport** (missing airline-specific meltdowns) or use **flat tabular summaries** (missing network propagation). **`HierDualFlightNet`** instead tracks each **`(airline, airport)` cell** (for example, *Delta at Atlanta*) and connects it to two clean, sparse domain graphs controlled by two **learned "dimmer switches" (gates)**:

- **Airport Gate ($g_{\text{apt}}$):** listens to other airlines at the same airport plus connected neighbor airports ($\mathcal{G}_{\text{apt}}$, 6,853 edges).
- **Airline Gate ($g_{\text{air}}$):** listens to the same airline's other hubs and incoming route flows ($\mathcal{G}_{\text{flow}}$, 7,752 edges).

### Headline Takeaways (6.28 Million Held-Out 2024 Flights)

- **Best across every control & every month of 2024:** `HierDualFlightNet (Full)` achieves **`21.752 ± 0.007 min`** 2024 Test MAE (3 seeds), outperforming every ablation and baseline with **all 95% paired weekly block-bootstrap confidence intervals strictly below zero** (zero overlap with ties).
- **5.8× sparser yet more accurate than a flat graph:** Beats the Spotlight flat cell GNN (`flat_cell`, 85,480 edges) by `-0.122m` while using **5.8× fewer edges** (14,605 total), and beats a degree-matched **Rewired Graph Control** (`182,500` identical parameters, scrambled edges) by `-0.088m` — proving the real aviation network topology matters.
- **Why overall MAE gaps look small (~0.3–1.2m) while crisis gaps reach 18–54 minutes:** Roughly **64% of all flights (4.01M)** arrive early or on time ($\le 0\text{m}$) with unavoidable $\pm 9.5\text{m}$ taxi/ATC noise that compresses the full-year average. On **Severe delays ($>60\text{m}$)**, `Full` beats `CatBoost (MAE)` by **15.6 minutes** (`132.5m` vs `148.1m`). During the **July 19–23, 2024 CrowdStrike Delta outage** (Delta `+120.8m` vs others `+32.0m`), `Full` beats `Airport-Only STPN` by **18.5 minutes** (`92.5m` vs `111.0m`) and `CatBoost (MAE)` by **28.0 minutes** (`120.5m`).
- **The learned gates prove the model learned real aviation physics without supervision:** During the **CrowdStrike outage**, Delta's Airline Gate ($g_{\text{air}}$) **spiked +92%** (`0.25 → 0.48`) while its Airport Gate ($g_{\text{apt}}$) *dropped* (`0.27 → 0.25`). During a **Christmas Eve hub storm at DFW** (all 8 carriers delayed `+242.2m`), the Airport Gate jumped **+48%** (`0.266 → 0.395`).

---

## Completed Cross-Year Benchmark Results (2022 → 2023 → 2024)

Full machine-readable metrics and detailed tables are saved in [`reports/final_results_summary.md`](reports/final_results_summary.md), [`reports/defense_analysis.json`](reports/defense_analysis.json), and [`reports/cross_year_data_audit.json`](reports/cross_year_data_audit.json).

### Audited Dataset Scope (Exact OpenFlights IANA-UTC + Clock Audit)
- **Train (2022):** `6,413,036` eligible flights (`380` clock/DST anomalies rejected; `17` carriers, `316` airports, `1,794` active cells).
- **Validation (2023):** `6,645,020` eligible flights (`441` anomalies rejected; used strictly for early stopping and checkpoint selection).
- **Held-Out Test (2024):** `6,284,670` eligible flights across 11 available months (**March 2024 is absent in upstream Aeolus**; `170` anomalies rejected; zero clipping or outlier removal).
- **Strict Causality:** All features use only events strictly observable at or before $t_{\text{cut}} = t_{\text{sched\_dep}} - 60\text{ min}$. Static weather is excluded from the primary table and evaluated separately in Figure 5D.

### Main 2024 Held-Out Test Table (60-Min Bins, 1-Hour Cutoff)

| Model | Active Params | 2024 Test MAE (min) | 2024 Test RMSE (min) | Severe `>60m` MAE | CrowdStrike Delta MAE | F1 (`>15m`) | Δ MAE vs `Full` [95% Weekly CI] |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`HierDualFlightNet (Full)`** | 182,500 | **`21.752 ± 0.007`** (3 seeds) | 55.41 | **132.5m** | 92.5m | 0.330 | Reference |
| `Airport-Only` ($\mathcal{G}_{\text{apt}}$ only) | 149,027 | `21.793 ± 0.013` (3 seeds) | 55.55 | 133.3m | 93.8m | 0.323 | `-0.032 [-0.046, -0.021]` |
| `Rewired Graph Control` (scrambled edges) | 182,500 | `21.841 ± 0.007` (3 seeds) | 55.62 | — | — | 0.313 | `-0.088 [-0.104, -0.071]` |
| `Flat Cell GNN` (Spotlight flat, 5.8× edges) | 152,994 | `21.873 ± 0.005` (3 seeds) | 55.72 | 134.4m | 93.3m | 0.304 | `-0.122 [-0.142, -0.101]` |
| `Airline-Only` ($\mathcal{G}_{\text{flow}}$ only) | 149,027 | `21.987 ± 0.008` (3 seeds) | 55.86 | — | **92.1m** | 0.296 | `-0.228 [-0.258, -0.198]` |
| `No-Graph Cell GRU` (own cell only) | 115,426 | `22.108 ± 0.004` (3 seeds) | 56.00 | 135.8m | 95.1m | 0.291 | `-0.354 [-0.396, -0.313]` |
| `Airport-Only STPN` (airports only) | 81,073 | `22.169` | 56.15 | 136.2m | 111.0m | 0.288 | `-0.424 [-0.579, -0.329]` |
| `Tabular MLP + Hist` | 46,641 | `22.359` | 56.40 | — | — | 0.267 | `-0.609 [-0.685, -0.537]` |
| `CatBoost (MAE)` (native `cat_features`) | — | `22.910` | 57.95 | 148.1m | 120.5m | 0.016 | `-1.166 [-1.410, -0.971]` |
| `Constant Median` (2022 median `-5m`) | — | `23.828` | 58.92 | — | — | 0.000 | `-2.088 [-2.446, -1.814]` |
| `CatBoost (RMSE)` (native `cat_features`) | — | `24.091` | 54.94 | — | — | 0.429 | `-2.342 [-2.510, -2.190]` |
| `Constant Mean` (2022 mean `+6.8m`) | — | `27.140` | 57.67 | — | — | 0.000 | `-5.390 [-5.669, -5.088]` |

> **Note on Loss Trade-Off (MAE vs. RMSE):** `HierDualFlightNet` uses Huber ($\delta=15$) by default. Training the *same* `HierDualFlightNet` with **MSE loss** achieves **`23.12m` MAE / `54.70m` RMSE / `F1 = 0.425`**, strictly beating `CatBoost (RMSE)` (`24.09m` MAE / `54.94m` RMSE) on **both** MAE and RMSE. Training with **L1 loss** pushes MAE down to **`21.71m`**.

---

## How to Read the 5 Result Figures (Plain-English Guide)

### Figure 1 — Main Benchmark & Confidence Intervals
![Main Benchmark & Bootstrap CIs](reports/figures/fig1_main_benchmark_ci.png)

- **Panel A (Left — Horizontal Bars):** Average prediction error (MAE in minutes — **shorter bar = better**) across all 6.28M flights in 2024, ranked best (top) to worst (bottom). Numbers to the right also show RMSE and F1 (`>15m`). Notice how `Full` beats both the 5.8× denser `Flat Cell GNN` and the equal-parameter `Rewired Graph Control`.
- **Panel B (Right — Bootstrap 95% CIs):** We resampled 2024 **by whole weeks** (500 times) so storms stay intact and plotted `Full − Baseline`. The vertical dashed line at `0` is a tie. **Every dot and its entire horizontal whisker sits left of `0`**, proving every single win is statistically significant, not random chance.

### Figure 2 — Where Does the Model Actually Win? (Subgroup Breakdown)
![Subgroup Stratified Analysis](reports/figures/fig2_subgroup_stratified.png)

- **Panel A (Left — Delay Severity):** Shows *why* full-year averages look tight: on the 4.01M early/on-time flights ($\le 0\text{m}$), every model hits ~9.5m of irreducible taxi/wind noise. Once you look at **Severe delays ($>60\text{m}$)** on the right, `Full` (`132.5m`) beats `STPN` by 3.7m and beats `CatBoost` by **15.6 minutes**.
- **Panel B (Middle — 2022 Route Volume):** Tests the original proposal's sparse-route hypothesis (`Unseen`, `Sparse 1–99`, `Medium 100–999`, `Dense >=1000`). `Full` wins every tier, with its widest gain over `STPN` (`-0.87m`) and `CatBoost` (`-1.06m`) on **Sparse (1–99)** routes where historical route data is scarce.
- **Panel C (Right — Airport Tier & Cold-Start Cells):** Compares `Top-15 Hubs`, `Medium Hubs`, `Regional Spokes`, and **Cold-Start Cells** (72k flights on brand-new 2024 `(airline, airport)` pairs never seen in 2022). Even on unseen cells, our Airport Supernode fallback beats `Flat Cell`, `Airline-Only`, `No-Graph`, and `CatBoost`.

### Figure 3 — Monthly Stability Across 2024
![Monthly 2024 Stability](reports/figures/fig3_monthly_stability_2024.png)

- **Panels A & B (Monthly MAE & Monthly RMSE):** Tracks each model across all 11 available months of 2024 (March is shaded pink because it is missing upstream in Aeolus). The thick blue `HierDualFlightNet (Full)` curve sits at the **very bottom (lowest error) in every single month**, widening its lead during heavy disruption months (Jan, May, Jul, Dec).

### Figure 4 — Real-World Crises & Learned Gate Interpretability
![CrowdStrike vs Regional Storm Gates](reports/figures/fig4_crowdstrike_vs_storm_gates.png)

- **Panel A (Top-Left — CrowdStrike Delta Outage, Jul 19–23):** Delta averaged `+120.8m` late vs `+32.0m` for all other airlines. `Full` (`92.5m`) beats `Airport-Only STPN` (`111.0m`) by **18.5m** and `CatBoost` (`120.5m`) by **28.0m** because STPN averages Delta with on-time competitors at the same airport.
- **Panel B (Bottom-Left — Daily Learned Gate Weights):** Tracks the model's internal dimmer switches day by day from July 16–26. The **solid red line (Delta's Airline Gate `g_air`) jumps +92% (`0.25 → 0.48`)** the exact morning CrowdStrike strikes, while Delta's **Airport Gate `g_apt` (blue)** dips slightly — proving the model isolated the meltdown to Delta's airline network.
- **Panel C (Top-Right — Regional Hub Storm at DFW, Dec 24):** All 8 carriers at Dallas averaged `+242.2m` late. `Full` (`187.0m`) beats `STPN` by **16.8m** and `CatBoost` by **53.9m**.
- **Panel D (Bottom-Right — Gate Specialization Summary):** Compares normal days (`g_apt=0.266`, `g_air=0.275`) vs. the DFW storm (**Airport Gate jumps +48% to `0.395`**) vs. the Delta CrowdStrike meltdown (**Airport Gate drops to `0.249` while Airline Gate surges to `0.415`**).

### Figure 5 — Four Controlled Engineering Stress Tests
![Design Ablations](reports/figures/fig5_design_ablations.png)

- **Panel A (Top-Left — 3-Seed Reproducibility & Masking):** Razor-tight 3-seed standard deviations (`±0.004m` to `±0.013m`) prove the full ranking is reproducible and not seed noise.
- **Panel B (Top-Right — Loss Function Pareto Frontier):** Down and left = better on both MAE and RMSE. Shows `HierDualFlightNet` trained with L1, Huber, and MSE **strictly dominates** both `CatBoost (MAE)` and `CatBoost (RMSE)` across the entire frontier.
- **Panel C (Bottom-Left — 60-min vs. 30-min Bins):** Finer 30-min snapshots improve `HierDualFlightNet` by **`-0.137m`** (`21.75 → 21.61m`), which is **14× more improvement** than `CatBoost` gets (`-0.011m`), showing spatio-temporal GNNs benefit directly from sharper recent dynamics.
- **Panel D (Bottom-Right — Weather Causality Ablation):** Static Meteostat weather adds `~0.00m` real gain (`21.75m` none vs `21.84m` origin-only vs `21.75m` all), confirming that peer airlines' live delays at an airport already act as an accurate, leakage-free real-time weather sensor.

---

## Additional Paper-Backed Baseline Adapters (Local M5 Runs)

Five additional adapters have completed the same 2022 train / 2023 validation /
2024 test protocol, with a 60-minute prediction cutoff and all **6,284,670**
unclipped test targets. These are task adaptations, **not original-paper
reproductions**; source code, input changes and limitations are documented in
[`docs/paper_baselines.md`](docs/paper_baselines.md).

| Adapter | 2024 Test MAE (min) | RMSE (min) | F1 (>15 min) |
|---|---:|---:|---:|
| DST-GAT flight adapter | 22.3312 | 56.3019 | 0.2845 |
| LSTM flight adapter | 22.3365 | 56.2287 | 0.2843 |
| STPN author-backbone flight adapter | 22.7648 | 57.1598 | 0.2090 |
| Aeolus flight-number chain LSTM adapter | 23.5467 | 58.2421 | 0.0074 |
| SGDAN flight-number adapter | 23.6529 | 58.1151 | 0.1054 |

See the [complete local report](reports/external_baselines_local.md) and
[machine-readable metrics](reports/external_baselines_local.json). These runs
use one seed (42); local full-model predictions are unavailable, so no paired
bootstrap significance claims are made for these additional rows. The three
airport adapters ran on Apple M5 Metal; the Aeolus chain run used CPU, and the SGDAN adapter ran on Metal.
SGDAN completed with early stopping at epoch 7 (patience 4), using its best
checkpoint from epoch 3 for test evaluation. RF remains paused on CPU and has
no completed test result. Raw data, prediction arrays and checkpoints remain
excluded from Git.

## Next Steps & Open Team Items

1. **Plug in External Paper Baselines (Teammate Handoff Ready):**
   - **Local integration:** STPN/LSTM/DST-GAT flight-level adapters are available through `scripts/run_paper_baselines.py`; Aeolus chain and an independent SGDAN flight-number adaptation through `scripts/run_chain_baseline.py`. Four completed results are reported above, separately from the original benchmark table.
   - We already cover **CatBoost**, **Tabular MLP**, **Spotlight Flat Cell GNN**, and an **Airport-Only STPN** proxy.
   - Remaining: finish the **SGDAN flight-number adaptation** and **RF** run, optionally add **XGBoost**, and evaluate paired CIs when matching full-model predictions are available. Aircraft-chain data would still be needed for a faithful SGDAN reproduction.
   - Follow **[`docs/external_baselines_guide.md`](docs/external_baselines_guide.md)** and submit predictions through `scripts/evaluate_external_preds.py` for automatic row-alignment verification and matched 95% weekly bootstrap CIs.
2. **Optional Lightweight v1 Model Tuning + Multi-Task Classification Head (No CSV Reprocessing):**
   - On the frozen `data/processed_60m/` dataset, add optional `P(delay > 15m)` and `P(delay > 60m)` multi-task heads (recovering **`ROC-AUC`**, **`PR-AUC`**, and calibrated **`F1`** from `proposal.tex` alongside Spotlight's `MAE` and `RMSE`) plus lightweight 2023-validation hyperparameter search (`hidden_dim`, `gnn_layers`, `SmoothL1Loss(beta)` / hybrid loss, 3-seed ensemble).
3. **Final Report & Defense Slides:**
   - Synthesize the evolution from `proposal.tex` → `carrier_airport_spotlight.pdf` → full cross-year benchmark + external paper baseline rows.

---

## Exact Scripts & Commands Used to Run Everything

The [final report](final_report.pdf) and [supplemental results CSV](reports/final_report_experiments.csv)
include the 15 GPU runs for the component ablations and time-window sweep. With raw Aeolus files
under `data/raw/`, run `python scripts/run_final_report_experiments.py` to reproduce the supplemental
GPU jobs and `python scripts/collect_final_report_measurements.py` to regenerate the report tables and CSV.
The supplemental wall-clock measurements include temperature-triggered cooling pauses.

The original benchmark results and figures use the commands below (tested on Python 3.11 + CUDA PyTorch on an RTX 4090 GPU; on Windows PowerShell set `$env:PYTHONPATH="src"` before each command). The additional local adapters use the separate commands and hardware documented in [`docs/paper_baselines.md`](docs/paper_baselines.md).

### 1. Environment Setup & Unit-Test Verification
```bash
# Create an isolated Python 3.11 environment (Miniforge/mamba or venv) and install deps
pip install -r requirements.txt tzdata pytest

# Verify strict causality, UTC/DST clock audit, graph builders, masking, gates & all models
PYTHONPATH=src pytest tests/test_history.py tests/test_pipeline.py -v
```

### 2. Download Audited 2022–2024 Aeolus CSVs & Build 60-Min Caches
```bash
# Downloads 2022, 2023, 2024 raw CSVs (~5.38 GB total) and verifies exact byte sizes
python scripts/download_aeolus_raw.py --out-dir data/raw

# Builds frozen 2022 vocab, dual graphs (G_apt, G_flow), and exact IANA-UTC 60-min caches (~1.75 GB)
PYTHONPATH=src python scripts/prepare_aeolus.py \
    --config configs/default.yaml \
    --raw-dir data/raw \
    --output-dir data/processed_60m
```

### 3. Main Benchmark, Loss/Masking Ablations, and 3-Seed Replications (`runs/cross_year_60m/`)
All training runs are **resumable** (completed models are skipped unless `--force` is passed):
```bash
# Step A: All 12 core models + 3 design ablations (full_no_mask, full_l1, full_mse) -> 15 runs
PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m \
    --save-dir runs/cross_year_60m \
    --suite main+design \
    --epochs 15 --patience 4

# Step B: Multi-seed stability replications (seeds 1024 & 2025 across 6 graph/ablation models) -> 12 runs
PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m \
    --save-dir runs/cross_year_60m \
    --suite multiseed \
    --epochs 15 --patience 4
```

### 4. Temporal Granularity (30-Min) & Weather Causality Ablations
```bash
# Single-pass builder for data/processed_30m, data/processed_60m_orig_weather, data/processed_60m_all_weather
PYTHONPATH=src python scripts/prepare_ablations_fast.py \
    --raw-dir data/raw \
    --ref-60m-dir data/processed_60m \
    --variants 30m orig_weather all_weather

# 30-min bin (K=12) compact suite: full, flat_cell, no_graph, mlp, catboost_mae
PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_30m \
    --save-dir runs/ablation_30m \
    --suite compact \
    --epochs 15 --patience 4

# Origin-only weather ablation (pre-departure safe)
PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m_orig_weather \
    --save-dir runs/ablation_orig_weather \
    --suite compact --only full catboost_mae \
    --epochs 15 --patience 4

# Origin + destination weather ablation (leakage risk check)
PYTHONPATH=src python scripts/run_cross_year_benchmark.py \
    --data-dir data/processed_60m_all_weather \
    --save-dir runs/ablation_all_weather \
    --suite compact --only full catboost_mae \
    --epochs 15 --patience 4
```

### 5. Generate All 5 Figures, Weekly Bootstrap CIs, Gate Case Studies & Summary Tables
```bash
# Reads runs/cross_year_60m/ + runs/ablation_* and writes reports/final_results_summary.md,
# reports/defense_analysis.json, and reports/figures/fig1–fig5
PYTHONPATH=src python scripts/analyze_defense_results.py
```

### 6. Score External Paper Baselines on the Exact Same 2024 Test Split
```bash
# See docs/external_baselines_guide.md for dataloader contract & alignment rules
PYTHONPATH=src python scripts/evaluate_external_preds.py \
    --name dst_gat \
    --test-preds runs/external/dst_gat_test_preds.npy \
    --val-preds runs/external/dst_gat_val_preds.npy \
    --data-dir data/processed_60m \
    --runs-dir runs/cross_year_60m \
    --num-params 125000
```

### Quick Script-to-Output Map

| Script | Purpose | Primary Output |
| :--- | :--- | :--- |
| `scripts/download_aeolus_raw.py` | Download & byte-verify 2022–2024 CSVs | `data/raw/flight_with_weather_{2022,2023,2024}.csv` |
| `scripts/prepare_aeolus.py` | Exact IANA-UTC audit, frozen vocab/graphs & 60m caches | `data/processed_60m/` + `prepare_report.json` |
| `scripts/prepare_ablations_fast.py` | Build 30m & weather ablation caches reusing 2022 graphs | `data/processed_30m/`, `data/processed_60m_*_weather/` |
| `scripts/run_cross_year_benchmark.py` | Resumable GPU training (`main`, `design`, `multiseed`, `compact`) | `runs/cross_year_60m/`, `runs/ablation_*/` |
| `scripts/train.py` | Train a single model/config from CLI | Custom single-run checkpoint & metrics |
| `scripts/analyze_defense_results.py` | Bootstrap 95% CIs, subgroup slices, gate analysis & plots | `reports/final_results_summary.md`, `defense_analysis.json`, `reports/figures/fig1–5.png` |
| `scripts/evaluate_external_preds.py` | Drop-in evaluator for teammates' external paper baselines | `runs/cross_year_60m/<name>_test_metrics.json` |

---

## Core Idea & Architecture Overview

`HierDualFlightNet` models three explicit levels coupled with two sparse domain graphs:

1. **Level 1 (Meso — Carrier–Airport Cells):** Shared temporal encoder over strictly cutoff-observable lookback bins (observed delays, traffic, **overdue departures**, observation masks).
2. **Level 1 $\to$ Level 2 (Bottom-Up Hierarchical Pooling):** Traffic- and attention-weighted pooling into explicit **Airport supernodes** and **Airline supernodes** (plus leave-one-out same-airport peer context).
3. **Level 2 (Macro — Dual-Graph Propagation):**
   - **Graph 1 — Airport Neighbor Graph ($\mathcal{G}_{\text{apt}}$):** Directed route-volume + Haversine geographic proximity edges between airports (6,853 edges).
   - **Graph 2 — Airline Flow Graph ($\mathcal{G}_{\text{flow}}$):** Carrier-specific directed operational flow edges $(c, a') \to (c, a)$ across airports (7,752 edges).
4. **Level 2 $\to$ Level 1 (Top-Down Gated Broadcast) $\to$ Level 0 (Flight Readout):** Gated fusion ($g_{\text{apt}}, g_{\text{air}}$) back to carrier–airport cells, then origin/destination readout concatenated with target flight attributes $T_f$ to predict `ARR_DELAY` (minutes).

See [`docs/methodology.md`](docs/methodology.md) for the mathematical formulation, [`docs/aeolus_dataset_guide.md`](docs/aeolus_dataset_guide.md) for the Aeolus schema audit, and [`docs/external_baselines_guide.md`](docs/external_baselines_guide.md) for external baseline integration.

---

## Repository Structure

```text
├── configs/default.yaml                  # Unified experiment, data, graph, and model config
├── docs/
│   ├── methodology.md                    # Grounded methodology & ablation matrix
│   ├── aeolus_dataset_guide.md           # Aeolus schema audit, leakage checks & GPU guide
│   └── external_baselines_guide.md       # Standardized contract for external paper baselines
├── notebooks/
│   └── colab_train_aeolus.ipynb          # End-to-end Google Colab GPU training notebook
├── reports/
│   ├── final_results_summary.md          # Complete 2022 -> 2023 -> 2024 benchmark tables
│   ├── defense_analysis.json             # Machine-readable metrics, CIs, and case-study stats
│   ├── cross_year_data_audit.json        # Exact row & clock/DST audit across 2022–2024
│   └── figures/                          # All 5 publication-ready result figures (fig1–fig5)
├── scripts/
│   ├── download_aeolus_raw.py            # Verified 2022–2024 Aeolus CSV downloader
│   ├── prepare_aeolus.py                 # Exact IANA-UTC preprocessing (or synthetic smoke data)
│   ├── train.py                          # Train individual HierDualFlightNet ablations & baselines
│   ├── run_cross_year_benchmark.py       # Resumable full benchmark + multi-seed + loss suite
│   ├── prepare_ablations_fast.py         # Build 30-min & weather ablation caches
│   ├── analyze_defense_results.py        # Generate bootstrap CIs, gate case studies, and fig1–fig5
│   └── evaluate_external_preds.py        # Drop-in scorer for external paper baseline predictions
├── src/flight_delay/
│   ├── config.py                         # YAML config dataclasses
│   ├── data/
│   │   ├── aeolus_schema.py              # Column allowlist/denylist, exact IANA-UTC alignment, clock audit
│   │   ├── preprocessing.py              # Strictly causal binning + overdue counts + matched tabular history
│   │   ├── graph_builder.py              # Training-only G_apt, G_flow, rewired controls & incidence maps
│   │   └── dataset.py                    # Snapshot-shared PyTorch Dataset & batch iterator
│   ├── models/
│   │   ├── temporal_encoder.py           # Shared GRU/CNN temporal cell encoder
│   │   ├── hierarchical_gnn.py           # HierDualFlightNet + all controlled ablation modes + gates
│   │   └── baselines.py                  # Tabular MLP, Airport-only STPN-style GNN, CatBoost wrapper
│   └── training/
│       ├── metrics.py                    # MAE, RMSE, P90 error, F1, weekly block-bootstrap CIs
│       └── trainer.py                    # AMP GPU trainer with early stopping & checkpointing
└── tests/
    ├── test_history.py                   # Unit tests for DST, overnight normalization & overdue logic
    └── test_pipeline.py                  # End-to-end leakage, graph, masking, gate & model tests
```

---

## Quickstart (Synthetic Smoke Test)

```bash
pip install -r requirements.txt tzdata
PYTHONPATH=src python scripts/prepare_aeolus.py --synthetic --output-dir data/synthetic
PYTHONPATH=src python scripts/train.py --data-dir data/synthetic --model full --epochs 3
```

---

## Earlier Development Milestone: Audited January Pilot & Workflow

> This section preserves the team's earlier two-week January 2022 pilot audit and workflow instructions (now superseded by the full 2022–2024 cross-year benchmark above).

See the [project status report (Chinese)](reports/project_status.md) and [workflow guide (Chinese)](docs/workflow_zh.md) for the earlier January pilot details.

The task follows the team's spotlight ([`carrier_airport_spotlight.pdf`](carrier_airport_spotlight.pdf)): predict arrival-delay minutes one hour before scheduled departure and evaluate recent airport and airline operating context. `proposal.tex` retains the earlier binary-classification plan (and its methodological controls — chronological 2022→2024 shift, sparse-route stratification, weekly block-bootstrap CIs, and degree-preserving rewired graph controls — are all implemented in the cross-year benchmark above).

### January Pilot Completed Work

- Downloaded the complete 2022 CSV and scanned it for dataset statistics.
- Mapped airports to IANA time zones, reconstructed UTC event times, and checked time consistency.
- Prepared a continuous two-week history window containing all eligible records in that period, with the first two days used for warm-up.
- Constructed origin and destination carrier–airport histories, same-airport context from other carriers, and same-carrier context from other airports.
- Computed observed departure/arrival counts, mean delays, observation masks, and overdue departure counts using recent history.
- Verified cutoff boundaries, grouping, daylight saving transitions, overnight flights, and target-event exclusion.
- Completed five matched input configurations for CatBoost and one-hot MLP, each with three random seeds.
- Connected the audited UTC records to the merged graph models and completed a three-epoch January development run for all eight variants (`scripts/run_workflow.py --epochs 3`).

### Reproducing the Earlier January Rolling-History Baselines & Audits

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-baselines.txt
.venv/bin/python -m unittest discover -s tests -p test_history.py -v
.venv/bin/python scripts/audit_duplicates.py --database data/processed/duplicate_audit_fresh.sqlite
.venv/bin/python scripts/prepare_history.py data/raw/flight_with_weather_2022.csv
.venv/bin/python scripts/audit_window.py
.venv/bin/python scripts/build_history_features.py data/processed/history_2022_jan.jsonl
.venv/bin/python scripts/verify_history.py
.venv/bin/python -W error::RuntimeWarning scripts/run_baselines.py
.venv/bin/python scripts/summarize_baselines.py
.venv/bin/python scripts/validate_baselines.py
```

Raw data and intermediate caches are excluded through `.gitignore`; audit reports and final cross-year results are tracked in `reports/`.
