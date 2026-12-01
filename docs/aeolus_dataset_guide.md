# Aeolus Dataset Deep Dive & Google Colab GPU Training Guide

## 1. Exact Aeolus Dataset Layout & Schema

From the official Aeolus repository (`Flnny/Delay-data`) and Kaggle release (`flnny123/mfddmulti-modal-flight-delay-dataset`), the tabular files are stored per year:

- `Aeolus/Flight_Tab/flight_with_weather_2022.csv` (~1.8–2.0 GB, ~6.7M flights)
- `Aeolus/Flight_Tab/flight_with_weather_2023.csv` (~1.8–2.0 GB, ~6.8M flights)
- `Aeolus/Flight_Tab/flight_with_weather_2024.csv` (~partial/available 2024 dates)

### Column Audit & Strict Cutoff Classification ($t_{\text{cut}} = t_{\text{sched\_dep}} - 60\text{ min}$)

| Column(s) | Type | Role for Target Flight $f$ | Role for Historical Cell Bins ($\le t_{\text{cut}}$) |
| :--- | :--- | :--- | :--- |
| `FL_DATE`, `MONTH`/`FL_MONTH`, `DAY_OF_MONTH`/`FL_DAY`, `DAY_OF_WEEK`/`FL_WEEK` | Calendar | **Allowed** (target schedule) | Used to align timestamps |
| `OP_CARRIER`, `OP_CARRIER_FL_NUM` | Categorical | **Allowed** (carrier/flight ID) | Defines carrier $c$ of cell $(c, a)$ |
| `ORIGIN`, `DEST`, `ORIGIN_INDEX`, `DEST_INDEX` | Categorical | **Allowed** (route endpoints) | Defines airport $a$ of cell $(c, a)$ |
| `CRS_DEP_TIME`, `CRS_ARR_TIME`, `CRS_ELAPSED_TIME` | Schedule | **Allowed** (known in advance) | Defines scheduled traffic & overdue threshold |
| `O_LATITUDE`, `O_LONGITUDE`, `D_LATITUDE`, `D_LONGITUDE` | Geo | **Allowed** (static airport coords) | Builds geographic proximity edges in $\mathcal{G}_{\text{apt}}$ and UTC timezone offsets |
| `DEP_TIME`, `DEP_DELAY` | Post-cutoff | **FORBIDDEN for target $f$** | **Allowed ONLY if** `actual_dep_utc <= t_cut` |
| `ARR_TIME`, `ARR_DELAY` | Target / Post-cutoff | **TARGET (`ARR_DELAY`)** | **Allowed ONLY if** `actual_arr_utc <= t_cut` |
| `TAXI_OUT`, `WHEELS_OFF`, `WHEELS_ON`, `TAXI_IN`, `ACTUAL_ELAPSED_TIME`, `AIR_TIME` | Post-cutoff | **FORBIDDEN for target $f$** | Not required (excluded to keep pipeline lean & leakage-free) |
| `O_TEMP`, `O_PRCP`, `O_WSPD`, `D_TEMP`, `D_PRCP`, `D_WSPD` | Weather | **Optional ablation** (`use_weather=false` by default) | See leakage note below |

### Critical Leakage & Data-Quality Pitfalls Identified in Aeolus

1. **Local Time vs. UTC Alignment:**
   - BTS/Aeolus `CRS_DEP_TIME`, `DEP_TIME`, `CRS_ARR_TIME`, and `ARR_TIME` are recorded in **local airport time**, not UTC.
   - Comparing `CRS_DEP_TIME` at LAX (PT) directly against `ARR_TIME` at ATL (ET) introduces a 3-hour causal error!
   - **Our fix (`aeolus_schema.py`):** We map each airport to its UTC offset (using exact IANA timezone mappings for major U.S. hubs + longitude-based fallback for regional airports, plus DST adjustment) and compute **all cutoff comparisons in UTC epoch minutes**.
   - **Midnight rollover:** If `ARR_TIME < DEP_TIME` (red-eye flights or delayed past midnight), we add $+1440$ minutes when constructing `actual_dep_utc` and `actual_arr_utc` via `sched_dep_utc + DEP_DELAY` and `sched_arr_utc + ARR_DELAY`—which is **exact** and immune to `HHMM` midnight wrap bugs!
2. **Overdue Departures (Leakage-Free Real-Time Congestion):**
   - At cutoff $t_{\text{cut}}$, suppose another flight $j$ in cell $(c, a)$ had `sched_dep_utc <= t_cut`, and its `actual_dep_utc > t_cut` (or is NaN/cancelled).
   - At $t_{\text{cut}}$, an operator **does not know** $j$'s final `DEP_DELAY`, **but does know** that $j$ has not departed yet and is currently overdue by at least `t_cut - sched_dep_utc` minutes!
   - Our preprocessing computes `overdue_count` and `overdue_mean_min` strictly as `min(t_cut - sched_dep_utc, max_overdue_cap)` without ever peeking at `actual_dep_utc` beyond the boolean `actual_dep_utc > t_cut`.
3. **Weather Causality Audit:**
   - Meteostat weather in Aeolus is joined by airport and flight hour. Destination weather `D_*` at scheduled arrival time may reflect observed weather *after* $t_{\text{cut}}$. Therefore, `use_weather` defaults to `false` in the primary strict-cutoff benchmark and is provided as a clean ablation flag (`--use-weather`).
4. **Outlier Handling:**
   - Aeolus's `Flight_tab.py` drops the bottom 1% and top 1% of `ARR_DELAY`. Dropping extreme delays from the **test set** would artificially deflate RMSE.
   - We keep all non-null `ARR_DELAY` flights in validation/test (and optionally winsorize training targets or train with **Huber / SmoothL1 loss** so extreme 10-hour delays don't destabilize gradients while still evaluating faithfully on raw test `ARR_DELAY`).

---

## 2. Why Google Colab GPU Training Is Highly Efficient Here

A naive flight-level GNN constructs one graph per flight (~6.7M graphs in 2022), which is infeasible on Colab.

### Key Architectural Acceleration: Snapshot-Shared Batching

Because cell history is binned on a discrete UTC grid (default $\Delta = 60\text{ min}$):
- **Snapshots per year:** $365 \times 24 = 8,760$ hourly bins (or $17,520$ for 30-min bins).
- **Active `(carrier, airport)` cells:** In U.S. domestic data (~15–20 carriers $\times$ ~320 airports), only **~1,200–1,800 `(carrier, airport)` cells** are active.
- **Per-snapshot tensor size:** `1,600 cells × 6 lookback bins × 11 features × 2 bytes (fp16) ≈ 211 KB`.
- **Full-year 2022 snapshot tensor:** `8,760 × 211 KB ≈ 1.85 GB` in `float16`!
- **Graph sizes:**
  - $\mathcal{G}_{\text{apt}}$: ~320 airport nodes, ~3,500–5,000 directed edges.
  - $\mathcal{G}_{\text{flow}}$: ~1,600 cell nodes, ~10,000–15,000 directed carrier-flow edges.

### Training Speed & Memory Budget on Colab

| Colab Tier | GPU VRAM | System RAM | Batch Size ($B_{\text{snap}}$) | Flights / Step | Time / Epoch (2022 full ~6.7M flights) | 15-Epoch Run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colab Free (T4)** | 15 GB | 12.7 GB | 16–32 snapshots | ~12k–24k | ~25–45 sec (with AMP `fp16`) | ~8–11 min |
| **Colab Pro (L4)** | 24 GB | 53 GB | 32–64 snapshots | ~24k–48k | ~10–18 sec (with AMP `bf16`) | ~3–5 min |
| **Colab Pro+ (A100)** | 40 GB | 83 GB | 64–128 snapshots | ~48k–96k | ~5–8 sec (with AMP `bf16`) | ~1.5–2 min |

### Practical Colab Tips (Built into `notebooks/colab_train_aeolus.ipynb`)

1. **Download only 2022–2024 CSVs** via Kaggle CLI (`kaggle datasets download -d flnny123/mfddmulti-modal-flight-delay-dataset -f Aeolus/Flight_Tab/flight_with_weather_2022.csv`, etc.) instead of the full 15+ GB 2016–2024 archive.
2. **Preprocess once, save compact `.npz` / `.parquet` cache to Google Drive**:
   - Raw CSVs (~5.5 GB) $\to$ preprocessed snapshot tensors + flight arrays (~600 MB–1.2 GB).
   - Subsequent Colab sessions load the cache in <15 seconds without re-parsing CSVs!
3. **Zero `torch_geometric` build headaches**:
   - All GNN layers (`GATv2`-style attention, bottom-up hierarchical pooling, leave-one-out airport aggregation) are implemented in **pure PyTorch** (`index_add_`, `scatter_softmax`), so there are no CUDA/PyG wheel version mismatches on Colab.
4. **Fast prototyping subset**:
   - Use `--max-days 30` during initial debugging to validate all ablations end-to-end in <2 minutes before scaling to full 2022/2023/2024.
