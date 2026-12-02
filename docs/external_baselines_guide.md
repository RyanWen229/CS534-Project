# External Paper Baselines Integration Guide (Matched 2022 → 2023 → 2024 Protocol)

This guide explains how any team member can plug an **external paper baseline** (e.g., **STPN** [Wu et al., 2024], **DST-GAT** [Sun et al., 2022], **SGDAN** [Guo et al., 2020], **Aeolus Flight-Chain / Transformer** [Xu et al., 2025], **LightGBM**, or **XGBoost**) into our **exact audited 2022 → 2023 → 2024 benchmark** so every comparison is 100% leakage-free and apples-to-apples.

---

## 1. Getting the Exact Audited Dataset (Zero Discrepancy)

Because the raw CSVs (`5.38 GB`) and preprocessed `.npz` caches (`~1.75 GB`) exceed GitHub's 100 MB file limit, they are excluded by `.gitignore`. You have two options:

### Option A — One-Command Local Download & Exact Reproduction (No Kaggle Key Required)
```bash
# 1. Install dependencies (Python 3.10/3.11 + CUDA PyTorch recommended)
pip install -r requirements.txt tzdata pytest

# 2. Download verified 2022, 2023, 2024 CSVs (auto-verifies exact byte sizes)
python scripts/download_aeolus_raw.py --out-dir data/raw

# 3. Build frozen 2022 vocab, dual graphs, and exact IANA-UTC snapshot caches
PYTHONPATH=src python scripts/prepare_aeolus.py \
    --config configs/default.yaml \
    --raw-dir data/raw \
    --output-dir data/processed_60m
```

### Option B — Shared Preprocessed Folder (Fastest)
Copy the pre-built `data/processed_60m/` folder (`~1.75 GB`: `vocab.json`, `dual_graphs.npz`, `train_2022.npz`, `val_2023.npz`, `test_2024.npz`, `prepare_report.json`) from shared team storage (Google Drive / OneDrive).

### Checksum / Row-Count Verification
Before training any external baseline, verify your `data/processed_60m/prepare_report.json` matches these exact audited counts:
- **Train (2022):** `6,413,036` eligible flights (`380` clock/DST anomalies excluded)
- **Validation (2023):** `6,645,020` eligible flights (`441` anomalies excluded)
- **Held-Out Test (2024):** `6,284,670` eligible flights across 11 available months (**March 2024 is absent in upstream Aeolus**; `170` anomalies excluded)
- **Frozen 2022 Entities:** `17` carriers, `316` airports, `1,794` active `(carrier, airport)` cells
- **Frozen 2022 Graphs:** `G_apt` = `6,853` directed edges; `G_flow` = `7,752` directed edges

---

## 2. Exact Data Contract (What Your Dataloader Provides)

Load any split with `SnapshotFlightDataset` (guaranteed strictly causal at $t_{\text{cut}} = t_{\text{sched\_dep}} - 60\text{ min}$):

```python
import sys
sys.path.insert(0, "src")

from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.data.preprocessing import EntityVocab, CELL_FEATURE_NAMES

vocab = EntityVocab.load("data/processed_60m/vocab.json")
graphs = DualGraphBundle.load("data/processed_60m/dual_graphs.npz")

train_ds = SnapshotFlightDataset.from_npz(
    "data/processed_60m/train_2022.npz",
    lookback_bins=6,
    target_clip=(-60.0, 360.0),  # optional for training stability; NEVER clip val/test!
)
val_ds = SnapshotFlightDataset.from_npz("data/processed_60m/val_2023.npz", lookback_bins=6, target_clip=None)
test_ds = SnapshotFlightDataset.from_npz("data/processed_60m/test_2024.npz", lookback_bins=6, target_clip=None)
```

### A. For PyTorch Graph / Spatio-Temporal Baselines (STPN, DST-GAT, SGDAN, etc.)
Iterate snapshot-shared minibatches via `train_ds.iter_batches(snapshots_per_batch=24, max_flights_per_batch=32768)`:

| Batch Key | Shape & Dtype | Description |
| :--- | :--- | :--- |
| `cell_seq` | `(B, 1794, 6, 12)` `float32` | Strictly causal 6-hour lookback bins `[s-6 : s]` for all 1,794 `(carrier, airport)` cells. Channels (`CELL_FEATURE_NAMES`): `arr_delay_mean`, `arr_delay_std`, `dep_delay_mean`, `dep_delay_std`, `log1p_arr_count`, `log1p_dep_count`, `log1p_sched_dep_count`, `log1p_overdue_count`, `overdue_mean_min`, `mask_arr`, `mask_dep`, `mask_overdue`. |
| `flight_snap` | `(M,)` `int64` | Local snapshot index in `[0, B)` for each target flight in the batch. |
| `flight_carrier` | `(M,)` `int64` | Carrier ID in `[0, 17)`. |
| `flight_origin`, `flight_dest` | `(M,)` `int64` | Origin / destination airport ID in `[0, 316)`. |
| `flight_orig_cell`, `flight_dest_cell` | `(M,)` `int64` | Cell ID in `[0, 1794)`, or **`-1`** for unseen cold-start `(carrier, airport)` pairs in 2023/2024. |
| `flight_num` | `(M, 10)` `float32` | Target schedule features: `sin/cos(local_dep)`, `sin/cos(local_arr)`, `sin/cos(dow)`, `sin/cos(month)`, `crs_elapsed/120`, `log1p(dist_km)/8`. |
| `flight_hist` | `(M, 30)` `float32` | Matched 6-hour rolling summaries (origin cell, dest cell, origin airport, dest airport, carrier × 6 channels) for tabular models. |
| `target` / `target_raw` | `(M,)` `float32` | `ARR_DELAY` in minutes (`target` may be clipped in training; **always evaluate on `target_raw`**). |

**Need Airport-Only Sequences `(B, 316, K, 12)` (e.g., for STPN or DST-GAT)?**
See `AirportSTPNBaseline.forward()` in [src/flight_delay/models/baselines.py](../src/flight_delay/models/baselines.py) — it aggregates `(B, V, K, F)` into `(B, A, K, F)` using `graphs.cell_airport_ids` in 4 lines of PyTorch!

**Available Frozen 2022 Graph Buffers (`DualGraphBundle`):**
- `graphs.apt_edge_index` `(2, 6853)` & `graphs.apt_edge_attr` `(6853, 3)`: `[log1p_vol/10, geo_rbf, is_route]`
- `graphs.flow_edge_index` `(2, 7752)` & `graphs.flow_edge_attr` `(7752, 3)`: `[log1p_vol/10, inbound_share, mean_elapsed/120]`
- `graphs.cell_airport_ids` `(1794,)`, `graphs.cell_carrier_ids` `(1794,)`, `graphs.cell_log_volume` `(1794,)`

### B. Training with the Existing Trainer (Drop-In)
Any `nn.Module` whose `forward(batch) -> Tensor[(M,)]` accepts the batch dict above can directly reuse our AMP + early-stopping trainer:

```python
from pathlib import Path
import torch
from flight_delay.config import load_config
from flight_delay.training.trainer import train_neural_model, evaluate_model

cfg = load_config("configs/default.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

summary = train_neural_model(my_model, train_ds, val_ds, cfg.training, Path("runs/external"), "dst_gat", device=device)
test_metrics, y_pred_test, y_true_test, weeks = evaluate_model(my_model, test_ds, device=device)
```

### C. For Tabular Baselines (XGBoost / LightGBM / Random Forest)
Use `train_ds.flight_carrier_id`, `flight_origin_id`, `flight_dest_id` (as **categorical features**, not floats!) concatenated with `flight_num_feats` `(N, 10)` and `flight_hist_feats` `(N, 30)`. Train on `train_ds.flight_target`, early-stop on `(val_ds, val_ds.flight_target_raw)`, and predict on `test_ds`.

#### Local random forest control

`scripts/run_rf_baseline.py` trains a matched-history RF control on all 2022
flights, with train-only one-hot categories, squared-error loss, and training
targets clipped to `[-60, 360]`. Defaults: 100 trees, depth 20, minimum leaf size
20, seed 42, four CPU workers. These are fixed settings, not a validation search.
This is a project adaptation, **not a reproduction of Sun et al.'s RF**.
Full-data CPU fitting can take substantial time. Validation/test targets remain
unclipped, and predictions cover every cached flight.

```bash
.venv/bin/python -u scripts/run_rf_baseline.py
.venv/bin/python scripts/evaluate_external_preds.py \
    --name rf_matched_hist \
    --test-preds runs/external/rf/rf_test_preds.npy \
    --val-preds runs/external/rf/rf_val_preds.npy \
    --order raw_npz
```

The output directory contains a reusable `model.joblib`, configuration and
predictions. Rerunning reuses a matching checkpoint; use a different output
directory for different settings. Only load checkpoints from trusted sources.

---

## 3. Standardized Evaluation & Submission Back to Team Results

Save your 2024 test predictions as a 1D `float32` NumPy array (`y_pred` of shape `(6284670,)` aligned with `SnapshotFlightDataset.from_npz("data/processed_60m/test_2024.npz")`, or pass `--order raw_npz` if aligned with raw unsorted `.npz` order), then run:

```bash
PYTHONPATH=src python scripts/evaluate_external_preds.py \
    --name dst_gat \
    --test-preds runs/external/dst_gat_test_preds.npy \
    --val-preds runs/external/dst_gat_val_preds.npy \
    --data-dir data/processed_60m \
    --runs-dir runs/cross_year_60m \
    --num-params 125000
```

This automatically verifies row alignment, computes identical **MAE / RMSE / P90 / F1(>15m)**, runs **500-draw paired weekly block-bootstrap 95% CIs** against `HierDualFlightNet (full)`, and writes `runs/cross_year_60m/dst_gat_test_metrics.json` ready to be included in our final defense tables and figures.

---

## 4. Strict Rules to Preserve Benchmark Validity
1. **Never peek past `t_cut = sched_dep_utc - 60 min`** (and do not use `D_TEMP/D_PRCP/D_WSPD` in the primary strict-cutoff table).
2. **Never drop outliers from 2023 val or 2024 test** — always report metrics on all `6,284,670` unclipped 2024 flights.
3. **Never tune hyperparameters or early-stop on 2024** — use 2023 validation only, then evaluate once on 2024.
4. **Report both MAE and RMSE** alongside the training loss you used (Huber / L1 / MSE), since MSE trades ~1.3m worse MAE for ~0.7m better RMSE on heavy-tailed flight delays.
