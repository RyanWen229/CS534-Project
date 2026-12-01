# Flight-Delay Prediction with Hierarchical Airport + Airline Context

**Authors:** Shenghan Wen, Oliver Sun, Zanxu Wang (Emory CS 534)

Predicting **arrival-delay minutes (`ARR_DELAY`) one hour before scheduled departure** on the **Aeolus** dataset (2022 train / 2023 validation / 2024 held-out test) using a **3-Level Hierarchical Dual-Graph Spatio-Temporal Network (`HierDualFlightNet`)**.

---

## Verified Development Workflow

Run `.venv/bin/python -u scripts/run_workflow.py --epochs 3` to connect audited UTC records, tests, training, and all eight model variants. See the [workflow guide (Chinese)](docs/workflow_zh.md). This is a single-seed January development run; the full cross-year evaluation is still pending.

## Core Idea & Addressing the Hierarchy Critique

A flight's delay reflects both **local/regional airport conditions** and **airline-wide operational disruptions**. Rather than flattening `(carrier, airport)` cells into a single homogeneous GNN (which loses the explicit airport and airline hierarchy), `HierDualFlightNet` models three explicit levels coupled with two domain graphs:

1. **Level 1 (Meso — Carrier–Airport Cells):** Shared temporal encoder over strictly cutoff-observable lookback bins (observed delays, traffic, **overdue departures**, observation masks).
2. **Level 1 $\to$ Level 2 (Bottom-Up Hierarchical Pooling):** Traffic- and attention-weighted pooling into explicit **Airport supernodes** and **Airline supernodes** (plus leave-one-out same-airport peer context).
3. **Level 2 (Macro — Dual-Graph Propagation):**
   - **Graph 1 — Airport Neighbor Graph ($\mathcal{G}_{\text{apt}}$):** Directed route-volume + Haversine geographic proximity edges between airports.
   - **Graph 2 — Airline Flow Graph ($\mathcal{G}_{\text{flow}}$):** Carrier-specific directed operational flow edges $(c, a') \to (c, a)$ across airports.
4. **Level 2 $\to$ Level 1 (Top-Down Gated Broadcast) $\to$ Level 0 (Flight Readout):** Gated fusion back to carrier–airport cells, then origin/destination readout concatenated with target flight attributes $T_f$ to predict `ARR_DELAY` (minutes).

See [docs/methodology.md](docs/methodology.md) for the full mathematical formulation and literature grounding, and [docs/aeolus_dataset_guide.md](docs/aeolus_dataset_guide.md) for the Aeolus schema audit, causal timezone/cutoff alignment, and Colab GPU efficiency analysis.

---

## Repository Structure

```text
├── configs/default.yaml              # Unified experiment, data, graph, and model config
├── docs/
│   ├── methodology.md                # Grounded methodology & ablation matrix
│   └── aeolus_dataset_guide.md       # Aeolus schema audit, leakage checks & Colab GPU guide
├── notebooks/
│   └── colab_train_aeolus.ipynb      # End-to-end Google Colab GPU training notebook
├── scripts/
│   ├── prepare_aeolus.py             # Preprocess Aeolus 2022–2024 CSVs (or synthetic smoke data)
│   ├── train.py                      # Train HierDualFlightNet ablations & baselines
│   └── evaluate_ablations.py         # Evaluate & tabulate MAE/RMSE on 2024 test set
├── src/flight_delay/
│   ├── config.py                     # YAML config dataclasses
│   ├── data/
│   │   ├── aeolus_schema.py          # Column allowlist/denylist, UTC alignment, CSV loader
│   │   ├── preprocessing.py          # Strictly causal binning + overdue counts + matched tabular summaries
│   │   ├── graph_builder.py          # Training-only G_apt, G_flow, and hierarchy incidence maps
│   │   └── dataset.py                # Snapshot-shared PyTorch Dataset & SnapshotBatchSampler
│   ├── models/
│   │   ├── temporal_encoder.py       # Shared GRU/CNN temporal cell encoder
│   │   ├── hierarchical_gnn.py       # HierDualFlightNet + all 5 controlled ablation modes
│   │   └── baselines.py              # Tabular MLP, Airport-only STPN-style GNN, CatBoost wrapper
│   └── training/
│       ├── metrics.py                # MAE, RMSE, P90 error, weekly block-bootstrap CIs
│       └── trainer.py                # AMP GPU trainer with early stopping & checkpointing
└── tests/
    └── test_pipeline.py              # End-to-end leakage, graph, model & training verification
```

---

## Quickstart

### 1. Local Smoke Test (No Kaggle Download Needed)

```bash
pip install -r requirements.txt
PYTHONPATH=src python3 scripts/prepare_aeolus.py --synthetic --output-dir data/synthetic
PYTHONPATH=src python3 scripts/train.py --data-dir data/synthetic --model full --epochs 3
```

### 2. Google Colab GPU Training on Real Aeolus (2022–2024)

Open [`notebooks/colab_train_aeolus.ipynb`](notebooks/colab_train_aeolus.ipynb) in Google Colab (T4 / L4 / A100 runtime). It downloads only `flight_with_weather_{2022,2023,2024}.csv` via Kaggle API, caches compact snapshot tensors to Google Drive, and runs the full ablation suite (`full`, `airport_only`, `airline_only`, `flat_cell`, `no_graph`, `stpn_airport`, `mlp`, `catboost`) in minutes using **snapshot-shared batching + AMP**.


## Audited January Pilot and Project Status

See the [project status report (Chinese)](reports/project_status.md) for completed work, results, and remaining tasks.

The current task follows the team's spotlight: predict arrival-delay minutes one hour before scheduled departure and evaluate the contribution of recent airport and airline operating context. `proposal.tex` retains the earlier classification plan and has not yet been updated to reflect the regression task.

### Completed Work

- Downloaded the complete 2022 CSV and scanned it for dataset statistics.
- Mapped airports to IANA time zones, reconstructed UTC event times, and checked time consistency.
- Prepared a continuous two-week history window containing all eligible records in that period, with the first two days used for warm-up.
- Constructed origin and destination carrier–airport histories, same-airport context from other carriers, and same-carrier context from other airports.
- Computed observed departure/arrival counts, mean delays, observation masks, and overdue departure counts using recent history.
- Verified cutoff boundaries, grouping, daylight saving transitions, overnight flights, and target-event exclusion.
- Completed five matched input configurations for CatBoost and one-hot MLP, each with three random seeds.
- Connected the audited UTC records to the merged graph models and completed a separate three-epoch development run for all eight variants.

### Historical Linear Pilot

Python 3.9+ is required. Preprocessing and rolling history construction use the standard library; the linear pilot also requires NumPy, pandas, and scikit-learn.

```sh
python3 scripts/prepare_history.py data/raw/flight_with_weather_2022.csv
python3 scripts/build_history_features.py data/processed/history_2022_jan.jsonl
python3 -m unittest discover -s tests -p test_history.py -v
python3 scripts/pilot_regression.py
```

Raw data and intermediate features are excluded through `.gitignore`; audit reports are retained in `reports/`. Data sources and time assumptions are documented in [the progress report (Chinese)](reports/spotlight_progress.md). The earlier `sample_audit` and `data_readiness` reports describe initial checks under the old proposal; binary classification is no longer the primary task.

### Reproducing the Rolling-History Baselines and Audits

Baseline dependencies are pinned in `requirements-baselines.txt`. NumPy 2.0.2 produced matrix-operation warnings on the development machine; the models were retrained with NumPy 1.26.4 in the project virtual environment, treating `RuntimeWarning` as an error.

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
.venv/bin/python -W error::RuntimeWarning scripts/validate_baselines.py
```

The duplicate audit requires a new SQLite database path to avoid mixing separate scans. It scans the full-year CSV and records window-specific anomalies under the current normalization rules.

Full results are available in [the baseline report (Chinese)](reports/baselines_january.md). CatBoost and one-hot MLP each use five matched input configurations and three random seeds. The validation set is used for early stopping, so these are development results. Models and per-flight predictions are stored in `data/processed/baselines/`.

### Reproducing the Integrated Graph Workflow

```sh
.venv/bin/python -m pip install -r requirements-workflow.txt
.venv/bin/python -u scripts/run_workflow.py --epochs 3
```

This workflow requires the audited data and metadata described in the [workflow guide (Chinese)](docs/workflow_zh.md). It runs the tests, checks time-window coverage, freezes training vocabularies and graphs, trains all eight model variants, saves predictions, and verifies reloaded models and metrics.

The merged GNN has passed tests and a three-epoch real January development run; see the [workflow results (Chinese)](reports/workflow_january.md). The rolling-history baseline experiment and the integrated graph workflow use different history windows and preprocessing settings. Their scores should not be interpreted as a matched comparison. See the [merge notes (Chinese)](reports/merge_notes.md).

Current development results do not establish that graph aggregation outperforms the constant or non-graph baselines. Multi-season experiments and the final 2024 held-out evaluation remain pending.
