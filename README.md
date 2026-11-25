# Flight-Delay Prediction with Hierarchical Airport + Airline Context

**Authors:** Shenghan Wen, Oliver Sun, Zanxu Wang (Emory CS 534)

Predicting **arrival-delay minutes (`ARR_DELAY`) one hour before scheduled departure** on the **Aeolus** dataset (2022 train / 2023 validation / 2024 held-out test) using a **3-Level Hierarchical Dual-Graph Spatio-Temporal Network (`HierDualFlightNet`)**.

---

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
