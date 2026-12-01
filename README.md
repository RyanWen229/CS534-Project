# Flight-Delay Prediction with Hierarchical Airport + Airline Context

**Authors:** Shenghan Wen, Oliver Sun, Zanxu Wang (Emory CS 534)

Predicting **arrival-delay minutes (`ARR_DELAY`) one hour before scheduled departure** on the **Aeolus** dataset (2022 train / 2023 validation / 2024 held-out test) using a **3-Level Hierarchical Dual-Graph Spatio-Temporal Network (`HierDualFlightNet`)**.

---

## 已验证的阶段流程

运行 `.venv/bin/python -u scripts/run_workflow.py --epochs 3`，串联真实 UTC 数据、测试、训练与八类模型。详见 [完整流程说明](docs/workflow_zh.md)。这是单种子一月开发流程，正式跨年测试仍待完成。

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


## Audited January pilot and project status


项目当前工作、结果与剩余事项见 [项目阶段工作说明](reports/project_status.md)。

当前执行方案以团队提供的 spotlight 为准：在计划起飞前一小时预测到达延误分钟数，评估机场与航司近期运行上下文的贡献。proposal.tex 保留旧方案，尚未同步为回归任务。

## 已实现

- 2022 年完整原始 CSV 下载与流式概况扫描。
- 机场 IANA 时区映射，UTC 事件时间重建与一致性检查。
- 连续两周、覆盖源文件中全部航司和机场的历史窗口；前两天用于预热。
- 起终点各自的 carrier–airport 状态，以及同机场其他航司、同航司其他机场的历史摘要。
- 1/3/6 小时内已观测起飞/到达次数、平均延误、观测掩码，以及逾期未起飞数量。
- 截止时间、分组、夏令时测试与线性回归流程验证。

## 复现

Python 3.9+，预处理和历史特征只使用标准库。线性模型另需 numpy、pandas、scikit-learn。

```sh
python3 scripts/prepare_history.py data/raw/flight_with_weather_2022.csv
python3 scripts/build_history_features.py data/processed/history_2022_jan.jsonl
python3 -m unittest discover -s tests -v
python3 scripts/pilot_regression.py
```

数据和中间特征通过 .gitignore 排除；核查报告保留在 reports/。数据获取入口和时间假设见 reports/spotlight_progress.md。原先的 sample_audit 与 data_readiness 是旧 proposal 阶段核查；其中二分类目标不再作为主任务。

## 当前基线与审计

基线依赖固定在 requirements-baselines.txt；本轮 NumPy 2.0.2 在本机产生矩阵运算警告，已切换到虚拟环境内的 1.26.4 并重新训练，运行时将 RuntimeWarning 当作错误。

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-baselines.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/audit_duplicates.py --database data/processed/duplicate_audit_fresh.sqlite
.venv/bin/python scripts/prepare_history.py data/raw/flight_with_weather_2022.csv
.venv/bin/python scripts/audit_window.py
.venv/bin/python scripts/build_history_features.py data/processed/history_2022_jan.jsonl
.venv/bin/python scripts/verify_history.py
.venv/bin/python -W error::RuntimeWarning scripts/run_baselines.py
.venv/bin/python scripts/summarize_baselines.py
.venv/bin/python -W error::RuntimeWarning scripts/validate_baselines.py
```

重复审计需要一个尚不存在的 SQLite 路径，避免混合不同扫描的数据。它会扫描全年原始 CSV，并记录当前 normalize 规则下窗口内的异常。

完整结果见 reports/baselines_january.md。CatBoost 与 one-hot MLP 均有五组匹配输入、三个随机种子；验证集用于早停，是开发结果。模型与逐航班预测保存在 data/processed/baselines/。

The hierarchical GNN implementation above and the January pilot are separate pipelines. The merged GNN has now passed tests and a three-epoch real January development run; see [workflow results](reports/workflow_january.md). Their time alignment, binning, loss, and clipping settings must be reconciled before comparing scores. See [merge notes](reports/merge_notes.md).
