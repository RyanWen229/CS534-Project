# Paper baseline integrations

These adapters evaluate paper-backed airport encoders on **our flight-level
arrival-delay task**. They are not claims to reproduce the papers' original
datasets, targets, losses or results.

| Run name | Encoder source | Changes for our benchmark |
|---|---|---|
| `stpn_flight_adapter` | [Kaimaoge/STPN, model.py](https://github.com/Kaimaoge/STPN/blob/main/model.py) | Author backbone, CUDA portability fixes, 12 history channels, three frozen route/reverse-route/geographic supports, relative time positions, weather off, common flight readout |
| `lstm_flight_adapter` | [junzis/atdelay, airport_delay_lstm.ipynb](https://github.com/junzis/atdelay/blob/main/airport_delay_lstm.ipynb) | PyTorch port: two 200-unit LSTMs, linear 200/100 dense layers, 0.25 dropout, common flight readout |
| `dst_gat_flight_adapter` | [junzis/atdelay, network_delay_gnn.ipynb](https://github.com/junzis/atdelay/blob/main/network_delay_gnn.ipynb) | PyTorch port: 10 concatenated 10-channel GAT heads per history bin, two 60-unit LSTMs, linear dense layer; frozen benchmark graph replaces dynamic throughput adjacency; common flight readout |
| `rf_matched_hist` | Project RF control | One-hot entities plus matched history; **not** the Sun et al. paper RF |
| `aeolus_chain_adapter` | [Aeolus Chain_exp/LSTM.ipynb](https://github.com/Flnny/Delay-data/blob/main/exp/Chain_exp/LSTM.ipynb) | Two 32-unit LSTMs, 0.2 inter-layer dropout; schedule-only inputs; arrival-delay regression replaces classification |
| `sgdan_flightnumber_adapter` | Independent implementation inspired by [SGDAN, Sensors 2020](https://www.mdpi.com/1424-8220/20/22/6433) | Gated multi-head neighbor attention, meta-path attention and sequence attention; bounded schedule neighborhoods and flight-number histories replace original data/aircraft histories |

All airport adapters use the same mean-over-carrier-cell pooling as the existing
airport proxy. This is a benchmark input adapter, not a count-weighted
reconstruction of original airport statistics. Flight readouts use origin and
destination states, schedule features and entity embeddings. Default training
uses the project's Huber loss, train-only target clipping and 2023 validation
early stopping; `--loss mse` enables a squared-error comparison. Test targets
are always unclipped and all cached test flights are scored.

## Run

```bash
# Download once; loader verifies the SHA-256 before executing the author code.
.venv/bin/python scripts/run_paper_baselines.py --fetch-stpn

# All three, sequentially; checkpoints/configurations/results in separate folders.
.venv/bin/python -u scripts/run_paper_baselines.py \
    --models stpn lstm dst_gat --data-dir data/processed_60m \
    --save-dir runs/paper_baselines --epochs 15 --patience 4

# Feed the sorted dataset-order predictions into the existing comparison suite.
.venv/bin/python scripts/evaluate_external_preds.py \
    --name stpn_flight_adapter \
    --test-preds runs/paper_baselines/stpn_flight_adapter/test_preds.npy \
    --val-preds runs/paper_baselines/stpn_flight_adapter/val_preds.npy \
    --data-dir data/processed_60m --runs-dir runs/cross_year_60m
```

Repeat the evaluation command with the other run names. Weekly paired bootstrap
confidence intervals are available only when `full_test_preds.npz` is present
in the comparison output directory. No full-model predictions were shipped in
Git, so a local baseline run alone cannot produce those intervals.

To collect all six local runs automatically as they finish:

```bash
.venv/bin/python -u scripts/collect_external_baselines.py --wait
```

Progress is recorded in `runs/cross_year_60m/external_collection_status.json`.
This collector waits for completed outputs; it does not start training jobs.

The STPN source is kept in ignored `data/external_sources/`, not redistributed
as project code. Expected SHA-256:
`8bc077289f3f96c1686f25d1fe0aa71497cf0bf50ab4fbb82aa1a90ebf759809`.
Its only source patches remove two hard-coded CUDA placements. The model,
training configuration and input adaptation remain explicit in provenance.
The final layer's unused residual/PReLU parameters are frozen.
BatchNorm inputs and backward gradients are made contiguous to work around
PyTorch 2.8 Metal stride errors; this does not change BatchNorm's equations.
Completed training summaries restore the best checkpoint on rerun. Interrupted
training restarts that model; optimizer/epoch resume is not implemented.

### Apple Silicon GPU

Both neural runners accept `--device mps`; `auto` chooses CUDA, then MPS, then
CPU. macOS sandbox access can hide the GPU even when Metal hardware is present.
The M5 GPU was verified with complete small-data training/evaluation of the
adapters. Full-data throughput still depends on model and batch size.

```bash
# Run the unfinished neural jobs one at a time on Metal.
.venv/bin/python -u scripts/run_local_gpu_suite.py
```

The queue records `runs/local_gpu_status.json` and `runs/local_gpu_suite.log`.
It reuses the completed Aeolus chain results and excludes the paused CPU RF.
scikit-learn RF cannot be moved directly to Apple Metal. GPU use can still
cause heat and battery drain; it is not remote execution.

## Flight-number sequence adaptations

```bash
# Align raw carrier/flight-number/date identifiers with every cached target row.
.venv/bin/python -u scripts/prepare_chain_baseline.py
.venv/bin/python -u scripts/prepare_sgdan_neighbors.py
.venv/bin/python -u scripts/run_chain_baseline.py --model aeolus_chain
.venv/bin/python -u scripts/run_chain_baseline.py --model sgdan_flightnumber

# Chain runner exports raw-NPZ order, unlike the airport runner.
.venv/bin/python scripts/evaluate_external_preds.py \
    --name aeolus_chain_adapter --order raw_npz \
    --test-preds runs/paper_baselines/aeolus_chain_adapter/test_preds.npy \
    --val-preds runs/paper_baselines/aeolus_chain_adapter/val_preds.npy
```

The chain sidecar validates carrier, airports, scheduled UTC and targets against
the raw-order caches before saving any indices. Grouping matches the public
Aeolus constructor: `(carrier, flight_number, local_date)`. Histories contain
up to six earlier-scheduled flights including the target; every target remains
in evaluation, even when no predecessor exists. Inputs are only schedule
attributes and frozen entity embeddings. No realized delays or weather from
any flight enter either sequence model. Unknown aircraft IDs are not inferred.

SGDAN neighborhoods use up to eight earlier-scheduled flights sharing the
origin or destination within the scheduled-departure UTC hour, plus a self
edge. The destination path uses that same departure-hour grouping, not arrival
hour. All graph inputs are scheduled attributes assumed known at cutoff;
historical outcome signals are omitted. This bounded neighborhood definition,
linear gate controller, flight-number sequence and regression head are explicit
deviations from the paper, so report the complete adapter name in tables.

## Limits on original-paper reproduction

**SGDAN:** [Guo et al., Sensors 2020](https://www.mdpi.com/1424-8220/20/22/6433)
uses shared-airport flight neighborhoods and same-aircraft predecessor flights.
Our CSV headers contain no aircraft/tail identifier, and snapshot caches contain
neither individual flight neighborhoods nor aircraft chains. The independent
flight-number adaptation above is runnable, but a faithful SGDAN integration
requires those inputs, followed by a documented adaptation from departure delay
at three hours to arrival delay at one hour.

**Aeolus chain models:** the [author's constructor](https://github.com/Flnny/Delay-data/blob/main/Datasets/Flight_chain.py)
groups by carrier, flight number and date (not aircraft ID). Those fields exist
in raw CSVs but flight number is absent from the current snapshot caches. Its
constructor also uses weather and different splits. The new sidecar and
sequence trainer adapt those inputs and tasks explicitly. Do not report the
airport LSTM above as an Aeolus flight-chain reproduction.
