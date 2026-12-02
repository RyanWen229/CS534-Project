# Local external baseline results (partial)

Generated: 2026-12-02T10:49:53.606124-05:00

Training base commit: `84a387c`; adapter code is included alongside this report.

2022 training / 2023 validation / 2024 held-out test; 60-minute cutoff. All results below cover 6,284,670 test flights with unclipped targets. Models are project adaptations, not original-paper reproductions.

| Adapter | Validation MAE | Test MAE | Test RMSE | Test P90 absolute error | Test F1 (>15 min) |
|---|---:|---:|---:|---:|---:|
| dst_gat_flight_adapter | 21.4938 | 22.3312 | 56.3019 | 44.1592 | 0.2845 |
| lstm_flight_adapter | 21.5120 | 22.3365 | 56.2287 | 43.6996 | 0.2843 |
| stpn_flight_adapter | 21.9588 | 22.7648 | 57.1598 | 44.7812 | 0.2090 |
| aeolus_chain_adapter | 22.5395 | 23.5467 | 58.2421 | 45.6941 | 0.0074 |
| sgdan_flightnumber_adapter | 22.6854 | 23.6529 | 58.1151 | 45.9475 | 0.1054 |

All regression errors are in minutes. Lower is better for MAE/RMSE/P90; higher is better for F1.

All scheduled neural adapters have completed training and test evaluation. SGDAN stopped normally at epoch 7 after four consecutive epochs without validation MAE improvement (patience = 4). Its best checkpoint, from epoch 3 (validation MAE 22.6854 minutes), was restored for test evaluation.

RF (`rf_matched_hist`) remains paused on CPU and has no completed test result. Validation-only results from incomplete training are excluded from this table.

No local full-model predictions are available, so paired bootstrap confidence intervals and significance claims are not included.

See [adapter definitions and deviations](../docs/paper_baselines.md) and [machine-readable results](external_baselines_local.json).

## Metric sources

- `runs/paper_baselines/dst_gat_flight_adapter/dst_gat_flight_adapter_test_metrics.json`
- `runs/paper_baselines/lstm_flight_adapter/lstm_flight_adapter_test_metrics.json`
- `runs/paper_baselines/stpn_flight_adapter/stpn_flight_adapter_test_metrics.json`
- `runs/paper_baselines/aeolus_chain_adapter/aeolus_chain_adapter_metrics.json`
- `runs/paper_baselines/sgdan_flightnumber_adapter/sgdan_flightnumber_adapter_metrics.json`
