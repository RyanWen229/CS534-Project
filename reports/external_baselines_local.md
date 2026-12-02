# Local external baseline results (partial)

Generated: 2026-12-02T00:19:33.170417-05:00

Training base commit: `84a387c`; adapter code is included alongside this report.

2022 training / 2023 validation / 2024 held-out test; 60-minute cutoff. All results below cover 6,284,670 test flights with unclipped targets. Models are project adaptations, not original-paper reproductions.

| Adapter | Validation MAE | Test MAE | Test RMSE | Test P90 absolute error | Test F1 (>15 min) |
|---|---:|---:|---:|---:|---:|
| dst_gat_flight_adapter | 21.4938 | 22.3312 | 56.3019 | 44.1592 | 0.2845 |
| lstm_flight_adapter | 21.5120 | 22.3365 | 56.2287 | 43.6996 | 0.2843 |
| stpn_flight_adapter | 21.9588 | 22.7648 | 57.1598 | 44.7812 | 0.2090 |
| aeolus_chain_adapter | 22.5395 | 23.5467 | 58.2421 | 45.6941 | 0.0074 |

All regression errors are in minutes. Lower is better for MAE/RMSE/P90; higher is better for F1.

SGDAN flight-number adaptation is still training; RF is paused. Validation-only results from incomplete training are excluded from this table.

No local full-model predictions are available, so paired bootstrap confidence intervals and significance claims are not included.

See [adapter definitions and deviations](../docs/paper_baselines.md) and [machine-readable results](external_baselines_local.json).

## Metric sources

- `runs/paper_baselines/dst_gat_flight_adapter/dst_gat_flight_adapter_test_metrics.json`
- `runs/paper_baselines/lstm_flight_adapter/lstm_flight_adapter_test_metrics.json`
- `runs/paper_baselines/stpn_flight_adapter/stpn_flight_adapter_test_metrics.json`
- `runs/paper_baselines/aeolus_chain_adapter/aeolus_chain_adapter_metrics.json`
