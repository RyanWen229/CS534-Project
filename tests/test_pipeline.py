"""End-to-end verification tests for causal preprocessing, dual graphs, and all models."""

from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np
import torch

from flight_delay.config import ProjectConfig
from flight_delay.data.aeolus_schema import RawFlightRecords, generate_synthetic_aeolus
from flight_delay.data.dataset import SnapshotFlightDataset
from flight_delay.data.graph_builder import build_dual_graphs
from flight_delay.data.preprocessing import build_split_tensors, fit_entity_vocab
from flight_delay.models.baselines import AirportSTPNBaseline, TabularMLPBaseline
from flight_delay.models.hierarchical_gnn import HierDualFlightNet
from flight_delay.training.metrics import compute_regression_metrics, paired_weekly_bootstrap_ci
from flight_delay.training.trainer import evaluate_model, train_neural_model


def test_strict_causal_no_future_leakage() -> None:
    """Verify that mutating future arrivals/departures AFTER cutoff does NOT change cell_bins seen by earlier flights."""
    cfg = ProjectConfig()
    cfg.data.min_cell_flights = 2
    rec1 = generate_synthetic_aeolus(2022, num_days=5, num_airports=6, num_carriers=3, flights_per_day=80, seed=7)
    vocab = fit_entity_vocab(rec1, min_cell_flights=2)
    t1 = build_split_tensors(rec1, vocab, cfg.data, is_train=True)

    # Corrupt all flights in the second half of the timeline (future relative to day 1-2)
    mid_utc = float(np.median(rec1.sched_dep_utc))
    future_mask = rec1.sched_dep_utc > mid_utc + 180.0
    rec2 = RawFlightRecords(
        carrier=rec1.carrier.copy(),
        origin=rec1.origin.copy(),
        dest=rec1.dest.copy(),
        sched_dep_utc=rec1.sched_dep_utc.copy(),
        sched_arr_utc=rec1.sched_arr_utc.copy(),
        actual_dep_utc=np.where(future_mask, rec1.sched_dep_utc + 300.0, rec1.actual_dep_utc),
        actual_arr_utc=np.where(future_mask, rec1.sched_arr_utc + 300.0, rec1.actual_arr_utc),
        dep_delay=np.where(future_mask, 300.0, rec1.dep_delay).astype(np.float32),
        arr_delay=np.where(future_mask, 300.0, rec1.arr_delay).astype(np.float32),
        crs_elapsed=rec1.crs_elapsed.copy(),
        local_dep_min=rec1.local_dep_min.copy(),
        local_arr_min=rec1.local_arr_min.copy(),
        month=rec1.month.copy(),
        day_of_week=rec1.day_of_week.copy(),
        o_lat=rec1.o_lat.copy(),
        o_lon=rec1.o_lon.copy(),
        d_lat=rec1.d_lat.copy(),
        d_lon=rec1.d_lon.copy(),
    )
    t2 = build_split_tensors(rec2, vocab, cfg.data, is_train=True)

    # All bins strictly before mid_utc must be bit-for-bit identical!
    mid_bin = int(t1["cell_bins"].shape[0] // 2) - 4
    assert np.array_equal(t1["cell_bins"][:mid_bin], t2["cell_bins"][:mid_bin]), (
        "LEAKAGE DETECTED: future delay mutation altered earlier causal snapshot bins!"
    )
    print("[PASS] test_strict_causal_no_future_leakage")


def test_dual_graphs_and_all_models() -> None:
    """Verify dual-graph construction, snapshot batching, forward/backward pass for all 7 neural variants."""
    cfg = ProjectConfig()
    cfg.data.min_cell_flights = 2
    cfg.model.hidden_dim = 32
    cfg.model.num_heads = 4
    cfg.training.epochs = 2
    cfg.training.snapshots_per_batch = 8
    cfg.training.use_amp = False

    tr_rec = generate_synthetic_aeolus(2022, num_days=4, num_airports=8, num_carriers=3, flights_per_day=100, seed=11)
    va_rec = generate_synthetic_aeolus(2023, num_days=3, num_airports=8, num_carriers=3, flights_per_day=100, seed=12)

    vocab = fit_entity_vocab(tr_rec, min_cell_flights=2)
    graphs = build_dual_graphs(tr_rec, vocab, cfg.graph)

    assert graphs.apt_edge_index.shape[0] == 2 and graphs.apt_edge_index.shape[1] > 0
    assert graphs.flow_edge_index.shape[0] == 2 and graphs.flow_edge_index.shape[1] > 0
    assert graphs.num_cells == vocab.num_cells

    tr_ds = SnapshotFlightDataset(build_split_tensors(tr_rec, vocab, cfg.data, is_train=True), cfg.data.lookback_bins)
    va_ds = SnapshotFlightDataset(build_split_tensors(va_rec, vocab, cfg.data, is_train=False), cfg.data.lookback_bins)

    batch = next(tr_ds.iter_batches(snapshots_per_batch=4, shuffle=False))

    # Test all 5 HierDualFlightNet ablation modes
    for mode in HierDualFlightNet.VALID_MODES:
        cfg.model.mode = mode
        model = HierDualFlightNet(graphs, tr_ds.num_cell_features, tr_ds.num_flight_features, cfg.model)
        pred = model(batch)
        assert pred.shape == batch["target"].shape, f"Shape mismatch in mode={mode}"
        assert torch.isfinite(pred).all(), f"Non-finite prediction in mode={mode}"
        loss = torch.nn.functional.huber_loss(pred, batch["target"])
        loss.backward()
        print(f"[PASS] HierDualFlightNet(mode={mode!r}) forward+backward OK | params={sum(p.numel() for p in model.parameters()):,}")

    # Test matched neural baselines
    for name, model in [
        ("AirportSTPNBaseline", AirportSTPNBaseline(graphs, tr_ds.num_cell_features, tr_ds.num_flight_features, cfg.model)),
        ("TabularMLPBaseline", TabularMLPBaseline(graphs.num_carriers, graphs.num_airports, tr_ds.num_flight_features, tr_ds.num_hist_features, cfg.model)),
    ]:
        pred = model(batch)
        assert pred.shape == batch["target"].shape
        assert torch.isfinite(pred).all()
        torch.nn.functional.huber_loss(pred, batch["target"]).backward()
        print(f"[PASS] {name} forward+backward OK")

    # End-to-end 2-epoch training + evaluation + bootstrap CI check
    with tempfile.TemporaryDirectory() as tmp:
        cfg.model.mode = "full"
        full_model = HierDualFlightNet(graphs, tr_ds.num_cell_features, tr_ds.num_flight_features, cfg.model)
        summary = train_neural_model(
            full_model, tr_ds, va_ds, cfg.training, Path(tmp), run_name="full_smoke", device=torch.device("cpu")
        )
        metrics, y_pred, y_true, weeks = evaluate_model(full_model, va_ds, torch.device("cpu"), use_amp=False)
        assert np.isfinite(metrics["mae"]) and np.isfinite(metrics["rmse"])
        ci = paired_weekly_bootstrap_ci(y_true, y_pred, np.zeros_like(y_pred), weeks, n_boot=50)
        assert len(ci["delta_mae"]) == 3
        print(f"[PASS] End-to-end trainer + eval OK | val_MAE={metrics['mae']:.2f}m | params={summary['num_params']:,}")


if __name__ == "__main__":
    test_strict_causal_no_future_leakage()
    test_dual_graphs_and_all_models()
    print("\nALL TESTS PASSED!")


def test_record_index_preserves_target_identity() -> None:
    """Row IDs must survive eligibility filtering for chronological bridge splits."""
    cfg = ProjectConfig()
    records = generate_synthetic_aeolus(2022, num_days=3, num_airports=4, num_carriers=2, flights_per_day=20, seed=99)
    vocab = fit_entity_vocab(records, min_cell_flights=1)
    records.arr_delay[0] = np.nan
    tensors = build_split_tensors(records, vocab, cfg.data, is_train=False)
    index = tensors['flight_record_index']
    assert 0 not in index
    assert len(np.unique(index)) == len(index)
    assert np.array_equal(tensors['flight_target'], records.arr_delay[index])


def test_activity_masking_and_gates_and_rewired_control() -> None:
    """Verify activity-masked pooling zeroes inactive cells, gates are in [0,1], and rewiring preserves degrees."""
    from flight_delay.data.graph_builder import rewire_directed_edges_degree_preserving
    from flight_delay.models.hierarchical_gnn import HierarchicalBottomUpPool

    # 1) Activity-masked pooling: completely inactive parent must yield exact zeros (no NaN)
    pool = HierarchicalBottomUpPool(hidden_dim=8)
    z = torch.randn(2, 4, 8)
    parent_ids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    log_vol = torch.tensor([5.0, 4.0, 3.0, 2.0])
    # Parent 0 has only cell 0 active; Parent 1 has NO active cells
    active = torch.tensor([[True, False, False, False], [True, True, False, False]])
    s_parent, loo = pool(z, parent_ids, log_vol, num_parents=2, return_leave_one_out=True, active_mask=active)
    assert torch.isfinite(s_parent).all() and torch.isfinite(loo).all()
    assert torch.allclose(s_parent[:, 1, :], torch.zeros(2, 8))
    # For batch 0, cell 0 has no active peers -> LOO must be zero
    assert torch.allclose(loo[0, 0, :], torch.zeros(8))

    # 2) Degree-preserving rewiring must preserve exact in- and out-degrees
    cfg = ProjectConfig()
    cfg.data.min_cell_flights = 2
    rec = generate_synthetic_aeolus(2022, num_days=4, num_airports=10, num_carriers=3, flights_per_day=120, seed=21)
    vocab = fit_entity_vocab(rec, min_cell_flights=2)
    graphs = build_dual_graphs(rec, vocab, cfg.graph)
    rw_ei, rw_ea = rewire_directed_edges_degree_preserving(
        graphs.apt_edge_index, graphs.apt_edge_attr, graphs.num_airports, seed=77
    )
    assert rw_ei.shape == graphs.apt_edge_index.shape
    assert rw_ea.shape == graphs.apt_edge_attr.shape
    orig_out = np.bincount(graphs.apt_edge_index[0], minlength=graphs.num_airports)
    orig_in = np.bincount(graphs.apt_edge_index[1], minlength=graphs.num_airports)
    rw_out = np.bincount(rw_ei[0], minlength=graphs.num_airports)
    rw_in = np.bincount(rw_ei[1], minlength=graphs.num_airports)
    assert np.array_equal(orig_out, rw_out) and np.array_equal(orig_in, rw_in)
    assert not np.any(rw_ei[0] == rw_ei[1])

    # 3) Gate extraction returns bounded [0,1] gates on valid cells
    tr_ds = SnapshotFlightDataset(build_split_tensors(rec, vocab, cfg.data, is_train=True), cfg.data.lookback_bins)
    batch = next(tr_ds.iter_batches(snapshots_per_batch=4, shuffle=False))
    cfg.model.mode = "full"
    cfg.model.hidden_dim = 16
    cfg.model.num_heads = 2
    model = HierDualFlightNet(graphs, tr_ds.num_cell_features, tr_ds.num_flight_features, cfg.model)
    pred, gates = model(batch, return_gates=True)
    assert pred.shape == batch["target"].shape
    for k in ("orig_g_apt", "orig_g_air", "dest_g_apt", "dest_g_air"):
        v = gates[k]
        finite = v[torch.isfinite(v)]
        assert len(finite) > 0
        assert (finite >= 0.0).all() and (finite <= 1.0).all()
