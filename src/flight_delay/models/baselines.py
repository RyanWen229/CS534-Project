"""Matched-cutoff baselines for fair comparison against HierDualFlightNet.

All baselines receive the exact same chronological splits, 60-minute cutoff,
and causal history window:
  1. TabularMLPBaseline:   Target flight attrs + entity embeddings + matched history summaries
  2. AirportSTPNBaseline:  Pure airport-level spatiotemporal GNN (STPN / DST-GAT style,
                           no carrier-airport cells or airline graph)
  3. train_catboost_baseline: CatBoost regressor on identical tabular + history features
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn

from flight_delay.config import ModelConfig
from flight_delay.data.graph_builder import DualGraphBundle
from flight_delay.models.hierarchical_gnn import BatchedEdgeGATLayer


class TabularMLPBaseline(nn.Module):
    """Neural tabular baseline using flight attributes + matched causal history summaries."""

    def __init__(
        self,
        num_carriers: int,
        num_airports: int,
        num_flight_features: int,
        num_hist_features: int,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.car_emb = nn.Embedding(num_carriers, cfg.emb_dim_carrier)
        self.apt_emb = nn.Embedding(num_airports, cfg.emb_dim_airport)

        in_dim = num_flight_features + num_hist_features + cfg.emb_dim_carrier + 2 * cfg.emb_dim_airport
        d = cfg.hidden_dim * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.cat([
            batch["flight_num"],
            batch["flight_hist"],
            self.car_emb(batch["flight_carrier"]),
            self.apt_emb(batch["flight_origin"]),
            self.apt_emb(batch["flight_dest"]),
        ], dim=-1)
        return self.net(x).squeeze(-1)


class AirportSTPNBaseline(nn.Module):
    """Pure airport-level spatiotemporal GNN baseline (STPN / DST-GAT style).

    Collapses carrier-airport cells into airport-only temporal sequences BEFORE encoding,
    then runs a shared GRU + Airport Neighbor Graph (G_apt) GAT, completely ignoring
    carrier-level cells and the airline flow graph.
    """

    def __init__(
        self,
        graph: DualGraphBundle,
        num_cell_features: int,
        num_flight_features: int,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.num_airports = graph.num_airports
        self.hidden_dim = cfg.hidden_dim
        d = cfg.hidden_dim

        self.register_buffer("apt_edge_index", torch.from_numpy(graph.apt_edge_index))
        self.register_buffer("apt_edge_attr", torch.from_numpy(graph.apt_edge_attr))
        self.register_buffer("cell_airport_ids", torch.from_numpy(graph.cell_airport_ids))

        # Count cells per airport for mean pooling raw cell bins -> airport bins
        apt_counts = np.maximum(
            np.bincount(graph.cell_airport_ids, minlength=graph.num_airports), 1
        ).astype(np.float32)
        self.register_buffer("apt_cell_counts", torch.from_numpy(apt_counts))

        self.in_proj = nn.Sequential(
            nn.Linear(num_cell_features, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.apt_emb = nn.Embedding(graph.num_airports, cfg.emb_dim_airport)
        self.car_emb = nn.Embedding(graph.num_carriers, cfg.emb_dim_carrier)

        self.gnn_layers = nn.ModuleList([
            BatchedEdgeGATLayer(d, num_heads=cfg.num_heads, edge_dim=3, dropout=cfg.dropout)
            for _ in range(cfg.gnn_layers)
        ])

        self.head = nn.Sequential(
            nn.Linear(d * 2 + num_flight_features + cfg.emb_dim_carrier + 2 * cfg.emb_dim_airport, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        cell_seq = batch["cell_seq"]  # (B, V, K, F)
        B, V, K, F = cell_seq.shape
        A = self.num_airports

        # Collapse carrier-airport bins into airport-only bins
        apt_seq = torch.zeros((B, A, K, F), device=cell_seq.device, dtype=cell_seq.dtype)
        idx = self.cell_airport_ids.view(1, V, 1, 1).expand(B, V, K, F)
        apt_seq.scatter_add_(1, idx, cell_seq)
        apt_seq = apt_seq / self.apt_cell_counts.view(1, A, 1, 1)

        x = self.in_proj(apt_seq).reshape(B * A, K, self.hidden_dim)
        _, h_last = self.gru(x)
        h_apt = h_last.squeeze(0).reshape(B, A, self.hidden_dim)

        for layer in self.gnn_layers:
            h_apt = layer(h_apt, self.apt_edge_index, self.apt_edge_attr)

        f_snap = batch["flight_snap"]
        f_ori = batch["flight_origin"]
        f_dst = batch["flight_dest"]
        f_car = batch["flight_carrier"]

        feat = torch.cat([
            h_apt[f_snap, f_ori],
            h_apt[f_snap, f_dst],
            batch["flight_num"],
            self.car_emb(f_car),
            self.apt_emb(f_ori),
            self.apt_emb(f_dst),
        ], dim=-1)
        return self.head(feat).squeeze(-1)


def train_catboost_baseline(
    train_ds,
    val_ds,
    test_ds,
    iterations: int = 1200,
    depth: int = 8,
    learning_rate: float = 0.08,
    use_gpu: bool = False,
    seed: int = 42,
    loss_function: str = "MAE",
) -> Tuple[np.ndarray, np.ndarray]:
    """Train CatBoostRegressor on identical flight attributes + matched causal history summaries.

    Properly treats carrier, origin, and destination IDs as native categorical features.
    """
    try:
        from catboost import CatBoostRegressor, Pool
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "CatBoost and pandas are required to run the CatBoost baseline."
        ) from exc

    import gc

    def _make_pool(ds, label=None) -> "Pool":
        num = np.concatenate([ds.flight_num_feats, ds.flight_hist_feats], axis=1)
        cols = {
            "carrier": ds.flight_carrier_id.astype(np.int32),
            "origin": ds.flight_origin_id.astype(np.int32),
            "dest": ds.flight_dest_id.astype(np.int32),
        }
        for j in range(num.shape[1]):
            cols[f"f{j}"] = num[:, j]
        df = pd.DataFrame(cols)
        del num, cols
        pool = Pool(df, label=label, cat_features=[0, 1, 2])
        del df
        gc.collect()
        return pool

    tr_pool = _make_pool(train_ds, label=train_ds.flight_target)
    va_pool = _make_pool(val_ds, label=val_ds.flight_target_raw)

    loss_key = loss_function
    if loss_key.lower() == "huber":
        loss_key = "Huber:delta=15.0"

    kwargs = dict(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        loss_function=loss_key,
        eval_metric="MAE",
        random_seed=seed,
        task_type="GPU" if use_gpu else "CPU",
        allow_writing_files=False,
        verbose=200,
    )
    if use_gpu:
        kwargs["gpu_ram_part"] = 0.7
        kwargs["border_count"] = 128

    model = CatBoostRegressor(**kwargs)
    model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=100, verbose=200)
    val_pred = model.predict(va_pool).astype(np.float32)
    del tr_pool, va_pool
    gc.collect()

    te_pool = _make_pool(test_ds)
    test_pred = model.predict(te_pool).astype(np.float32)
    del te_pool
    gc.collect()
    return val_pred, test_pred
