"""3-Level Hierarchical Dual-Graph Spatio-Temporal Network (HierDualFlightNet).

Pure-PyTorch implementation (zero PyG/DGL dependency issues on Google Colab) supporting
batched snapshot-shared forward passes:
  - Level 1 (Meso): Carrier-airport cells z_{c,a}(t) via SharedTemporalEncoder
  - Level 1 -> Level 2: Traffic- & attention-weighted bottom-up pooling to explicit
    Airport supernodes s_a(t) and Airline supernodes s_c(t) + leave-one-out airport peers
  - Level 2 (Macro): Dual-graph message passing on:
      * Graph 1: Airport Neighbor Graph G_apt (directed route volume + Haversine proximity)
      * Graph 2: Airline Flow Graph G_flow (directed carrier-specific inbound flows)
  - Level 2 -> Level 1: Top-down gated broadcast & residual fusion -> h_{c,a}(t)
  - Level 1 -> Level 0: Flight-level readout -> predicted ARR_DELAY (minutes)

Controlled ablation modes (identical backbone & readout):
  - `full`:         Full 3-level hierarchy + Graph 1 (G_apt) + Graph 2 (G_flow)
  - `airport_only`: Airport hierarchy + Graph 1 (G_apt) only
  - `airline_only`: Airline hierarchy + Graph 2 (G_flow) only
  - `flat_cell`:    Spotlight's original flat pairwise cell GNN (no Level-2 hierarchy/supernodes)
  - `no_graph`:     Shared temporal cell encoder only (no message passing)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from flight_delay.config import ModelConfig
from flight_delay.data.graph_builder import DualGraphBundle, rewire_directed_edges_degree_preserving
from flight_delay.models.temporal_encoder import SharedTemporalEncoder


def batched_scatter_softmax(
    scores: torch.Tensor,  # (B, E, H)
    dst_idx: torch.Tensor, # (E,)
    num_nodes: int,
) -> torch.Tensor:
    """Numerically stable segment-wise softmax over incoming edges for batched graphs."""
    B, E, H = scores.shape
    if E == 0:
        return scores
    idx = dst_idx.view(1, E, 1).expand(B, E, H)
    # Subtract per-destination max for numerical stability (in fp32 for AMP safety)
    scores_f32 = scores.float()
    max_per_dst = torch.full((B, num_nodes, H), -1e9, device=scores.device, dtype=torch.float32)
    max_per_dst.scatter_reduce_(1, idx, scores_f32, reduce="amax", include_self=True)
    exp_s = torch.exp(scores_f32 - max_per_dst.gather(1, idx))
    sum_exp = torch.zeros((B, num_nodes, H), device=scores.device, dtype=torch.float32)
    sum_exp.scatter_add_(1, idx, exp_s)
    denom = sum_exp.gather(1, idx).clamp_min(1e-9)
    return (exp_s / denom).to(scores.dtype)


class BatchedEdgeGATLayer(nn.Module):
    """Multi-head edge-aware GATv2 layer operating on batched `(B, N, d)` node tensors."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        edge_dim: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.lin_src = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_dst = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, hidden_dim, bias=False) if edge_dim > 0 else None
        self.attn_vec = nn.Parameter(torch.empty(1, 1, num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,                       # (B, N, d)
        edge_index: torch.Tensor,              # (2, E)
        edge_attr: Optional[torch.Tensor] = None,  # (E, edge_dim)
    ) -> torch.Tensor:
        B, N, d = x.shape
        E = edge_index.shape[1]
        if E == 0:
            return x

        src_idx, dst_idx = edge_index[0], edge_index[1]
        h_src = self.lin_src(x)[:, src_idx, :]  # (B, E, d)
        h_dst = self.lin_dst(x)[:, dst_idx, :]  # (B, E, d)

        if self.lin_edge is not None and edge_attr is not None:
            e_feat = self.lin_edge(edge_attr).unsqueeze(0)  # (1, E, d)
            msg_in = F.leaky_relu(h_src + h_dst + e_feat, negative_slope=0.2)
        else:
            msg_in = F.leaky_relu(h_src + h_dst, negative_slope=0.2)

        msg_heads = msg_in.view(B, E, self.num_heads, self.head_dim)
        scores = (msg_heads * self.attn_vec).sum(dim=-1)  # (B, E, H)
        alpha = self.dropout(batched_scatter_softmax(scores, dst_idx, N))

        val_heads = h_src.view(B, E, self.num_heads, self.head_dim)
        weighted = (val_heads * alpha.unsqueeze(-1)).reshape(B, E, d)

        agg = torch.zeros((B, N, d), device=x.device, dtype=weighted.dtype)
        agg.scatter_add_(1, dst_idx.view(1, E, 1).expand(B, E, d), weighted)
        return self.norm(x + self.dropout(self.out_proj(agg)))


class HierarchicalBottomUpPool(nn.Module):
    """Traffic- and attention-weighted pooling from Level-1 cells to Level-2 parent supernodes.

    Also supports leave-one-out pooling so each cell sees other members of its parent
    without self-leakage (matching spotlight's 'Other carriers, same airport').
    """

    def __init__(self, hidden_dim: int, weighted: bool = True) -> None:
        super().__init__()
        self.weighted = weighted
        if weighted:
            self.score_proj = nn.Linear(hidden_dim, hidden_dim)
            self.score_vec = nn.Linear(hidden_dim, 1, bias=False)
            self.vol_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        z: torch.Tensor,                      # (B, V, d)
        parent_ids: torch.Tensor,             # (V,) in [0, P)
        cell_log_vol: torch.Tensor,           # (V,)
        num_parents: int,
        return_leave_one_out: bool = False,
        active_mask: Optional[torch.Tensor] = None,  # (B, V) bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, V, d = z.shape
        idx = parent_ids.view(1, V).expand(B, V)
        if self.weighted:
            logits = self.score_vec(torch.tanh(self.score_proj(z))).squeeze(-1)
            logits = (logits + self.vol_scale * cell_log_vol.unsqueeze(0)).float()
            if active_mask is not None:
                logits = logits.masked_fill(~active_mask, -1e4)
            max_p = torch.full((B, num_parents), -1e9, device=z.device, dtype=torch.float32)
            max_p.scatter_reduce_(1, idx, logits, reduce="amax", include_self=True)
            w_unnorm = torch.exp((logits - max_p.gather(1, idx)).clamp(-30.0, 0.0))
        else:
            w_unnorm = z.new_ones((B, V), dtype=torch.float32)
        if active_mask is not None:
            w_unnorm = w_unnorm * active_mask

        sum_w = torch.zeros((B, num_parents), device=z.device, dtype=torch.float32)
        sum_w.scatter_add_(1, idx, w_unnorm)

        # Parent supernode state: s_p = sum_{v in p} w_v z_v / sum_{v in p} w_v (0 if no active cells)
        wz = w_unnorm.unsqueeze(-1) * z.float()  # (B, V, d)
        sum_wz = torch.zeros((B, num_parents, d), device=z.device, dtype=torch.float32)
        sum_wz.scatter_add_(1, idx.unsqueeze(-1).expand(B, V, d), wz)
        has_active_parent = (sum_w > 1e-6).unsqueeze(-1).to(z.dtype)
        parent_state = (sum_wz / sum_w.unsqueeze(-1).clamp_min(1e-6)).to(z.dtype) * has_active_parent

        if not return_leave_one_out:
            return parent_state, None

        # Leave-one-out peer state for each cell v: (sum_wz[p(v)] - w_v z_v) / (sum_w[p(v)] - w_v)
        p_sum_wz = sum_wz.gather(1, idx.unsqueeze(-1).expand(B, V, d))
        p_sum_w = sum_w.gather(1, idx)
        loo_num = p_sum_wz - wz
        loo_den = (p_sum_w - w_unnorm).unsqueeze(-1)
        has_peers = (loo_den > 1e-6).to(z.dtype)
        loo_state = (loo_num / loo_den.clamp_min(1e-6)).to(z.dtype) * has_peers
        return parent_state, loo_state


class HierDualFlightNet(nn.Module):
    """3-Level Hierarchical Dual-Graph Spatio-Temporal Network for Flight-Delay Prediction."""

    COMPONENT_MODES = ("full_no_gate", "full_mean_pool", "full_no_loo", "full_no_flow_gnn")
    VALID_MODES = ("full", "airport_only", "airline_only", "flat_cell", "no_graph", "rewired_graph") + COMPONENT_MODES

    def __init__(
        self,
        graph: DualGraphBundle,
        num_cell_features: int,
        num_flight_features: int,
        cfg: ModelConfig,
    ) -> None:
        super().__init__()
        if cfg.mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode {cfg.mode!r}; expected one of {self.VALID_MODES}")

        self.mode = cfg.mode
        self.hidden_dim = cfg.hidden_dim
        self.num_carriers = graph.num_carriers
        self.num_airports = graph.num_airports
        self.num_cells = graph.num_cells
        self.use_activity_mask = bool(getattr(cfg, "use_activity_mask", True))

        # Optionally rewire graphs preserving exact in/out degrees for topology control
        if self.mode == "rewired_graph":
            rewire_seed = int(getattr(cfg, "rewire_seed", 12345))
            apt_ei, apt_ea = rewire_directed_edges_degree_preserving(
                graph.apt_edge_index, graph.apt_edge_attr, graph.num_airports, seed=rewire_seed
            )
            flow_ei, flow_ea = rewire_directed_edges_degree_preserving(
                graph.flow_edge_index, graph.flow_edge_attr, graph.num_cells, seed=rewire_seed + 1
            )
        else:
            apt_ei, apt_ea = graph.apt_edge_index, graph.apt_edge_attr
            flow_ei, flow_ea = graph.flow_edge_index, graph.flow_edge_attr

        # Register frozen graphs & hierarchy incidence maps as non-trainable buffers
        self.register_buffer("apt_edge_index", torch.from_numpy(apt_ei))
        self.register_buffer("apt_edge_attr", torch.from_numpy(apt_ea))
        self.register_buffer("flow_edge_index", torch.from_numpy(flow_ei))
        self.register_buffer("flow_edge_attr", torch.from_numpy(flow_ea))
        self.register_buffer("cell_carrier_ids", torch.from_numpy(graph.cell_carrier_ids))
        self.register_buffer("cell_airport_ids", torch.from_numpy(graph.cell_airport_ids))
        self.register_buffer("cell_log_volume", torch.from_numpy(graph.cell_log_volume))
        self.register_buffer("flat_same_apt_edges", torch.from_numpy(graph.flat_same_apt_edges))
        self.register_buffer("flat_same_air_edges", torch.from_numpy(graph.flat_same_air_edges))

        d = cfg.hidden_dim

        # Level 1: Shared temporal encoder
        self.temporal_encoder = SharedTemporalEncoder(
            in_features=num_cell_features,
            hidden_dim=d,
            num_carriers=graph.num_carriers,
            num_airports=graph.num_airports,
            emb_dim_carrier=cfg.emb_dim_carrier,
            emb_dim_airport=cfg.emb_dim_airport,
            encoder_type=cfg.temporal_encoder,
            dropout=cfg.dropout,
        )

        dual_graph = self.mode in ("full", "rewired_graph") + self.COMPONENT_MODES
        self.use_apt = dual_graph or self.mode == "airport_only"
        self.use_air = dual_graph or self.mode == "airline_only"
        self.use_gates = self.mode != "full_no_gate"
        self.use_loo = self.mode != "full_no_loo"
        weighted_pool = self.mode != "full_mean_pool"

        # Only instantiate modules active in this ablation mode for accurate parameter accounting
        if self.use_apt:
            self.apt_pool = HierarchicalBottomUpPool(d, weighted_pool)
            self.apt_gnn_layers = nn.ModuleList([
                BatchedEdgeGATLayer(d, num_heads=cfg.num_heads, edge_dim=3, dropout=cfg.dropout)
                for _ in range(cfg.gnn_layers)
            ])
            self.apt_context_proj = nn.Linear(d * (2 if self.use_loo else 1), d)
            if self.use_gates:
                self.gate_apt = nn.Linear(d * 2, d)

        if self.use_air:
            self.air_pool = HierarchicalBottomUpPool(d, weighted_pool)
            self.flow_gnn_layers = nn.ModuleList([
                BatchedEdgeGATLayer(d, num_heads=cfg.num_heads, edge_dim=3, dropout=cfg.dropout)
                for _ in range(cfg.gnn_layers if self.mode != "full_no_flow_gnn" else 0)
            ])
            self.air_context_proj = nn.Linear(d * 2, d)
            if self.use_gates:
                self.gate_air = nn.Linear(d * 2, d)

        if self.use_apt or self.use_air:
            self.cell_norm = nn.LayerNorm(d)

        # Flat cell GNN layers (ONLY used in `flat_cell` ablation)
        if self.mode == "flat_cell":
            self.flat_apt_gnn = BatchedEdgeGATLayer(d, num_heads=cfg.num_heads, edge_dim=0, dropout=cfg.dropout)
            self.flat_air_gnn = BatchedEdgeGATLayer(d, num_heads=cfg.num_heads, edge_dim=0, dropout=cfg.dropout)
            self.flat_fuse = nn.Sequential(
                nn.Linear(d * 3, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )

        # Level 0: Flight-level target attribute encoder & prediction head
        self.flight_car_emb = nn.Embedding(graph.num_carriers, cfg.emb_dim_carrier)
        self.flight_apt_emb = nn.Embedding(graph.num_airports, cfg.emb_dim_airport)
        self.flight_attr_proj = nn.Sequential(
            nn.Linear(num_flight_features + cfg.emb_dim_carrier + 2 * cfg.emb_dim_airport, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # Readout concatenates: [h_{c,o}, h_{c,d}, s_o_tilde, s_d_tilde, s_c, phi(T_f)]
        readout_in = d * 6
        self.readout_mlp = nn.Sequential(
            nn.Linear(readout_in, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def encode_snapshots(
        self,
        cell_seq: torch.Tensor,
        return_gates: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Run Level 1 -> Level 2 -> Level 1 hierarchy + dual-graph propagation on `(B, V, K, F)`.

        Returns:
          - h_cell:  (B, V, d) updated carrier-airport cell states
          - s_apt:   (B, A, d) macro airport supernode states (zeroed if disabled in ablation)
          - s_air:   (B, C, d) macro airline supernode states (zeroed if disabled in ablation)
          - optionally `(g_apt_mean, g_air_mean)` of shape `(B, V)` if `return_gates=True`
        """
        B, V, _, F_c = cell_seq.shape
        d = self.hidden_dim

        # Stage 1: Shared temporal cell encoder
        z = self.temporal_encoder(cell_seq, self.cell_carrier_ids, self.cell_airport_ids)  # (B, V, d)

        zero_apt = torch.zeros((B, self.num_airports, d), device=z.device, dtype=z.dtype)
        zero_air = torch.zeros((B, self.num_carriers, d), device=z.device, dtype=z.dtype)
        zero_g = torch.zeros((B, V), device=z.device, dtype=torch.float32)

        if self.mode == "no_graph":
            return (z, zero_apt, zero_air, zero_g, zero_g) if return_gates else (z, zero_apt, zero_air)

        if self.mode == "flat_cell":
            m_apt = self.flat_apt_gnn(z, self.flat_same_apt_edges)
            m_air = self.flat_air_gnn(z, self.flat_same_air_edges)
            h_cell = self.flat_fuse(torch.cat([z, m_apt, m_air], dim=-1))
            return (h_cell, zero_apt, zero_air, zero_g, zero_g) if return_gates else (h_cell, zero_apt, zero_air)

        # Per-snapshot activity mask from observation mask channels (mask_arr, mask_dep, mask_overdue)
        active_mask: Optional[torch.Tensor] = None
        if self.use_activity_mask and F_c >= 12:
            active_mask = cell_seq[..., 9:12].sum(dim=(-1, -2)) > 0.0  # (B, V)

        # Stage 2 & 3 (Airport branch): Bottom-up pool -> Graph 1 (Airport Neighbor GNN)
        if self.use_apt:
            s_apt, loo_apt = self.apt_pool(
                z, self.cell_airport_ids, self.cell_log_volume,
                self.num_airports, return_leave_one_out=self.use_loo, active_mask=active_mask,
            )
            for layer in self.apt_gnn_layers:
                s_apt = layer(s_apt, self.apt_edge_index, self.apt_edge_attr)
            s_apt_bcast = s_apt[:, self.cell_airport_ids, :]
            apt_context = torch.cat([loo_apt, s_apt_bcast], dim=-1) if loo_apt is not None else s_apt_bcast
            u_apt = self.apt_context_proj(apt_context)
        else:
            s_apt = zero_apt
            u_apt = torch.zeros_like(z)

        # Stage 2 & 3 (Airline branch): Bottom-up pool + Graph 2 (Airline Flow GNN)
        if self.use_air:
            s_air, _ = self.air_pool(
                z, self.cell_carrier_ids, self.cell_log_volume,
                self.num_carriers, return_leave_one_out=False, active_mask=active_mask,
            )
            m_flow = z
            for layer in self.flow_gnn_layers:
                m_flow = layer(m_flow, self.flow_edge_index, self.flow_edge_attr)
            s_air_bcast = s_air[:, self.cell_carrier_ids, :]
            u_air = self.air_context_proj(torch.cat([m_flow, s_air_bcast], dim=-1))
        else:
            s_air = zero_air
            u_air = torch.zeros_like(z)

        # Stage 4: Top-down gated residual fusion
        delta = torch.zeros_like(z)
        g_apt_mean = zero_g
        g_air_mean = zero_g
        if not self.use_gates:
            delta = u_apt + u_air
            if return_gates:
                g_apt_mean = g_air_mean = torch.ones_like(zero_g)
        if self.use_apt and self.use_gates:
            g_apt = torch.sigmoid(self.gate_apt(torch.cat([z, u_apt], dim=-1)))
            delta = delta + g_apt * u_apt
            if return_gates:
                g_apt_mean = g_apt.float().mean(dim=-1)
        if self.use_air and self.use_gates:
            g_air = torch.sigmoid(self.gate_air(torch.cat([z, u_air], dim=-1)))
            delta = delta + g_air * u_air
            if return_gates:
                g_air_mean = g_air.float().mean(dim=-1)

        h_cell = self.cell_norm(z + delta)
        if return_gates:
            return h_cell, s_apt, s_air, g_apt_mean, g_air_mean
        return h_cell, s_apt, s_air

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_gates: bool = False,
    ):
        """Predict ARR_DELAY (minutes) for all flights in a snapshot-shared batch."""
        if return_gates:
            h_cell, s_apt, s_air, g_apt_mean, g_air_mean = self.encode_snapshots(
                batch["cell_seq"], return_gates=True
            )
        else:
            h_cell, s_apt, s_air = self.encode_snapshots(batch["cell_seq"], return_gates=False)

        f_snap = batch["flight_snap"]
        f_car = batch["flight_carrier"]
        f_ori = batch["flight_origin"]
        f_dst = batch["flight_dest"]
        f_oc = batch["flight_orig_cell"]
        f_dc = batch["flight_dest_cell"]

        # Parent supernode readouts (always defined for known airports/carriers)
        s_o = s_apt[f_snap, f_ori]
        s_d = s_apt[f_snap, f_dst]
        s_c = s_air[f_snap, f_car]

        # Origin & destination cell readouts (fallback gracefully to parent airport state if cell unseen)
        oc_valid = f_oc >= 0
        dc_valid = f_dc >= 0
        h_o = torch.where(
            oc_valid.unsqueeze(-1),
            h_cell[f_snap, f_oc.clamp_min(0)],
            s_o,
        )
        h_d = torch.where(
            dc_valid.unsqueeze(-1),
            h_cell[f_snap, f_dc.clamp_min(0)],
            s_d,
        )

        # Target flight attributes T_f
        t_feat = self.flight_attr_proj(torch.cat([
            batch["flight_num"],
            self.flight_car_emb(f_car),
            self.flight_apt_emb(f_ori),
            self.flight_apt_emb(f_dst),
        ], dim=-1))

        readout = torch.cat([h_o, h_d, s_o, s_d, s_c, t_feat], dim=-1)
        pred = self.readout_mlp(readout).squeeze(-1)

        if not return_gates:
            return pred

        nan_val = torch.tensor(float("nan"), device=pred.device, dtype=torch.float32)
        gates = {
            "orig_g_apt": torch.where(oc_valid, g_apt_mean[f_snap, f_oc.clamp_min(0)], nan_val),
            "orig_g_air": torch.where(oc_valid, g_air_mean[f_snap, f_oc.clamp_min(0)], nan_val),
            "dest_g_apt": torch.where(dc_valid, g_apt_mean[f_snap, f_dc.clamp_min(0)], nan_val),
            "dest_g_air": torch.where(dc_valid, g_air_mean[f_snap, f_dc.clamp_min(0)], nan_val),
        }
        return pred, gates
