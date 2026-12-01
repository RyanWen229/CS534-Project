"""Training-only dual-graph and hierarchy incidence builder.

Constructs TWO domain-grounded graphs + explicit 3-level hierarchy incidence maps
strictly from training-period schedules & coordinates (no delay labels used):

1. Graph 1 — Airport Neighbor Graph (G_apt):
   Directed edges (a' -> a) connecting neighboring airports via top-k inbound
   scheduled route volume AND/OR geographic proximity (Haversine distance).
2. Graph 2 — Airline Flow Graph (G_flow):
   Directed carrier-specific edges ((c, a') -> (c, a)) weighted by airline c's
   inbound flight flow from airport a' to airport a.
3. Hierarchy Incidence Maps:
   - cell_to_airport: (num_cells,) mapping each carrier-airport cell to its Airport supernode
   - cell_to_carrier: (num_cells,) mapping each carrier-airport cell to its Airline supernode
   - Flat pairwise cliques (for the controlled `flat_cell` ablation matching the original spotlight)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import numpy as np

from flight_delay.config import GraphConfig
from flight_delay.data.aeolus_schema import RawFlightRecords, haversine_km
from flight_delay.data.preprocessing import EntityVocab, _map_strings


@dataclass
class DualGraphBundle:
    """Frozen graph topologies and hierarchy incidence tensors."""

    # Graph 1: Airport Neighbor Graph G_apt
    apt_edge_index: np.ndarray     # int64 (2, E_apt) [src, dst]
    apt_edge_attr: np.ndarray      # float32 (E_apt, 3) [log1p_vol, geo_rbf, is_route]

    # Graph 2: Airline Flow Graph G_flow (directed carrier flows on cell nodes)
    flow_edge_index: np.ndarray    # int64 (2, E_flow) [src_cell, dst_cell]
    flow_edge_attr: np.ndarray     # float32 (E_flow, 3) [log1p_vol, inbound_share, mean_elapsed_hr]

    # Explicit 3-level hierarchy incidence maps
    cell_carrier_ids: np.ndarray   # int64 (num_cells,)
    cell_airport_ids: np.ndarray   # int64 (num_cells,)
    cell_log_volume: np.ndarray    # float32 (num_cells,) training volume prior for pooling

    # Flat pairwise cell edges (ONLY used by the `flat_cell` ablation to test advisor's critique)
    flat_same_apt_edges: np.ndarray  # int64 (2, E_same_apt)
    flat_same_air_edges: np.ndarray  # int64 (2, E_same_air)

    num_carriers: int
    num_airports: int
    num_cells: int

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            apt_edge_index=self.apt_edge_index,
            apt_edge_attr=self.apt_edge_attr,
            flow_edge_index=self.flow_edge_index,
            flow_edge_attr=self.flow_edge_attr,
            cell_carrier_ids=self.cell_carrier_ids,
            cell_airport_ids=self.cell_airport_ids,
            cell_log_volume=self.cell_log_volume,
            flat_same_apt_edges=self.flat_same_apt_edges,
            flat_same_air_edges=self.flat_same_air_edges,
            meta=np.array([self.num_carriers, self.num_airports, self.num_cells], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path) -> "DualGraphBundle":
        d = np.load(path)
        meta = d["meta"]
        return cls(
            apt_edge_index=d["apt_edge_index"],
            apt_edge_attr=d["apt_edge_attr"],
            flow_edge_index=d["flow_edge_index"],
            flow_edge_attr=d["flow_edge_attr"],
            cell_carrier_ids=d["cell_carrier_ids"],
            cell_airport_ids=d["cell_airport_ids"],
            cell_log_volume=d["cell_log_volume"],
            flat_same_apt_edges=d["flat_same_apt_edges"],
            flat_same_air_edges=d["flat_same_air_edges"],
            num_carriers=int(meta[0]),
            num_airports=int(meta[1]),
            num_cells=int(meta[2]),
        )


def build_dual_graphs(
    train_records: RawFlightRecords,
    vocab: EntityVocab,
    cfg: GraphConfig,
) -> DualGraphBundle:
    """Build frozen Airport Neighbor Graph, Airline Flow Graph, and hierarchy maps on training data."""
    A = vocab.num_airports
    C = vocab.num_carriers
    V = vocab.num_cells

    c_ids = _map_strings(train_records.carrier, vocab.carrier_to_id)
    o_ids = _map_strings(train_records.origin, vocab.airport_to_id)
    d_ids = _map_strings(train_records.dest, vocab.airport_to_id)
    valid = (c_ids >= 0) & (o_ids >= 0) & (d_ids >= 0) & (o_ids != d_ids)

    c_v = c_ids[valid]
    o_v = o_ids[valid]
    d_v = d_ids[valid]
    elap_v = train_records.crs_elapsed[valid]

    # ------------------------------------------------------------------
    # Graph 1: Airport Neighbor Graph G_apt (directed route volume + geo)
    # ------------------------------------------------------------------
    route_vol = np.zeros((A, A), dtype=np.float32)
    np.add.at(route_vol, (o_v, d_v), 1.0)

    lats = vocab.airport_coords[:, 0]
    lons = vocab.airport_coords[:, 1]
    dist_mat = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :]).astype(np.float32)
    np.fill_diagonal(dist_mat, np.inf)

    apt_srcs, apt_dsts, apt_attrs = [], [], []
    for dst in range(A):
        # Top-k inbound routes into dst
        in_vols = route_vol[:, dst]
        route_nbrs = set(np.argsort(-in_vols)[: cfg.airport_top_k_routes].tolist())
        route_nbrs = {s for s in route_nbrs if in_vols[s] > 0}
        # Geographic neighbors within radius
        geo_nbrs = set(np.where(dist_mat[:, dst] <= cfg.airport_geo_radius_km)[0].tolist())
        nbrs = sorted(route_nbrs | geo_nbrs)
        for src in nbrs:
            if src == dst:
                continue
            vol = float(in_vols[src])
            geo_w = float(np.exp(-dist_mat[src, dst] / max(cfg.airport_geo_sigma_km, 1.0)))
            is_route = 1.0 if vol > 0.0 else 0.0
            apt_srcs.append(src)
            apt_dsts.append(dst)
            apt_attrs.append([np.log1p(vol) / 10.0, geo_w, is_route])

    if apt_srcs:
        apt_edge_index = np.array([apt_srcs, apt_dsts], dtype=np.int64)
        apt_edge_attr = np.array(apt_attrs, dtype=np.float32)
    else:
        apt_edge_index = np.zeros((2, 0), dtype=np.int64)
        apt_edge_attr = np.zeros((0, 3), dtype=np.float32)

    # ------------------------------------------------------------------
    # Graph 2: Airline Flow Graph G_flow (directed carrier flows on cells)
    # ------------------------------------------------------------------
    cell_lut = np.full(C * A, -1, dtype=np.int64)
    for cid_idx, (c_id, a_id) in enumerate(vocab.cells):
        cell_lut[c_id * A + a_id] = cid_idx

    src_cell = cell_lut[c_v * A + o_v]
    dst_cell = cell_lut[c_v * A + d_v]
    flow_valid = (src_cell >= 0) & (dst_cell >= 0) & (src_cell != dst_cell)

    sc = src_cell[flow_valid]
    dc = dst_cell[flow_valid]
    el = elap_v[flow_valid]

    # Aggregate directed (src_cell -> dst_cell) flow volume and mean elapsed time
    pair_key = sc * V + dc
    uniq_pairs, inv, counts = np.unique(pair_key, return_inverse=True, return_counts=True)
    elap_sum = np.zeros(len(uniq_pairs), dtype=np.float64)
    np.add.at(elap_sum, inv, el.astype(np.float64))
    mean_elap = (elap_sum / np.maximum(counts, 1)).astype(np.float32)

    # Group by dst_cell and keep top-k inbound flows per cell
    p_src = uniq_pairs // V
    p_dst = uniq_pairs % V

    in_by_dst: Dict[int, list] = {}
    for s_i, d_i, cnt, mel in zip(p_src.tolist(), p_dst.tolist(), counts.tolist(), mean_elap.tolist()):
        in_by_dst.setdefault(d_i, []).append((cnt, s_i, mel))

    flow_srcs, flow_dsts, flow_attrs = [], [], []
    for d_i, edges in in_by_dst.items():
        edges.sort(key=lambda x: -x[0])
        total_in = float(sum(e[0] for e in edges))
        for cnt, s_i, mel in edges[: cfg.airline_top_k_flows]:
            flow_srcs.append(s_i)
            flow_dsts.append(d_i)
            flow_attrs.append([
                np.log1p(float(cnt)) / 10.0,
                float(cnt) / max(total_in, 1.0),
                mel / 120.0,
            ])

    if flow_srcs:
        flow_edge_index = np.array([flow_srcs, flow_dsts], dtype=np.int64)
        flow_edge_attr = np.array(flow_attrs, dtype=np.float32)
    else:
        flow_edge_index = np.zeros((2, 0), dtype=np.int64)
        flow_edge_attr = np.zeros((0, 3), dtype=np.float32)

    # ------------------------------------------------------------------
    # Flat pairwise clique edges (for controlled `flat_cell` ablation)
    # ------------------------------------------------------------------
    same_apt_s, same_apt_d = [], []
    for aid in range(A):
        members = np.where(vocab.cell_airport_ids == aid)[0].tolist()
        for i in members:
            for j in members:
                if i != j:
                    same_apt_s.append(i)
                    same_apt_d.append(j)

    same_air_s, same_air_d = [], []
    for cid in range(C):
        members = np.where(vocab.cell_carrier_ids == cid)[0].tolist()
        # Cap degree if huge to keep flat baseline memory bounded
        if len(members) > 40:
            # Keep top-40 busiest stations for clique
            vols = vocab.cell_train_counts[members]
            top_m = [members[idx] for idx in np.argsort(-vols)[:40]]
            for i in members:
                for j in top_m:
                    if i != j:
                        same_air_s.append(j)
                        same_air_d.append(i)
        else:
            for i in members:
                for j in members:
                    if i != j:
                        same_air_s.append(i)
                        same_air_d.append(j)

    flat_same_apt = np.array([same_apt_s, same_apt_d], dtype=np.int64) if same_apt_s else np.zeros((2, 0), dtype=np.int64)
    flat_same_air = np.array([same_air_s, same_air_d], dtype=np.int64) if same_air_s else np.zeros((2, 0), dtype=np.int64)

    return DualGraphBundle(
        apt_edge_index=apt_edge_index,
        apt_edge_attr=apt_edge_attr,
        flow_edge_index=flow_edge_index,
        flow_edge_attr=flow_edge_attr,
        cell_carrier_ids=vocab.cell_carrier_ids.astype(np.int64),
        cell_airport_ids=vocab.cell_airport_ids.astype(np.int64),
        cell_log_volume=np.log1p(vocab.cell_train_counts).astype(np.float32),
        flat_same_apt_edges=flat_same_apt,
        flat_same_air_edges=flat_same_air,
        num_carriers=C,
        num_airports=A,
        num_cells=V,
    )


def rewire_directed_edges_degree_preserving(
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    num_nodes: int,
    seed: int = 12345,
    swaps_per_edge: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Maslov-Sneppen directed degree-preserving edge rewiring.

    Preserves exact in-degree and out-degree of every node while randomizing
    which pairs of nodes are connected (avoiding self-loops and parallel edges).
    """
    E = int(edge_index.shape[1])
    if E < 2:
        return edge_index.copy(), edge_attr.copy()

    rng = np.random.default_rng(seed)
    srcs = edge_index[0].astype(np.int64).copy()
    dsts = edge_index[1].astype(np.int64).copy()
    edge_set = set(zip(srcs.tolist(), dsts.tolist()))

    n_attempts = E * swaps_per_edge
    # Pre-draw random edge index pairs for speed
    idx_a = rng.integers(0, E, size=n_attempts)
    idx_b = rng.integers(0, E, size=n_attempts)

    for k in range(n_attempts):
        i = int(idx_a[k])
        j = int(idx_b[k])
        if i == j:
            continue
        u1, v1 = int(srcs[i]), int(dsts[i])
        u2, v2 = int(srcs[j]), int(dsts[j])
        if u1 == u2 or v1 == v2 or u1 == v2 or u2 == v1:
            continue
        if (u1, v2) in edge_set or (u2, v1) in edge_set:
            continue
        edge_set.remove((u1, v1))
        edge_set.remove((u2, v2))
        edge_set.add((u1, v2))
        edge_set.add((u2, v1))
        dsts[i] = v2
        dsts[j] = v1

    perm = rng.permutation(E)
    new_edge_index = np.stack([srcs, dsts], axis=0)
    new_edge_attr = edge_attr[perm].copy()
    return new_edge_index, new_edge_attr
