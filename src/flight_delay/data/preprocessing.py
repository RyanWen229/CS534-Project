"""Strictly causal binning, vocabulary fitting, and matched tabular history extraction.

Guarantees zero future leakage:
For any target flight f with cutoff t_cut in discrete UTC bin b = floor(t_cut / bin_minutes),
its temporal window reads ONLY historical bins [b - K, ..., b - 1], which summarize events
strictly completed (or strictly overdue) at or before boundary T_b = b * bin_minutes <= t_cut.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np

from flight_delay.config import DataConfig
from flight_delay.data.aeolus_schema import RawFlightRecords, haversine_km


CELL_FEATURE_NAMES = [
    "arr_delay_mean",
    "arr_delay_std",
    "dep_delay_mean",
    "dep_delay_std",
    "log1p_arr_count",
    "log1p_dep_count",
    "log1p_sched_dep_count",
    "log1p_overdue_count",
    "overdue_mean_min",
    "mask_arr",
    "mask_dep",
    "mask_overdue",
]
NUM_CELL_FEATURES = len(CELL_FEATURE_NAMES)


@dataclass
class EntityVocab:
    """Frozen training-period vocabularies for carriers, airports, and carrier-airport cells."""

    carriers: List[str]
    airports: List[str]
    cells: List[Tuple[int, int]]          # list of (carrier_id, airport_id)
    carrier_to_id: Dict[str, int]
    airport_to_id: Dict[str, int]
    cell_to_id: Dict[Tuple[int, int], int]
    airport_coords: np.ndarray            # (num_airports, 2) [lat, lon]
    cell_carrier_ids: np.ndarray          # (num_cells,) int64
    cell_airport_ids: np.ndarray          # (num_cells,) int64
    cell_train_counts: np.ndarray         # (num_cells,) float32

    @property
    def num_carriers(self) -> int:
        return len(self.carriers)

    @property
    def num_airports(self) -> int:
        return len(self.airports)

    @property
    def num_cells(self) -> int:
        return len(self.cells)

    def save(self, path: Path) -> None:
        payload = {
            "carriers": self.carriers,
            "airports": self.airports,
            "cells": [[c, a] for c, a in self.cells],
            "airport_coords": self.airport_coords.tolist(),
            "cell_train_counts": self.cell_train_counts.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "EntityVocab":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        carriers = list(raw["carriers"])
        airports = list(raw["airports"])
        cells = [(int(c), int(a)) for c, a in raw["cells"]]
        return cls(
            carriers=carriers,
            airports=airports,
            cells=cells,
            carrier_to_id={c: i for i, c in enumerate(carriers)},
            airport_to_id={a: i for i, a in enumerate(airports)},
            cell_to_id={(c, a): i for i, (c, a) in enumerate(cells)},
            airport_coords=np.asarray(raw["airport_coords"], dtype=np.float32),
            cell_carrier_ids=np.asarray([c for c, _ in cells], dtype=np.int64),
            cell_airport_ids=np.asarray([a for _, a in cells], dtype=np.int64),
            cell_train_counts=np.asarray(raw["cell_train_counts"], dtype=np.float32),
        )


def fit_entity_vocab(train_records: RawFlightRecords, min_cell_flights: int = 50) -> EntityVocab:
    """Fit carrier, airport, and active (carrier, airport) cell vocabularies strictly on training data."""
    carriers = sorted(np.unique(train_records.carrier).tolist())
    airports = sorted(np.unique(np.concatenate([train_records.origin, train_records.dest])).tolist())
    carrier_to_id = {c: i for i, c in enumerate(carriers)}
    airport_to_id = {a: i for i, a in enumerate(airports)}

    # Airport median coordinates
    num_airports = len(airports)
    coords = np.zeros((num_airports, 2), dtype=np.float32)
    o_ids = np.array([airport_to_id[a] for a in train_records.origin], dtype=np.int64)
    d_ids = np.array([airport_to_id[a] for a in train_records.dest], dtype=np.int64)
    all_a = np.concatenate([o_ids, d_ids])
    all_lat = np.concatenate([train_records.o_lat, train_records.d_lat])
    all_lon = np.concatenate([train_records.o_lon, train_records.d_lon])
    for aid in range(num_airports):
        m = all_a == aid
        if np.any(m):
            coords[aid, 0] = float(np.nanmedian(all_lat[m]))
            coords[aid, 1] = float(np.nanmedian(all_lon[m]))

    # Count appearances of (carrier, airport) across both origin and dest legs
    c_ids = np.array([carrier_to_id[c] for c in train_records.carrier], dtype=np.int64)
    pair_c = np.concatenate([c_ids, c_ids])
    pair_a = np.concatenate([o_ids, d_ids])
    flat_key = pair_c * num_airports + pair_a
    uniq_keys, counts = np.unique(flat_key, return_counts=True)

    # Keep cells with >= min_cell_flights (fallback to >= 1 if dataset is tiny, e.g. smoke tests)
    keep = counts >= min_cell_flights
    if not np.any(keep):
        keep = counts >= 1

    kept_keys = uniq_keys[keep]
    kept_counts = counts[keep].astype(np.float32)
    cells = [(int(k // num_airports), int(k % num_airports)) for k in kept_keys]
    cell_to_id = {pair: i for i, pair in enumerate(cells)}

    return EntityVocab(
        carriers=carriers,
        airports=airports,
        cells=cells,
        carrier_to_id=carrier_to_id,
        airport_to_id=airport_to_id,
        cell_to_id=cell_to_id,
        airport_coords=coords,
        cell_carrier_ids=np.asarray([c for c, _ in cells], dtype=np.int64),
        cell_airport_ids=np.asarray([a for _, a in cells], dtype=np.int64),
        cell_train_counts=kept_counts,
    )


def _map_strings(arr: np.ndarray, mapping: Dict[str, int]) -> np.ndarray:
    """Fast string-to-ID mapping returning -1 for unseen entities."""
    uniq, inv = np.unique(arr, return_inverse=True)
    lut = np.array([mapping.get(str(u), -1) for u in uniq], dtype=np.int64)
    return lut[inv]


def build_split_tensors(
    records: RawFlightRecords,
    vocab: EntityVocab,
    cfg: DataConfig,
    is_train: bool = False,
) -> Dict[str, np.ndarray]:
    """Convert raw flight records into strictly causal snapshot tensors + target flight arrays.

    Returns a dict ready for `.npz` serialization containing:
      - cell_bins: float16 (T, num_cells, NUM_CELL_FEATURES)
      - flight_snap_idx: int32 (M,) index into T (lookback reads [snap-K : snap])
      - flight_carrier_id: int32 (M,)
      - flight_origin_id: int32 (M,)
      - flight_dest_id: int32 (M,)
      - flight_orig_cell_id: int32 (M,) (-1 if unseen cell)
      - flight_dest_cell_id: int32 (M,) (-1 if unseen cell)
      - flight_num_feats: float32 (M, F_flight) target flight attributes T_f
      - flight_hist_feats: float32 (M, F_hist) matched causal history summaries for CatBoost/MLP
      - flight_target: float32 (M,) ARR_DELAY in minutes (unclipped; training can clip on the fly)
      - flight_week_id: int32 (M,) week index for block-bootstrap confidence intervals
    """
    bin_min = float(cfg.bin_minutes)
    k_look = int(cfg.lookback_bins)

    c_ids = _map_strings(records.carrier, vocab.carrier_to_id)
    o_ids = _map_strings(records.origin, vocab.airport_to_id)
    d_ids = _map_strings(records.dest, vocab.airport_to_id)

    # Map (carrier, origin) and (carrier, dest) to cell IDs (-1 if unseen)
    num_airports = vocab.num_airports
    cell_lut = np.full(vocab.num_carriers * num_airports, -1, dtype=np.int32)
    for cid_idx, (c_id, a_id) in enumerate(vocab.cells):
        cell_lut[c_id * num_airports + a_id] = cid_idx

    valid_orig_pair = (c_ids >= 0) & (o_ids >= 0)
    valid_dest_pair = (c_ids >= 0) & (d_ids >= 0)
    orig_cell = np.full(len(c_ids), -1, dtype=np.int32)
    dest_cell = np.full(len(c_ids), -1, dtype=np.int32)
    orig_cell[valid_orig_pair] = cell_lut[c_ids[valid_orig_pair] * num_airports + o_ids[valid_orig_pair]]
    dest_cell[valid_dest_pair] = cell_lut[c_ids[valid_dest_pair] * num_airports + d_ids[valid_dest_pair]]

    # Define discrete UTC bin grid covering all flights in this split
    min_utc = float(np.nanmin(records.sched_dep_utc))
    max_utc = float(np.nanmax(records.sched_dep_utc))
    base_bin = int(np.floor((min_utc - cfg.cutoff_minutes) / bin_min)) - k_look
    end_bin = int(np.floor((max_utc - cfg.cutoff_minutes) / bin_min)) + 2
    num_bins = end_bin - base_bin
    num_cells = vocab.num_cells

    # Accumulators for strictly causal bins (float64 for numerical stability)
    arr_sum = np.zeros((num_bins, num_cells), dtype=np.float64)
    arr_sq = np.zeros((num_bins, num_cells), dtype=np.float64)
    arr_cnt = np.zeros((num_bins, num_cells), dtype=np.float32)

    dep_sum = np.zeros((num_bins, num_cells), dtype=np.float64)
    dep_sq = np.zeros((num_bins, num_cells), dtype=np.float64)
    dep_cnt = np.zeros((num_bins, num_cells), dtype=np.float32)

    sched_cnt = np.zeros((num_bins, num_cells), dtype=np.float32)
    ovd_cnt = np.zeros((num_bins, num_cells), dtype=np.float32)
    ovd_sum = np.zeros((num_bins, num_cells), dtype=np.float64)

    # 1) Observed arrivals: placed into bin of actual_arr_utc
    #    Because target flights in bin b read ONLY bins < b, an arrival in bin b_arr < b
    #    satisfies actual_arr_utc < b * bin_min <= cutoff_utc (100% causal!).
    arr_valid = (dest_cell >= 0) & np.isfinite(records.actual_arr_utc) & np.isfinite(records.arr_delay)
    if np.any(arr_valid):
        b_arr = np.floor(records.actual_arr_utc[arr_valid] / bin_min).astype(np.int64) - base_bin
        in_range = (b_arr >= 0) & (b_arr < num_bins)
        b_arr = b_arr[in_range]
        cell_a = dest_cell[arr_valid][in_range]
        val_a = np.clip(records.arr_delay[arr_valid][in_range].astype(np.float64), -60.0, 360.0)
        np.add.at(arr_sum, (b_arr, cell_a), val_a)
        np.add.at(arr_sq, (b_arr, cell_a), val_a * val_a)
        np.add.at(arr_cnt, (b_arr, cell_a), 1.0)

    # 2) Observed departures: placed into bin of actual_dep_utc
    dep_valid = (orig_cell >= 0) & np.isfinite(records.actual_dep_utc) & np.isfinite(records.dep_delay)
    if np.any(dep_valid):
        b_dep = np.floor(records.actual_dep_utc[dep_valid] / bin_min).astype(np.int64) - base_bin
        in_range = (b_dep >= 0) & (b_dep < num_bins)
        b_dep = b_dep[in_range]
        cell_d = orig_cell[dep_valid][in_range]
        val_d = np.clip(records.dep_delay[dep_valid][in_range].astype(np.float64), -60.0, 360.0)
        np.add.at(dep_sum, (b_dep, cell_d), val_d)
        np.add.at(dep_sq, (b_dep, cell_d), val_d * val_d)
        np.add.at(dep_cnt, (b_dep, cell_d), 1.0)

    # 3) Scheduled departures per bin (known in advance)
    sched_valid = (orig_cell >= 0) & np.isfinite(records.sched_dep_utc)
    if np.any(sched_valid):
        b_sched = np.floor(records.sched_dep_utc[sched_valid] / bin_min).astype(np.int64) - base_bin
        in_range = (b_sched >= 0) & (b_sched < num_bins)
        np.add.at(sched_cnt, (b_sched[in_range], orig_cell[sched_valid][in_range]), 1.0)

    # 4) Strictly causal overdue departures at each bin END boundary T_{b+1} = (base_bin + b + 1) * bin_min.
    #    A flight is overdue at the end of bin b iff:
    #      sched_dep_utc <= T_{b+1} < actual_dep_utc (or actual_dep_utc is NaN)
    #      and T_{b+1} - sched_dep_utc <= max_overdue_minutes.
    #    Since flights in target bin b_target read bins <= b_target - 1, the latest boundary they
    #    see is T_{b_target} = (base_bin + b_target) * bin_min <= cutoff_utc. Strictly causal!
    max_ovd_steps = int(np.ceil(cfg.max_overdue_minutes / bin_min))
    if np.any(sched_valid):
        s_utc = records.sched_dep_utc[sched_valid]
        a_utc = records.actual_dep_utc[sched_valid]
        c_ovd = orig_cell[sched_valid]
        # Effective end of overdue state: actual_dep_utc if finite, else sched_dep_utc + max_overdue
        end_utc = np.where(np.isfinite(a_utc), np.minimum(a_utc, s_utc + cfg.max_overdue_minutes), s_utc + cfg.max_overdue_minutes)
        # First bin index whose end boundary T_{b+1} >= s_utc is b0 = floor(s_utc / bin_min) - base_bin
        b0 = np.floor(s_utc / bin_min).astype(np.int64) - base_bin
        for step in range(max_ovd_steps + 1):
            b_cur = b0 + step
            boundary_utc = (base_bin + b_cur + 1).astype(np.float64) * bin_min
            active = (
                (b_cur >= 0)
                & (b_cur < num_bins)
                & (s_utc <= boundary_utc)
                & (end_utc > boundary_utc)
                & ((boundary_utc - s_utc) <= cfg.max_overdue_minutes)
            )
            if np.any(active):
                np.add.at(ovd_cnt, (b_cur[active], c_ovd[active]), 1.0)
                np.add.at(ovd_sum, (b_cur[active], c_ovd[active]), (boundary_utc[active] - s_utc[active]))

    # Compute normalized/scaled cell features per bin
    cell_bins = np.empty((num_bins, num_cells, 12), dtype=np.float16)
    arr_mean = np.where(arr_cnt > 0, arr_sum / np.maximum(arr_cnt, 1.0), 0.0)
    arr_var = np.where(arr_cnt > 1, np.maximum(arr_sq / np.maximum(arr_cnt, 1.0) - arr_mean**2, 0.0), 0.0)
    cell_bins[..., 0] = arr_mean / 30.0
    cell_bins[..., 1] = np.sqrt(arr_var) / 30.0
    cell_bins[..., 4] = np.log1p(arr_cnt)
    cell_bins[..., 9] = arr_cnt > 0
    del arr_sum, arr_sq, arr_cnt, arr_mean, arr_var

    dep_mean = np.where(dep_cnt > 0, dep_sum / np.maximum(dep_cnt, 1.0), 0.0)
    dep_var = np.where(dep_cnt > 1, np.maximum(dep_sq / np.maximum(dep_cnt, 1.0) - dep_mean**2, 0.0), 0.0)
    cell_bins[..., 2] = dep_mean / 30.0
    cell_bins[..., 3] = np.sqrt(dep_var) / 30.0
    cell_bins[..., 5] = np.log1p(dep_cnt)
    cell_bins[..., 10] = dep_cnt > 0
    del dep_sum, dep_sq, dep_cnt, dep_mean, dep_var

    ovd_mean = np.where(ovd_cnt > 0, ovd_sum / np.maximum(ovd_cnt, 1.0), 0.0)
    cell_bins[..., 6] = np.log1p(sched_cnt)
    cell_bins[..., 7] = np.log1p(ovd_cnt)
    cell_bins[..., 8] = ovd_mean / 60.0
    cell_bins[..., 11] = ovd_cnt > 0
    del sched_cnt, ovd_cnt, ovd_sum, ovd_mean

    # Filter eligible target flights: known carrier/origin/dest, valid ARR_DELAY, valid lookback
    cutoff_utc = records.sched_dep_utc - float(cfg.cutoff_minutes)
    flight_snap = np.floor(cutoff_utc / bin_min).astype(np.int64) - base_bin

    eligible = (
        (c_ids >= 0)
        & (o_ids >= 0)
        & (d_ids >= 0)
        & np.isfinite(records.arr_delay)
        & (flight_snap >= k_look)
        & (flight_snap < num_bins)
    )

    f_snap = flight_snap[eligible].astype(np.int32)
    f_car = c_ids[eligible].astype(np.int32)
    f_ori = o_ids[eligible].astype(np.int32)
    f_dst = d_ids[eligible].astype(np.int32)
    f_oc = orig_cell[eligible].astype(np.int32)
    f_dc = dest_cell[eligible].astype(np.int32)
    f_target = records.arr_delay[eligible].astype(np.float32)

    # Target flight numerical attributes T_f (strictly cutoff-safe)
    dep_ang = (records.local_dep_min[eligible] / 1440.0) * (2.0 * np.pi)
    arr_ang = (records.local_arr_min[eligible] / 1440.0) * (2.0 * np.pi)
    dow_ang = (records.day_of_week[eligible].astype(np.float32) / 7.0) * (2.0 * np.pi)
    mon_ang = ((records.month[eligible].astype(np.float32) - 1.0) / 12.0) * (2.0 * np.pi)
    dist_km = haversine_km(
        records.o_lat[eligible], records.o_lon[eligible],
        records.d_lat[eligible], records.d_lon[eligible],
    ).astype(np.float32)

    num_list = [
        np.sin(dep_ang), np.cos(dep_ang),
        np.sin(arr_ang), np.cos(arr_ang),
        np.sin(dow_ang), np.cos(dow_ang),
        np.sin(mon_ang), np.cos(mon_ang),
        (records.crs_elapsed[eligible] / 120.0),
        np.log1p(dist_km) / 8.0,
    ]
    w_enabled = cfg.use_weather or (getattr(cfg, "weather_mode", "none") != "none")
    if w_enabled and records.weather is not None:
        w = records.weather[eligible]
        for j in range(w.shape[1]):
            num_list.append(w[:, j] / 20.0)
    f_num = np.stack(num_list, axis=1).astype(np.float32)

    # Matched causal history summaries for tabular baselines (CatBoost / MLP):
    # Precompute rolling K-bin means over cell_bins, airport means, and carrier means
    f_hist = _extract_matched_history_summaries(
        cell_bins=cell_bins,
        vocab=vocab,
        f_snap=f_snap,
        f_car=f_car,
        f_ori=f_ori,
        f_dst=f_dst,
        f_oc=f_oc,
        f_dc=f_dc,
        k_look=k_look,
    )

    # Week ID for paired weekly block-bootstrap CIs
    min_cut = float(np.min(cutoff_utc[eligible])) if np.any(eligible) else 0.0
    f_week = np.floor((cutoff_utc[eligible] - min_cut) / (7.0 * 1440.0)).astype(np.int32)
    f_date_ymd = (
        records.date_ymd[eligible].astype(np.int32)
        if records.date_ymd is not None
        else np.zeros(len(f_target), dtype=np.int32)
    )
    f_month = records.month[eligible].astype(np.int16)
    f_utc_min = records.sched_dep_utc[eligible].astype(np.float64)

    return {
        "cell_bins": cell_bins,
        "flight_snap_idx": f_snap,
        "flight_record_index": np.flatnonzero(eligible).astype(np.int64),
        "flight_carrier_id": f_car,
        "flight_origin_id": f_ori,
        "flight_dest_id": f_dst,
        "flight_orig_cell_id": f_oc,
        "flight_dest_cell_id": f_dc,
        "flight_num_feats": f_num,
        "flight_hist_feats": f_hist,
        "flight_target": f_target,
        "flight_week_id": f_week,
        "flight_date_ymd": f_date_ymd,
        "flight_month": f_month,
        "flight_utc_min": f_utc_min,
    }


def _extract_matched_history_summaries(
    cell_bins: np.ndarray,
    vocab: EntityVocab,
    f_snap: np.ndarray,
    f_car: np.ndarray,
    f_ori: np.ndarray,
    f_dst: np.ndarray,
    f_oc: np.ndarray,
    f_dc: np.ndarray,
    k_look: int,
) -> np.ndarray:
    """Compute matched causal history summary features (origin cell, dest cell, origin airport,
    dest airport, airline) over [snap - K, ..., snap - 1] for CatBoost/MLP baselines."""
    T, C, _ = cell_bins.shape
    # Select 6 core summary channels: arr_mean, dep_mean, log_arr_cnt, log_dep_cnt, log_ovd_cnt, ovd_mean
    sel = [0, 2, 4, 5, 7, 8]
    roll_cell = np.zeros((T, C, len(sel)), dtype=np.float32)
    # Accumulate one channel at a time to bound temporary memory on finer grids.
    csum = np.zeros((T, C), dtype=np.float32)
    for output_channel, cell_channel in enumerate(sel):
        np.cumsum(cell_bins[:-1, :, cell_channel], axis=0, dtype=np.float32, out=csum[1:])
        rolling = roll_cell[k_look:, :, output_channel]
        np.subtract(csum[k_look:], csum[:T - k_look], out=rolling)
        rolling /= float(k_look)
    del csum

    # Airport-level rolling means (average over active cells at each airport)
    roll_apt = np.zeros((T, vocab.num_airports, len(sel)), dtype=np.float32)
    for aid in range(vocab.num_airports):
        m = vocab.cell_airport_ids == aid
        if np.any(m):
            roll_apt[:, aid, :] = roll_cell[:, m, :].mean(axis=1)

    # Carrier-level rolling means
    roll_car = np.zeros((T, vocab.num_carriers, len(sel)), dtype=np.float32)
    for cid in range(vocab.num_carriers):
        m = vocab.cell_carrier_ids == cid
        if np.any(m):
            roll_car[:, cid, :] = roll_cell[:, m, :].mean(axis=1)

    M = len(f_snap)
    orig_c_feat = np.zeros((M, len(sel)), dtype=np.float32)
    dest_c_feat = np.zeros((M, len(sel)), dtype=np.float32)
    valid_oc = f_oc >= 0
    valid_dc = f_dc >= 0
    orig_c_feat[valid_oc] = roll_cell[f_snap[valid_oc], f_oc[valid_oc]]
    dest_c_feat[valid_dc] = roll_cell[f_snap[valid_dc], f_dc[valid_dc]]

    orig_a_feat = roll_apt[f_snap, f_ori]
    dest_a_feat = roll_apt[f_snap, f_dst]
    car_feat = roll_car[f_snap, f_car]

    # Concatenate: 5 * 6 = 30 matched causal history summary features
    return np.concatenate([orig_c_feat, dest_c_feat, orig_a_feat, dest_a_feat, car_feat], axis=1)
