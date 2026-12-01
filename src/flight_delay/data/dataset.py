"""Snapshot-shared PyTorch Dataset for ultra-efficient Colab GPU training.

Instead of running the GNN once per flight (~6.7M times/epoch), flights are grouped
by their discrete UTC cutoff bin b. Each batch samples B_snap bins, runs the Temporal
Encoder + Hierarchical Dual-Graph GNN ONCE per bin (B_snap graph passes), and gathers
updated states for all flights departing in those bins in vectorized PyTorch indexing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np
import torch


class SnapshotFlightDataset:
    """In-memory snapshot-grouped dataset for a single chronological split (2022, 2023, or 2024)."""

    def __init__(
        self,
        data: Dict[str, np.ndarray],
        lookback_bins: int = 6,
        target_clip: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.cell_bins = data["cell_bins"]  # float16 (T, V, F_cell)
        self.lookback_bins = int(lookback_bins)

        # Sort flights by snapshot index so each snapshot's flights form a contiguous slice!
        snap_idx = data["flight_snap_idx"]
        order = np.argsort(snap_idx, kind="stable")

        self.flight_snap_idx = snap_idx[order]
        self.flight_carrier_id = data["flight_carrier_id"][order]
        self.flight_origin_id = data["flight_origin_id"][order]
        self.flight_dest_id = data["flight_dest_id"][order]
        self.flight_orig_cell_id = data["flight_orig_cell_id"][order]
        self.flight_dest_cell_id = data["flight_dest_cell_id"][order]
        self.flight_num_feats = data["flight_num_feats"][order]
        self.flight_hist_feats = data["flight_hist_feats"][order]
        self.flight_target_raw = data["flight_target"][order]
        self.flight_week_id = data["flight_week_id"][order]
        self.flight_date_ymd = (
            data["flight_date_ymd"][order]
            if "flight_date_ymd" in data
            else np.zeros(len(self.flight_target_raw), dtype=np.int32)
        )
        self.flight_month = (
            data["flight_month"][order]
            if "flight_month" in data
            else np.zeros(len(self.flight_target_raw), dtype=np.int16)
        )
        self.flight_utc_min = (
            data["flight_utc_min"][order]
            if "flight_utc_min" in data
            else np.zeros(len(self.flight_target_raw), dtype=np.float64)
        )

        if target_clip is not None:
            self.flight_target = np.clip(self.flight_target_raw, target_clip[0], target_clip[1]).astype(np.float32)
        else:
            self.flight_target = self.flight_target_raw.astype(np.float32)

        # Precompute contiguous (start, end) flight slices per active snapshot
        uniq_snaps, starts, counts = np.unique(
            self.flight_snap_idx, return_index=True, return_counts=True
        )
        self.active_snaps = uniq_snaps.astype(np.int32)
        self.snap_starts = starts.astype(np.int64)
        self.snap_counts = counts.astype(np.int64)

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        lookback_bins: int = 6,
        target_clip: Optional[Tuple[float, float]] = None,
    ) -> "SnapshotFlightDataset":
        loaded = np.load(path)
        data = {k: loaded[k] for k in loaded.files}
        return cls(data=data, lookback_bins=lookback_bins, target_clip=target_clip)

    @property
    def num_flights(self) -> int:
        return len(self.flight_target)

    @property
    def num_active_snapshots(self) -> int:
        return len(self.active_snaps)

    @property
    def num_cell_features(self) -> int:
        return int(self.cell_bins.shape[-1])

    @property
    def num_flight_features(self) -> int:
        return int(self.flight_num_feats.shape[-1])

    @property
    def num_hist_features(self) -> int:
        return int(self.flight_hist_feats.shape[-1])

    def iter_batches(
        self,
        snapshots_per_batch: int = 24,
        max_flights_per_batch: int = 32768,
        shuffle: bool = True,
        seed: int = 42,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Yield snapshot-shared minibatches as PyTorch tensors."""
        n_snaps = len(self.active_snaps)
        indices = np.arange(n_snaps)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)

        k = self.lookback_bins
        cur_snaps: List[int] = []
        cur_flight_count = 0

        def _build_batch(snap_pos_list: List[int]) -> Dict[str, torch.Tensor]:
            B = len(snap_pos_list)
            V = self.cell_bins.shape[1]
            F_c = self.cell_bins.shape[2]

            # Gather causal lookback windows [s - K : s] for each snapshot in batch
            cell_seq = np.empty((B, V, k, F_c), dtype=np.float32)
            flight_slices = []
            local_snap_ids = []

            for b_local, pos in enumerate(snap_pos_list):
                s = int(self.active_snaps[pos])
                # cell_bins[s - k : s] has shape (k, V, F_c) -> transpose to (V, k, F_c)
                cell_seq[b_local] = np.transpose(self.cell_bins[s - k : s].astype(np.float32), (1, 0, 2))
                st = int(self.snap_starts[pos])
                cnt = int(self.snap_counts[pos])
                flight_slices.append(slice(st, st + cnt))
                local_snap_ids.append(np.full(cnt, b_local, dtype=np.int64))

            f_local_snap = np.concatenate(local_snap_ids)
            f_car = np.concatenate([self.flight_carrier_id[sl] for sl in flight_slices])
            f_ori = np.concatenate([self.flight_origin_id[sl] for sl in flight_slices])
            f_dst = np.concatenate([self.flight_dest_id[sl] for sl in flight_slices])
            f_oc = np.concatenate([self.flight_orig_cell_id[sl] for sl in flight_slices])
            f_dc = np.concatenate([self.flight_dest_cell_id[sl] for sl in flight_slices])
            f_num = np.concatenate([self.flight_num_feats[sl] for sl in flight_slices])
            f_hist = np.concatenate([self.flight_hist_feats[sl] for sl in flight_slices])
            f_y = np.concatenate([self.flight_target[sl] for sl in flight_slices])
            f_y_raw = np.concatenate([self.flight_target_raw[sl] for sl in flight_slices])
            f_week = np.concatenate([self.flight_week_id[sl] for sl in flight_slices])

            return {
                "cell_seq": torch.from_numpy(cell_seq),                      # (B, V, K, F_c)
                "flight_snap": torch.from_numpy(f_local_snap),               # (M,) in [0, B)
                "flight_carrier": torch.from_numpy(f_car.astype(np.int64)),  # (M,)
                "flight_origin": torch.from_numpy(f_ori.astype(np.int64)),   # (M,)
                "flight_dest": torch.from_numpy(f_dst.astype(np.int64)),     # (M,)
                "flight_orig_cell": torch.from_numpy(f_oc.astype(np.int64)), # (M,)
                "flight_dest_cell": torch.from_numpy(f_dc.astype(np.int64)), # (M,)
                "flight_num": torch.from_numpy(f_num),                       # (M, F_f)
                "flight_hist": torch.from_numpy(f_hist),                     # (M, F_h)
                "target": torch.from_numpy(f_y),                             # (M,)
                "target_raw": torch.from_numpy(f_y_raw),                     # (M,)
                "week_id": torch.from_numpy(f_week.astype(np.int64)),        # (M,)
            }

        for pos in indices:
            cnt = int(self.snap_counts[pos])
            if cur_snaps and (
                len(cur_snaps) >= snapshots_per_batch
                or (cur_flight_count + cnt > max_flights_per_batch)
            ):
                yield _build_batch(cur_snaps)
                cur_snaps = []
                cur_flight_count = 0
            cur_snaps.append(int(pos))
            cur_flight_count += cnt

        if cur_snaps:
            yield _build_batch(cur_snaps)
