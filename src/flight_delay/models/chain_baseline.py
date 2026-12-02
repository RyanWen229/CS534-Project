"""Schedule-only Aeolus flight-number chain LSTM regression adaptation."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class ChainDataset:
    """Read only flight arrays; chain indices and predictions retain raw NPZ order."""

    def __init__(self, path, chain_path, training=False, neighbor_path=None):
        with np.load(path) as cache:
            self.numeric = cache["flight_num_feats"].astype(np.float32)
            self.carrier = cache["flight_carrier_id"].astype(np.int64)
            self.origin = cache["flight_origin_id"].astype(np.int64)
            self.dest = cache["flight_dest_id"].astype(np.int64)
            self.target_raw = cache["flight_target"].astype(np.float32)
            self.weeks = cache["flight_week_id"]
            departures = cache["flight_utc_min"]
        with np.load(chain_path) as chain:
            if not np.array_equal(departures, chain["sched_dep_utc"]):
                raise ValueError("Chain sidecar row alignment mismatch")
            self.indices = chain["indices"]
            self.lengths = chain["lengths"]
        if (self.indices.shape[0] != len(self.target_raw)
                or self.lengths.shape != self.target_raw.shape
                or np.any(self.lengths < 1) or np.any(self.lengths > self.indices.shape[1])
                or np.any(self.indices >= len(self.target_raw))):
            raise ValueError("Invalid chain indices or lengths")
        self.target = np.clip(self.target_raw, -60, 360) if training else self.target_raw
        self.num_flights = len(self.target_raw)
        self.neighbors = None
        if neighbor_path is not None:
            with np.load(neighbor_path) as data:
                if not np.array_equal(departures, data["sched_dep_utc"]):
                    raise ValueError("Neighbor sidecar row alignment mismatch")
                self.neighbors = data["neighbors"]

    def iter_batches(self, snapshots_per_batch=24, max_flights_per_batch=32768, shuffle=True, seed=42):
        # This model batches target flights directly; no snapshot graph tensors.
        order = np.arange(self.num_flights)
        if shuffle:
            np.random.default_rng(seed).shuffle(order)
        for start in range(0, len(order), max_flights_per_batch):
            rows = order[start:start + max_flights_per_batch]
            previous = self.indices[rows]
            valid = previous >= 0
            safe = np.maximum(previous, 0)
            numeric = self.numeric[safe] * valid[..., None]
            result = {"chain_num": numeric, "chain_carrier": self.carrier[safe],
                      "chain_origin": self.origin[safe], "chain_dest": self.dest[safe],
                      "chain_length": self.lengths[rows], "target": self.target[rows],
                      "target_raw": self.target_raw[rows], "week_id": self.weeks[rows]}
            if self.neighbors is not None:
                neighbors = self.neighbors[safe]
                neighbor_valid = (neighbors >= 0) & valid[..., None, None]
                neighbor_safe = np.maximum(neighbors, 0)
                result.update(neighbor_num=self.numeric[neighbor_safe],
                              neighbor_carrier=self.carrier[neighbor_safe],
                              neighbor_origin=self.origin[neighbor_safe],
                              neighbor_dest=self.dest[neighbor_safe],
                              neighbor_valid=neighbor_valid)
            yield {key: torch.from_numpy(value) for key, value in result.items()}


class AeolusChainLSTM(nn.Module):
    """Author layout: entity embeddings -> two 32-unit LSTMs -> linear head.

    Uses schedule features and frozen entity categories instead of original
    weather/calendar columns; output is ARR_DELAY regression, not classification.
    """

    def __init__(self, num_carriers, num_airports, numeric_dim=10):
        super().__init__()
        self.carrier = nn.Embedding(num_carriers, 8)
        self.airport = nn.Embedding(num_airports, 8)
        self.lstm = nn.LSTM(numeric_dim + 24, 32, num_layers=2, dropout=0.2, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, batch):
        x = torch.cat([batch["chain_num"], self.carrier(batch["chain_carrier"]),
                       self.airport(batch["chain_origin"]), self.airport(batch["chain_dest"])], dim=-1)
        packed = pack_padded_sequence(x, batch["chain_length"].cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.head(hidden[-1]).squeeze(-1)


class SGDANFlightNumber(nn.Module):
    """Paper-inspired gated neighbor -> meta-path -> sequence attention.

    Deliberate adaptations: schedule-only bounded neighborhoods; flight-number
    histories replace unavailable aircraft histories; ARR_DELAY regression.
    This is an independent implementation, not released author code.
    """

    def __init__(self, num_carriers, num_airports, numeric_dim=10, hidden=32, heads=4):
        super().__init__()
        self.heads, self.hidden = heads, hidden
        self.carrier = nn.Embedding(num_carriers, 8)
        self.airport = nn.Embedding(num_airports, 8)
        self.project = nn.Linear(numeric_dim + 24, hidden)
        self.query = nn.Linear(hidden, hidden * heads, bias=False)
        self.key = nn.Linear(hidden, hidden * heads, bias=False)
        self.value = nn.Linear(hidden, hidden * heads, bias=False)
        self.gate = nn.Sequential(nn.Linear(hidden * 3, heads), nn.Sigmoid())
        self.merge_heads = nn.Linear(hidden * heads, hidden)
        self.meta_score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))
        self.sequence_query = nn.Linear(hidden, hidden, bias=False)
        self.sequence_key = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def embed(self, numeric, carrier, origin, dest):
        return torch.tanh(self.project(torch.cat([numeric, self.carrier(carrier),
                                                  self.airport(origin), self.airport(dest)], -1)))

    def forward(self, batch):
        own = self.embed(batch["chain_num"], batch["chain_carrier"], batch["chain_origin"], batch["chain_dest"])
        neighbors = self.embed(batch["neighbor_num"], batch["neighbor_carrier"],
                               batch["neighbor_origin"], batch["neighbor_dest"])
        b, length, paths, count, _ = neighbors.shape
        valid = batch["neighbor_valid"]
        # Include each query as a self neighbor: no empty-softmax NaNs in padding.
        neighbors = torch.cat([neighbors, own[:, :, None, None].expand(-1, -1, paths, 1, -1)], dim=3)
        valid = torch.cat([valid, torch.ones((b, length, paths, 1), device=valid.device, dtype=torch.bool)], dim=3)
        count += 1
        query = self.query(own).reshape(b, length, self.heads, self.hidden)
        keys = self.key(neighbors).reshape(b, length, paths, count, self.heads, self.hidden)
        values = self.value(neighbors).reshape_as(keys)
        logits = torch.nn.functional.leaky_relu((query[:, :, None, None] + keys).sum(-1), 0.2)
        weights = logits.masked_fill(~valid[..., None], float("-inf")).softmax(dim=3)
        messages = (weights[..., None] * values).sum(dim=3)
        mean = (neighbors * valid[..., None]).sum(3) / valid.sum(3)[..., None]
        maximum = neighbors.masked_fill(~valid[..., None], float("-inf")).amax(3)
        gates = self.gate(torch.cat([own[:, :, None].expand(-1, -1, paths, -1), mean, maximum], -1))
        messages = self.merge_heads((messages * gates[..., None]).flatten(-2))
        path_weights = self.meta_score(messages).softmax(dim=2)
        graph_state = (messages * path_weights).sum(2) + own
        lengths = batch["chain_length"]
        current = graph_state[torch.arange(b, device=own.device), lengths - 1]
        scores = (self.sequence_key(graph_state) * self.sequence_query(current)[:, None]).sum(-1) / self.hidden**0.5
        sequence_valid = torch.arange(length, device=own.device)[None] < lengths[:, None]
        attention = scores.masked_fill(~sequence_valid, float("-inf")).softmax(dim=1)
        history = (attention[..., None] * graph_state).sum(1)
        return self.head(torch.cat([current, history], -1)).squeeze(-1)
